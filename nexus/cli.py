"""Asset and scene tools, task planning and accepted-episode publication."""
import argparse
from dataclasses import asdict
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from nexus import ROOT
from nexus.assets.asset_registry import AssetRegistry
from nexus.assets.resolver import resolve_task
from nexus.core.contracts import AssetSpec
from nexus.core.errors import MissingAssetError, NexusError, PlanningError, ValidationError
from nexus.core.registry import load_extensions
from nexus.core.skill_registry import SkillRegistry
from nexus.planning.llm import QwenClient
from nexus.planning.planner import plan_task
from nexus.planning.task_parser import parse_task
from nexus.planning.task_plan import task_plan
from nexus.planning.validator import validate_plan
from nexus.runtime.runner import EpisodeRunner
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.composer import compose_scene
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


def _parser():
    parser = argparse.ArgumentParser(prog="nexus", description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "library")
    parser.add_argument("--extensions", action="append", type=Path, default=[], help="Trusted provider directory")
    commands = parser.add_subparsers(dest="command", required=True)
    asset = commands.add_parser("asset").add_subparsers(dest="op", required=True)
    for op in ("list", "search"):
        command = asset.add_parser(op)
        command.add_argument("--kind", choices=["object", "robot", "instrument"])
        if op == "search":
            command.add_argument("query")
    for op in ("show", "validate"):
        asset.add_parser(op).add_argument("id")
    register = asset.add_parser("register")
    register.add_argument("source", type=Path)
    register.add_argument("--overwrite", action="store_true")
    imp_chem = asset.add_parser("import-chemlab", help="Convert and register MBZUAI/ChemLab-Assets instruments")
    imp_chem.add_argument("--source", type=Path, default=ROOT / "assets/chemlab")
    imp_chem.add_argument("--ids", nargs="*", help="Instrument slugs or CHEM IDs (default: all downloaded)")
    imp_chem.add_argument("--fetch", action="store_true", help="Download selected --ids from Hugging Face")
    imp_chem.add_argument("--overwrite", action="store_true")
    asset_cat = asset.add_parser("catalog", help="Regenerate docs/ASSET_CATALOG.md and optional MuJoCo previews")
    asset_cat.add_argument("--render", action="store_true", help="Render missing MuJoCo preview PNGs")
    asset_cat.add_argument("--overwrite", action="store_true", help="Re-render existing preview PNGs")
    skill = commands.add_parser("skill").add_subparsers(dest="op", required=True)
    skill.add_parser("list").add_argument("--robot")
    skill.add_parser("show").add_argument("name")
    scene = commands.add_parser("scene").add_subparsers(dest="op", required=True)
    scene.add_parser("list")
    scene.add_parser("catalog", help="Regenerate docs/SCENE_CATALOG.md")
    scene.add_parser("show").add_argument("id")
    validate = scene.add_parser("validate", help="Check a saved scene or YAML file in a temporary directory")
    validate.add_argument("scene")
    validate.add_argument("--seed", type=int, default=0)
    save = scene.add_parser("save")
    save.add_argument("source", type=Path)
    save.add_argument("--overwrite", action="store_true")
    task = commands.add_parser("task").add_subparsers(dest="op", required=True)
    task.add_parser("list")
    task.add_parser("show").add_argument("id")
    run = commands.add_parser("run")
    run.add_argument("--extensions", action="append", type=Path, default=[], dest="run_extensions")
    route = run.add_mutually_exclusive_group(required=True)
    route.add_argument("--task", help="Offline task ID or path to task YAML")
    route.add_argument("--instruction", help="Plan using DashScope (requires DASHSCOPE_API_KEY)")
    run.add_argument("--scene", help="Registered scene for an offline task")
    run.add_argument("--save-scene", action="store_true", help="Register a newly composed scene")
    run.add_argument("--plan-only", action="store_true")
    ingest = commands.add_parser("ingest", help="Replay a verified v3 dataset in MuJoCo")
    ingest.add_argument("dataset_dir", type=Path)
    ingest.add_argument("--robot", required=True)
    ingest.add_argument("--scene", required=True)
    ingest.add_argument("--poses", type=Path)
    ingest.add_argument("--task")
    ingest.add_argument("--output", type=Path, required=True)
    augment = commands.add_parser("augment", help="Retarget accepted demonstrations")
    augment.add_argument("ingested_dir", type=Path)
    augment.add_argument("--samples", type=int, required=True)
    augment.add_argument("--workers", type=int, default=1)
    augment.add_argument("--width", type=int, default=640)
    augment.add_argument("--height", type=int, default=480)
    batch = commands.add_parser("batch", help="Collect physically accepted episodes into one v3 dataset")
    batch.add_argument("--task", required=True, help="Offline task ID or path to task YAML")
    batch.set_defaults(scene=None, save_scene=False)
    batch.add_argument("--episodes", type=int, required=True, help="Number of episode slots to attempt")
    batch.add_argument("--workers", type=int, default=1)
    batch.add_argument("--paraphrase", type=int, default=0, help="Number of instruction variants to generate")
    for command in (run, batch):
        command.add_argument("--plan", type=Path, help="Override the task steps with a JSON plan")
        command.add_argument("--width", type=int, default=640)
        command.add_argument("--height", type=int, default=480)
        command.add_argument("--retries", type=int, default=0, help="Additional seeds per episode slot")
    build = scene.add_parser("build", help="Compile and verify the scene")
    build.add_argument("scene")
    for command in (run, batch, build, augment):
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--output", type=Path, required=True)
    return parser


def _run(args, scenes, skills, compiler):
    from nexus.batch.orchestrator import admitted_scenes, simulate

    output = args.output
    if (output / "dataset").exists():
        raise FileExistsError(f"Dataset already exists in {output}. Choose a new --output directory.")
    assets = compiler.assets
    if args.task is not None:
        if args.save_scene:
            raise PlanningError("--save-scene requires --instruction")
        task = TaskRegistry(args.library / "tasks").resolve(args.task)
        scene_id = args.scene or task.scene
        if not scene_id:
            raise PlanningError(f"{task.id} needs a scene. Set scene in the task file.")
        scene = scenes.get(scene_id)
        plan = task_plan(task, args.plan)
        if args.command == "batch":
            from nexus.batch.orchestrator import run_batch

            return run_batch(task, scene, plan, output, episodes=args.episodes, workers=args.workers,
                             seed=args.seed, retries=args.retries, paraphrase=args.paraphrase,
                             width=args.width, height=args.height, assets=assets, extensions=args.extensions,
                             llm=QwenClient() if args.paraphrase > 0 else None)
        attempts = admitted_scenes(compiler, task, scene, output, args.seed, args.retries)
        if args.plan_only:
            validate_plan(plan, scene, assets, skills, assets.get(scene.robot).capabilities, task)
    else:
        if args.plan or args.scene:
            raise PlanningError("--plan and --scene require --task")
        llm = QwenClient()
        parsed = parse_task(args.instruction, assets, llm)
        task = resolve_task(parsed, assets)
        scene, reused = compose_scene(task, assets, scenes)
        attempts = admitted_scenes(compiler, task, scene, output, args.seed, args.retries)
        # Admit the initial scene before prompting. Retry only the physical work thereafter.
        first = next(attempts)
        attempts = chain([first], attempts)
        plan = plan_task(task, scene, assets, skills, llm)
        if args.save_scene and not reused:
            scenes.save(scene)
    output.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        (output / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=2) + "\n")
        return asdict(plan)
    episode = simulate(EpisodeRunner(compiler, skills), task, scene, plan, output, attempts)
    from nexus.rendering.mujoco_renderer import render_episode
    from nexus.data.exporter import export_episode
    rendered = render_episode(episode, output / "render", args.width, args.height, assets=assets)
    dataset = export_episode(episode, rendered, output / "dataset")
    return dict(accepted=True, task=plan.task_id, scene=scene.id, seed=episode.lineage.seed,
                retries_used=episode.lineage.seed - args.seed, frames=len(episode.frames),
                fps=episode.fps, cameras=episode.cameras, dataset=dataset,
                renderer=json.loads((output / "render/render.json").read_text())["backend"])


def dispatch(args):
    load_extensions(args.extensions)
    if args.command == "run":
        load_extensions(args.run_extensions)
    if args.command == "task":
        tasks = TaskRegistry(args.library / "tasks")
        if args.op == "show":
            return asdict(tasks.get(args.id))
        return [{"id": t.id, "scene": t.scene, "instruction": t.instruction} for t in tasks.list()]
    assets = AssetRegistry(args.library / "assets")
    if args.command == "asset":
        if args.op == "validate":
            source = Path(args.id) / "asset.yaml"
            return assets.validate(AssetSpec.load(source) if source.is_file() else args.id)
        if args.op == "register":
            return asdict(assets.register(args.source, args.overwrite))
        if args.op == "import-chemlab":
            from nexus.assets.chemlab import import_chemlab_assets
            return import_chemlab_assets(args.source, args.library / "assets",
                                         ids=args.ids, fetch=args.fetch, overwrite=args.overwrite)
        if args.op == "catalog":
            from nexus.assets.asset_catalog import update_asset_catalog
            return update_asset_catalog(assets.list(), render_missing=args.render,
                                        overwrite_previews=args.overwrite)
        if args.op == "show":
            return asdict(assets.get(args.id))
        return [{"id": a.id, "kind": a.kind, "description": a.description}
                for a in assets.search(args.query if args.op == "search" else "", args.kind)]
    skills = SkillRegistry()
    if args.command == "skill":
        if args.op == "show":
            return asdict(skills.get(args.name).spec)
        return skills.to_llm_catalog(assets.get(args.robot).capabilities if args.robot else None)
    scenes = SceneRegistry(args.library / "scenes")
    if args.command == "ingest":
        from nexus.data.ingest import ingest_dataset

        scene = scenes.create_from_spec(args.scene) if Path(args.scene).is_file() else scenes.get(args.scene)
        task = TaskRegistry(args.library / "tasks").resolve(args.task) if args.task else None
        return ingest_dataset(args.dataset_dir, args.robot, scene, args.output, poses_path=args.poses,
                              task=task, assets=assets)
    if args.command == "augment":
        from nexus.data.augment import augment_ingested

        return augment_ingested(args.ingested_dir, args.output, samples=args.samples, seed=args.seed,
                                workers=args.workers, width=args.width, height=args.height,
                                assets=assets, extensions=args.extensions)
    compiler = SceneCompiler(assets)
    if args.command in ("run", "batch"):
        return _run(args, scenes, skills, compiler)
    if args.op == "list":
        return [{"id": s.id, "robot": s.robot, "description": s.description} for s in scenes.list()]
    if args.op == "catalog":
        from nexus.scenes.scene_catalog import update_scene_catalog

        path = update_scene_catalog(scenes.list())
        return {"catalog": str(path), "count": len(scenes.list())}
    if args.op == "show":
        return asdict(scenes.get(args.id))
    if args.op == "save" or (args.op == "validate" and Path(args.scene).is_file()):
        scene = scenes.create_from_spec(args.source if args.op == "save" else args.scene)
    else:
        scene = scenes.get(args.scene)
    if assets.get(scene.robot).kind != "robot":
        raise ValidationError(f"Expected robot asset for {scene.robot}")
    for kind, entries in (("object", scene.objects), ("instrument", scene.instruments)):
        for entry in entries:
            if assets.get(entry.asset).kind != kind:
                raise ValidationError(f"Expected {kind} for {entry.asset}")
    if args.op == "save":
        return asdict(scenes.save(scene, args.overwrite))
    if args.op == "validate":
        with TemporaryDirectory() as temp:
            return compiler.compile(scene, Path(temp), args.seed)[1]
    if (args.output / "dataset").exists():
        raise FileExistsError(f"Dataset already exists in {args.output}. Choose a new --output directory.")
    xml, meta = compiler.compile(scene, args.output, args.seed)
    return {"scene_xml": xml, "meta": meta}


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        result = dispatch(args)
    except MissingAssetError as exc:
        parser.exit(2, "缺失资产：" + "、".join(exc.missing) + "，请补充到 library/assets/\n")
    except (NexusError, OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
