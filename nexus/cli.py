"""Asset and scene tools, task planning and accepted-episode publication."""
import argparse
from dataclasses import asdict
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
    run.add_argument("--plan", type=Path, help="Override the task steps with a JSON plan")
    run.add_argument("--scene", help="Registered scene for an offline task")
    run.add_argument("--save-scene", action="store_true", help="Register a newly composed scene")
    run.add_argument("--plan-only", action="store_true")
    run.add_argument("--width", type=int, default=160)
    run.add_argument("--height", type=int, default=120)
    build = scene.add_parser("build", help="Compile and verify the scene")
    build.add_argument("scene")
    for command in (run, build):
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--output", type=Path, required=True)
    return parser


def _run(args, scenes, skills, compiler):
    output = args.output
    if (output / "dataset").exists():
        raise FileExistsError(f"Dataset already exists in {output}. Choose a new --output directory.")
    assets = compiler.assets
    compiled = None
    if args.task is not None:
        if args.save_scene:
            raise PlanningError("--save-scene requires --instruction")
        task = TaskRegistry(args.library / "tasks").resolve(args.task)
        if not (task.scene or args.scene):
            raise PlanningError(f"{task.id} needs a scene. Supply --scene or set scene in the task file.")
        scene = scenes.get(args.scene or task.scene)
        plan = task_plan(task, args.plan)
        if args.plan_only:
            validate_plan(plan, scene, assets, skills, assets.get(scene.robot).capabilities, task)
    else:
        if args.plan or args.scene:
            raise PlanningError("--plan and --scene require --task")
        llm = QwenClient()
        parsed = parse_task(args.instruction, assets, llm)
        task = resolve_task(parsed, assets)
        scene, reused = compose_scene(task, assets, scenes)
        compiled = compiler.compile(scene, output, args.seed)
        plan = plan_task(task, scene, assets, skills, llm)
        if args.save_scene and not reused:
            scenes.save(scene)
    output.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        (output / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=2) + "\n")
        return asdict(plan)
    episode = EpisodeRunner(compiler, skills).run(scene, plan, output, args.seed, task=task, compiled=compiled)
    if not episode.acceptance.accepted:
        raise ValidationError(f"Physical acceptance failed. See {output / 'acceptance.json'}")
    from nexus.rendering.mujoco_renderer import render_episode
    from nexus.data.lerobot_exporter import export_episode
    rendered = render_episode(episode, output / "render", args.width, args.height)
    dataset = export_episode(episode, rendered, output / "dataset")
    return dict(accepted=True, task=plan.task_id, scene=scene.id, seed=args.seed, frames=len(episode.frames),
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
    compiler = SceneCompiler(assets)
    if args.command == "run":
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
