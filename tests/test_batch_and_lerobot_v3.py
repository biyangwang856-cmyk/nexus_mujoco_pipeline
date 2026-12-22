"""Exercise the v3 files independently of the writer and run real spawned workers."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import av
import mujoco as mj
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nexus import cli
from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import AcceptanceReport, EpisodeBundle, SceneSpec, TaskSpec
from nexus.core.errors import SceneGateError
from nexus.planning.llm import FakeLLM
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


def test_lineage_hashes_referenced_files_and_specs(tmp_path):
    from nexus.data.lineage import build_lineage

    (tmp_path / "asset.yaml").write_text("id: arm\nkind: robot\nmjcf: root.xml\n")
    (tmp_path / "root.xml").write_text(
        '<mujoco><compiler meshdir="meshes"/><include file="part.xml"/></mujoco>')
    (tmp_path / "part.xml").write_text('<mujoco><asset><mesh file="part.obj"/></asset></mujoco>')
    (tmp_path / "meshes").mkdir()
    mesh = tmp_path / "meshes/part.obj"
    mesh.write_bytes(b"first")
    task = TaskSpec("task", "Move", "arm")
    scene = SceneSpec("stage", "arm")
    assets = AssetRegistry(tmp_path)
    first = build_lineage("Move", task, scene, assets, 0, "task", {})
    assert first.git_commit == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert first == build_lineage("Move", task, scene, assets, 0, "task", {})
    mesh.write_bytes(b"other")
    other = build_lineage("Go", task, scene, assets, 1, "file", {"test": 1}, "parent")
    assert other.asset_hashes["arm"] != first.asset_hashes["arm"]
    assert (other.scene_hash, other.task_hash) == (first.scene_hash, first.task_hash)
    assert other.parent_episode_id == "parent" and other.randomization == {"test": 1}
    changed = build_lineage("Move", replace(task, goal=["ready"]), replace(scene, table={"x": 1}),
                            assets, 0, "task", {})
    assert changed.task_hash != first.task_hash and changed.scene_hash != first.scene_hash


def recordings(tmp_path):
    from nexus.data.lineage import build_lineage

    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    base = build_lineage(task.instruction, task, scene, AssetRegistry(), 0, "task", {})
    for i, length in enumerate([2, 5, 3]):
        video = tmp_path / f"clip-{i}.mp4"
        with av.open(str(video), "w") as container:
            stream = container.add_stream("libx264", rate=50)
            stream.codec_context.width, stream.codec_context.height = 64, 64
            for j in range(length):
                pixels = np.full((64, 64, 3), [80 * i, 20 * j, 127], np.uint8)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
            container.mux(stream.encode())
        frames = [dict(time=j / 50, state=[i * 10, j], action=[-j]) for j in range(length)]
        instruction = ["Move", "Shift"][i % 2]
        lineage = replace(base, seed=i, instruction=instruction, parent_episode_id="root" if i == 2 else None)
        yield (EpisodeBundle(None, task.robot, instruction, frames, ("left", "right"),
                             AcceptanceReport(True, {"sync": True}), lineage=lineage),
               {cam: {"rgb": video} for cam in ("left", "right")})


def test_multi_task_chunking_and_exact_statistics(tmp_path):
    from nexus.data.exporter import export_episodes
    from nexus.data.reader import read_dataset, verify_dataset

    root = export_episodes(recordings(tmp_path), tmp_path / "dataset", chunks_size=2)
    info = verify_dataset(root)
    assert [info[k] for k in ("total_episodes", "total_tasks", "total_frames", "chunks_size")] == [3, 2, 10, 2]
    assert (root / "data/chunk-001/file-000.parquet").exists()
    assert (root / "meta/episodes/chunk-001/file-000.parquet").exists()
    dataset = read_dataset(root)
    assert dataset["tasks"] == ["Move", "Shift"]
    assert [e["episode_index"] for e in dataset["episodes"]] == [0, 1, 2]
    assert dataset["episodes"][2]["nexus/parent_episode_id"] == "root"
    table = pa.concat_tables([pq.read_table(p) for p in sorted((root / "data").rglob("*.parquet"))])
    assert table["index"].to_pylist() == list(range(10))
    assert table["task_index"].to_pylist() == [0] * 2 + [1] * 5 + [0] * 3
    assert table["frame_index"].to_pylist() == [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    stats = json.loads((root / "meta/stats.json").read_text())
    samples = {key: np.asarray(table[key].to_pylist(), dtype=float) for key in table.column_names}
    for camera in ("observation.images.left", "observation.images.right"):
        pixels = []
        for path in sorted((root / "videos" / camera).rglob("*.mp4")):
            with av.open(str(path)) as video:
                pixels.extend(f.to_ndarray(format="rgb24") for f in video.decode(video=0))
        assert len(pixels) == 10
        samples[camera] = np.asarray(pixels).reshape(-1, 3) / 255
    for key, values in samples.items():
        assert stats[key]["count"] == [10]
        for name, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
            np.testing.assert_allclose(np.ravel(stats[key][name]), np.atleast_1d(fn(values, axis=0)), atol=1e-10)
    lines = (root / "meta/nexus_lineage.jsonl").read_text().splitlines()
    assert len(lines) == 3
    for i, (line, row) in enumerate(zip(lines, dataset["episodes"], strict=True)):
        assert row["nexus/seed"] == i
        assert json.loads(line) == {"episode_index": i, **json.loads(row["nexus/lineage_json"])}


@pytest.mark.parametrize("damage", ["lineage", "stats", "index", "timestamp"])
def test_verify_rejects_inconsistent_later_chunk(tmp_path, damage):
    from nexus.data.exporter import export_episodes
    from nexus.data.reader import verify_dataset

    root = export_episodes(recordings(tmp_path), tmp_path / "dataset", chunks_size=2)
    if damage == "lineage":
        path = root / "meta/nexus_lineage.jsonl"
        path.write_text(path.read_text().replace('"Shift"', '"Move"'))
    elif damage == "stats":
        path = root / "meta/stats.json"
        stats = json.loads(path.read_text())
        stats["action"]["std"] = [0]
        path.write_text(json.dumps(stats))
    else:
        path = root / "data/chunk-001/file-000.parquet"
        table = pq.read_table(path)
        column = table[damage]
        table = table.set_column(table.schema.get_field_index(damage), damage, pa.array([0] * 3, column.type))
        pq.write_table(table, path)
    with pytest.raises(ValueError, match=damage):
        verify_dataset(root)


def test_seeded_randomization_precedes_gates_and_matches_compiled_model(tmp_path, monkeypatch):
    from nexus.scenes.gates import SceneGates

    compiler = SceneCompiler()
    scene = SceneRegistry().get("franka_tabletop_cubes")
    scene = replace(scene, layout={**scene.layout, "lights": [
        dict(pos=[0, 0, 1], dir=[0, 0, -1], diffuse=[.5] * 3, ambient=[.1] * 3)]})
    base_path, _ = compiler.compile(scene, tmp_path / "base", 12)
    base = mj.MjModel.from_xml_path(str(base_path))
    options = dict(lighting=True, color={"delta": .05}, camera=True, physics={"mass_pct": .1})
    off, meta = compiler.compile(scene, tmp_path / "off", 12, randomization=dict.fromkeys(options, False))
    assert base_path.read_bytes() == off.read_bytes() and meta["randomization"] == {}
    verified = []
    verify = SceneGates.verify

    def capture(path, metadata):
        verified.append(path.read_bytes())
        return verify(path, metadata)

    monkeypatch.setattr(SceneGates, "verify", staticmethod(capture))
    path, meta = compiler.compile(scene, tmp_path / "on", 12, randomization=options)
    assert verified[-1] == path.read_bytes() and all(meta["gates"].values())
    record = meta["randomization"]
    same, again = compiler.compile(scene, tmp_path / "again", 12, randomization=options)
    assert path.read_bytes() == same.read_bytes() and record == again["randomization"]
    _, different = compiler.compile(scene, tmp_path / "other", 13, randomization=options)
    assert record != different["randomization"]
    model = mj.MjModel.from_xml_path(str(path))
    assert not np.allclose(model.light_dir, base.light_dir)
    assert not np.allclose(model.light_diffuse, base.light_diffuse)
    assert not np.allclose(model.light_ambient, base.light_ambient)
    np.testing.assert_allclose(record["lighting"]["0"]["dir"], model.light_dir[0])
    assert 0 < np.max(abs(model.cam_pos - base.cam_pos)) <= .02
    assert not np.allclose(model.cam_quat, base.cam_quat)
    np.testing.assert_allclose(record["camera"]["workcell"]["quat"], model.camera("workcell").quat)
    for name in ("red_cube_geom", "blue_cube_geom", "table"):
        assert 0 < np.max(abs(model.geom(name).rgba - base.geom(name).rgba)) <= .05
        np.testing.assert_allclose(record["color"][name], model.geom(name).rgba)
    assert not np.allclose(model.geom("red_cube_geom").friction, base.geom("red_cube_geom").friction)
    np.testing.assert_allclose(record["physics"]["friction"]["red_cube_geom"], model.geom("red_cube_geom").friction)
    assert 0 < abs(model.body("blue_cube").mass[0] / .045 - 1) <= .1
    assert model.body("blue_cube").mass[0] == record["physics"]["mass"]["blue_cube"]


def test_color_preserves_inherited_material_and_mesh(tmp_path):
    from xml.etree import ElementTree as ET
    from nexus.batch.randomization import apply_randomization

    root = ET.fromstring("""
    <mujoco>
      <default><default class="painted"><geom material="paint"/></default></default>
      <asset>
        <texture name="tex" type="2d" builtin="checker" width="8" height="8"/>
        <material name="paint" texture="tex"/>
        <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
      </asset>
      <worldbody>
        <body name="item">
          <geom name="painted" class="painted" type="box" size=".1 .1 .1"/>
          <geom name="mesh" type="mesh" mesh="tet"/>
          <geom name="plain" type="sphere" size=".01"/>
        </body>
      </worldbody>
    </mujoco>""")
    record = apply_randomization(root, tmp_path / "test.xml", {"item": {"body": "item"}}, {"color": True}, 3)
    assert set(record["color"]) == {"plain"}
    assert "rgba" not in root.find(".//geom[@name='mesh']").attrib
    assert "rgba" not in root.find(".//geom[@name='painted']").attrib


def test_run_and_batch_defaults():
    for command, extra in (("run", []), ("batch", ["--episodes", "1"])):
        args = cli._parser().parse_args([command, "--task", "demo", "--output", "out", *extra])
        assert (args.width, args.height, args.retries) == (640, 480, 0)


def test_cli_batch_spawns_six_real_episodes(tmp_path):
    from nexus.data.reader import verify_dataset

    result = subprocess.run([sys.executable, "-m", "nexus.cli", "batch", "--task", "stack_red_on_blue",
                             "--episodes", "6", "--workers", "2", "--width", "160", "--height", "120",
                             "--output", tmp_path], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "batch_report.json").read_text())
    assert json.loads(result.stdout) == report
    assert report["accepted"] == report["requested"] == 6 and report["failed"] == 0
    assert report["failure_reasons"] == {} and report["acceptance_rate"] == 1.
    assert [row["seed"] for row in report["episodes"]] == list(range(6))
    assert all(row["status"] == "accepted" and row["retries_used"] == 0 for row in report["episodes"])
    root = tmp_path / "dataset"
    assert Path(report["dataset"]) == root
    info = verify_dataset(root)
    assert info["total_episodes"] == 6 and info["total_tasks"] == 1
    assert info["features"]["observation.images.wrist"]["shape"] == [120, 160, 3]
    assert {p.name for p in tmp_path.iterdir()} == {"dataset", "batch_report.json"}


def test_paraphrase_rotates_without_changing_task(tmp_path, monkeypatch):
    from nexus.data.lineage import build_lineage
    from nexus.data.reader import read_dataset

    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    original = build_lineage(task.instruction, task, scene, AssetRegistry(), 0, "task", {})
    labels = ["Put red on blue.", "Set red atop blue.", "Stack red over blue."]
    llm = FakeLLM([{"paraphrases": labels}])
    monkeypatch.setattr(cli, "QwenClient", lambda: llm)
    args = cli._parser().parse_args(["batch", "--task", task.id, "--episodes", "4",
                                    "--paraphrase", "3", "--width", "32", "--height", "24",
                                    "--output", str(tmp_path)])
    report = cli.dispatch(args)
    assert len(llm.calls) == 1 and report["paraphrases"] == labels
    dataset = read_dataset(tmp_path / "dataset")
    assert dataset["tasks"] == labels
    assert [e["instruction"] for e in dataset["lineage"]] == labels + labels[:1]
    assert {e["task_hash"] for e in dataset["lineage"]} == {original.task_hash}
    assert {e["scene_hash"] for e in dataset["lineage"]} == {original.scene_hash}


def test_run_retry_reuses_natural_language_plan(tmp_path, monkeypatch):
    from nexus.runtime import runner

    task = TaskRegistry().get("stack_red_on_blue")
    parsed = dict(id="stack", robot=task.robot, scene=task.scene,
                  entities=[dict(mention=name, asset=name, kind="object") for name in task.objects],
                  goal=task.goal, checks=[], params={})
    llm = FakeLLM([parsed, {"steps": task.steps}])
    monkeypatch.setattr(cli, "QwenClient", lambda: llm)
    real_verify = runner.verify_episode
    seeds = []

    def reject_first(task, plan, frames, meta, spans, skills):
        seeds.append(meta["seed"])
        if meta["seed"] == 0:
            return AcceptanceReport(False, {"contact": False})
        return real_verify(task, plan, frames, meta, spans, skills)

    monkeypatch.setattr(runner, "verify_episode", reject_first)
    args = cli._parser().parse_args(["run", "--instruction", task.instruction, "--retries", "1",
                                    "--output", str(tmp_path), "--width", "32", "--height", "24"])
    result = cli.dispatch(args)
    assert seeds == [0, 1] and result["seed"] == 1 and result["retries_used"] == 1
    assert len(llm.calls) == 2
    entry = json.loads((tmp_path / "dataset/meta/nexus_lineage.jsonl").read_text())
    assert entry["planner"] == "llm" and entry["seed"] == 1
    assert set(entry["asset_hashes"]) == {task.robot, *task.objects}


def test_failed_slots_excluded_and_randomization_recorded(tmp_path, monkeypatch):
    import yaml
    from nexus.data.reader import read_dataset

    task = TaskRegistry().get("stack_red_on_blue")
    source = tmp_path / "task.yaml"
    source.write_text(yaml.safe_dump({**asdict(task), "randomization": {"lighting": True, "color": True}}))
    compile_scene = SceneCompiler.compile
    samples = {}

    def gate(self, scene, output, seed, **kwargs):
        if seed < 3:
            raise SceneGateError("unstable support")
        path, meta = compile_scene(self, scene, output, seed, **kwargs)
        samples[seed] = meta["randomization"]
        return path, meta

    monkeypatch.setattr(SceneCompiler, "compile", gate)
    args = cli._parser().parse_args(["batch", "--task", str(source), "--retries", "1", "--episodes", "2",
                                    "--output", str(tmp_path), "--width", "32", "--height", "24"])
    report = cli.dispatch(args)
    assert report["failed"] == report["accepted"] == 1 and report["acceptance_rate"] == .5
    assert report["failure_reasons"] == {"unstable support": 1}
    failed, success = report["episodes"]
    assert failed["status"] == "failed" and failed["failure_reason"] == "unstable support"
    assert [failed["seed"], success["seed"]] == [1, 3]
    assert failed["retries_used"] == success["retries_used"] == 1
    entry, = read_dataset(tmp_path / "dataset")["lineage"]
    assert entry["episode_index"] == 0 and entry["seed"] == 3
    assert entry["randomization"] == samples[3] and set(samples[3]) == {"lighting", "color"}


def test_no_accepted_slots_writes_report_only(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        raise SceneGateError("unreachable")

    monkeypatch.setattr(SceneCompiler, "compile", reject)
    args = cli._parser().parse_args(["batch", "--task", "stack_red_on_blue", "--episodes", "2",
                                    "--output", str(tmp_path)])
    cli.dispatch(args)
    report = json.loads((tmp_path / "batch_report.json").read_text())
    assert report["failure_reasons"] == {"unreachable": 2}
    assert report["dataset"] is None and not (tmp_path / "dataset").exists()


def test_lost_contact_retries_and_exhaustion_preserves_prior_success(tmp_path, monkeypatch):
    from nexus.robots.franka_panda import FrankaPandaAdapter
    from nexus.data.reader import verify_dataset

    close = FrankaPandaAdapter.close_gripper
    calls = []

    def miss_grasp(self, name):
        calls.append(name)
        # Require actual load on the other, ungrasped body to trigger the hardware adapter's rejection.
        close(self, name if len(calls) == 2 else "blue_cube")

    monkeypatch.setattr(FrankaPandaAdapter, "close_gripper", miss_grasp)
    args = cli._parser().parse_args(["batch", "--task", "stack_red_on_blue", "--episodes", "2",
                                    "--width", "32", "--height", "24", "--retries", "1",
                                    "--output", str(tmp_path)])
    report = cli.dispatch(args)
    first, second = report["episodes"]
    assert first["status"] == "accepted" and first["seed"] == 1
    assert second["status"] == "failed" and second["seed"] == 3
    assert "contact" in second["failure_reason"] and len(calls) == 4
    assert verify_dataset(tmp_path / "dataset")["total_episodes"] == 1


def test_direct_simulation_retains_source_lineage(tmp_path):
    from nexus.planning.task_plan import task_plan
    from nexus.runtime.runner import EpisodeRunner

    task = replace(TaskRegistry().get("stack_red_on_blue"), randomization={"camera": True})
    scene = SceneRegistry().get(task.scene)
    result = EpisodeRunner().run(scene, task_plan(task), tmp_path, seed=2, task=task)
    assert result.lineage.seed == 2 and result.lineage.planner == "task"
    assert result.lineage.randomization == json.loads((tmp_path / "scene_meta.json").read_text())["randomization"]
    assert set(result.lineage.randomization) == {"camera"}


def test_cpu_replay_uses_scene_lighting(tmp_path, monkeypatch):
    from nexus.rendering.mujoco_renderer import render_episode

    monkeypatch.setenv("MUJOCO_GL", "disable")
    levels = []
    for intensity in (.2, .8):
        source = tmp_path / "scene.xml"
        source.write_text(f"""<mujoco><worldbody>
          <camera name="top" pos="0 0 1"/>
          <light pos="0 0 1" dir="0 0 -1" diffuse="{intensity} {intensity} {intensity}"/>
          <geom type="plane" size="1 1 .01" rgba=".6 .6 .6 1"/>
        </worldbody></mujoco>""")
        bundle = EpisodeBundle(source, "robot", "Observe", [dict(time=0, qpos=[], ctrl=[])],
                               ("top",), AcceptanceReport(True, {"sync": True}))
        rendered = render_episode(bundle, tmp_path / str(intensity), 32, 24, rgb_only=True)
        with av.open(str(rendered["top"]["rgb"])) as video:
            levels.append(next(video.decode(video=0)).to_ndarray(format="rgb24").mean())
    assert levels[1] > levels[0]


def test_lineage_tracks_nested_model_with_separate_compiler(tmp_path):
    from nexus.data.lineage import build_lineage

    (tmp_path / "asset.yaml").write_text("id: robot\nkind: robot\nmjcf: root.xml\n")
    (tmp_path / "root.xml").write_text(
        '<mujoco><compiler meshdir="outer"/><asset><model file="arm.xml"/></asset></mujoco>')
    (tmp_path / "arm.xml").write_text(
        '<mujoco><compiler meshdir="inner"/><asset><mesh file="arm.stl"/></asset></mujoco>')
    (tmp_path / "inner").mkdir()
    mesh = tmp_path / "inner/arm.stl"
    task = TaskSpec("task", "Move", "robot")
    scene = SceneSpec("stage", "robot")
    assets = AssetRegistry(tmp_path)
    mesh.write_bytes(b"initial")
    first = build_lineage("Move", task, scene, assets, 0, "task", {})
    mesh.write_bytes(b"changed")
    second = build_lineage("Move", task, scene, assets, 0, "task", {})
    assert first.asset_hashes["robot"] != second.asset_hashes["robot"]


def test_randomization_categories_have_independent_seed_streams(tmp_path):
    compiler = SceneCompiler()
    scene = SceneRegistry().get("franka_tabletop_cubes")
    _, camera = compiler.compile(scene, tmp_path / "camera", 0, randomization={"camera": True})
    _, both = compiler.compile(scene, tmp_path / "both", 0, randomization={"camera": True, "lighting": True})
    assert camera["randomization"]["camera"] == both["randomization"]["camera"]
    assert camera["objects"] == both["objects"]


def test_direct_serial_batch_loads_extensions(tmp_path, monkeypatch):
    from nexus.batch.orchestrator import run_batch
    from nexus.core.registry import SKILLS
    from nexus.planning.task_plan import task_plan

    # Register this temporary provider only for the lifetime of the test.
    monkeypatch.setattr(SKILLS, "_entries", SKILLS._entries.copy())
    extension = tmp_path / "provider"
    extension.mkdir()
    (extension / "hold.py").write_text("""
from nexus.core.registry import register_skill
from nexus.core.skill_registry import BaseSkill, SkillSpec

@register_skill
class Hold(BaseSkill):
    spec = SkillSpec("hold_sample_pose", "Hold current pose", {})
    def execute(self, ctx):
        ctx.robot.wait(.1)
""")
    task = replace(TaskRegistry().get("stack_red_on_blue"), goal=[], steps=[{"skill": "hold_sample_pose"}])
    scene = SceneRegistry().get(task.scene)
    report = run_batch(task, scene, task_plan(task), tmp_path, episodes=1, extensions=[extension],
                       width=32, height=24)
    assert report["accepted"] == 1
