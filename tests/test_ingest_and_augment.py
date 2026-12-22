"""End-to-end tests use verified files and live, continuously stepped models."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest

from nexus.assets.asset_registry import AssetRegistry
from nexus.batch.orchestrator import run_batch
from nexus.core.errors import ValidationError
from nexus.data import reader
from nexus.data.lerobot_v3 import manifest, write_json
from nexus.planning.task_plan import task_plan
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    root = tmp_path_factory.mktemp("demo")
    report = run_batch(task, scene, task_plan(task), root, episodes=1, seed=12, width=64, height=48)
    assert report["accepted"] == 1
    return task, scene, root / "dataset"


@pytest.mark.parametrize("feature", ["observation.state", "action"])
def test_channel_differences_are_explicit(demo, tmp_path, feature):
    from nexus.data.ingest import ingest_dataset

    task, scene, source = demo
    dataset = shutil.copytree(source, tmp_path / "bad")
    info = reader.verify_dataset(dataset)
    names = info["features"][feature]["names"]
    a, b, c = names[:3]
    names[:3] = [b, a, "different_axis"]
    write_json(dataset / "meta/info.json", info)
    write_json(dataset / "files-manifest.json", manifest(dataset))
    with pytest.raises(ValidationError) as error:
        ingest_dataset(dataset, task.robot, scene, tmp_path / "out")
    assert all(word in str(error.value) for word in
               (feature, a, b, c, "missing", "extra", "different_axis", "reordered"))


def test_ingest_cli_replays_every_seed_and_checks_goals(tmp_path):
    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    run_batch(task, scene, task_plan(task), tmp_path, episodes=2, seed=3, width=64, height=48)
    out = tmp_path / "replay"
    subprocess.run([sys.executable, "-m", "nexus.cli", "ingest", tmp_path / "dataset", "--robot",
                    task.robot, "--scene", scene.id, "--task", task.id, "--output", out], check=True)
    report = json.loads((out / "replay_report.json").read_bytes())
    assert report["total_episodes"] == report["replayed"] == report["accepted"] == 2
    assert report["acceptance_rate"] == 1
    episodes = json.loads((out / "ingested.json").read_bytes())["episodes"]
    assert episodes[0]["poses"] != episodes[1]["poses"]
    for row, ep in zip(report["episodes"], episodes, strict=True):
        assert all(row["checks"].values())
        assert {"sync", "stable", "1_pick", "2_place_on", "3_retreat", "goal:on:red_cube:blue_cube"} <= row["checks"].keys()
        frames = [json.loads(line) for line in (out / ep["physics"]).read_text().splitlines()]
        assert {"qpos", "ctrl", "contacts", "positions", "orientations", "ee_pos", "ee_quat",
                "finger_opening", "time", "state", "action", "sites", "joints"} <= frames[0].keys()
        model = mj.MjModel.from_xml_path(str(out / ep["scene_xml"]))
        assert mj.mjtEq.mjEQ_WELD not in model.eq_type
        data = mj.MjData(model)
        for frame in frames:
            data.ctrl[:] = frame["action"]
            mj.mj_step(model, data, nstep=10)
            np.testing.assert_array_equal(frame["qpos"], data.qpos)
        assert frames[-1]["positions"]["red_cube"][2] > .058


def test_pose_override_and_failed_task_check(demo, tmp_path):
    from nexus.core.registry import register_check
    from nexus.data.ingest import ingest_dataset

    @register_check("test_no_contacts")
    def no_contacts(evidence, task):
        return not any(f["contacts"] for f in evidence.frames)

    task, scene, dataset = demo
    overrides = tmp_path / "episodes_poses.json"
    poses = {"red_cube": [.43, -.13, .02, 0, 0, 0, 1], "blue_cube": [.44, .13, .02]}
    write_json(overrides, {"0": poses})
    report = ingest_dataset(dataset, task.robot, scene, tmp_path, poses_path=overrides,
                            task=replace(task, checks=["test_no_contacts"]))
    assert report["accepted"] == 0 and not report["episodes"][0]["checks"]["test_no_contacts"]
    ep, = json.loads((tmp_path / "ingested.json").read_bytes())["episodes"]
    np.testing.assert_allclose(ep["poses"]["red_cube"], poses["red_cube"])


def test_one_demo_ten_retargeted_samples(demo, tmp_path):
    from nexus.data.augment import augment_ingested
    from nexus.data.ingest import ingest_dataset

    task, scene, dataset = demo
    root = tmp_path / "ingested"
    assert ingest_dataset(dataset, task.robot, scene, root, task=task)["accepted"] == 1
    report = augment_ingested(root, tmp_path, samples=10, workers=2, width=160, height=120)
    assert report["requested"] == report["accepted"] + report["failed"] == 10
    assert report["acceptance_rate"] >= .6, report
    assert reader.verify_dataset(tmp_path / "dataset")["total_episodes"] == report["accepted"]
    result = reader.read_dataset(tmp_path / "dataset")
    parent = f"{dataset}#ep0"
    assert {r["parent_episode_id"] for r in result["lineage"]} == {parent}
    assert {r["nexus/parent_episode_id"] for r in result["episodes"]} == {parent}
    assert [r["seed"] for r in report["episodes"]] == list(range(10))
    accepted = [r for r in report["episodes"] if r["status"] == "accepted"]
    assert all(r["checks"]["goal:on:red_cube:blue_cube"] for r in accepted)
    assert len({tuple(r["poses"]["red_cube"]) for r in accepted}) == len(accepted)
    actions = result["data"]["action"].to_pylist()
    assert len({tuple(actions[r["dataset_from_index"] + 100]) for r in result["episodes"]}) > 1


@pytest.mark.skipif("CELL_CYCLE_SOURCE" not in os.environ, reason="requires the licensed recording")
def test_real_recording_round_trip(tmp_path):
    from cell_cycle.route_b import import_recording
    from cell_cycle.trajectory import ACTUATORS, STATE

    source = Path(os.environ["CELL_CYCLE_SOURCE"])
    report = import_recording(source, tmp_path, width=96, height=72)
    info = reader.verify_dataset(tmp_path / "dataset")
    asset = AssetRegistry().get("g2_o6")
    assert tuple(info["features"]["observation.state"]["names"]) == asset.state_names == STATE
    assert tuple(info["features"]["action"]["names"]) == asset.action_names == ACTUATORS
    assert info["splits"] == {"validation": "0:1"}
    assert report == json.loads((tmp_path / "ingested/replay_report.json").read_bytes())
    assert report["accepted"] == report["replayed"] == 1
    episode, = report["episodes"]
    assert episode["checks"]["replay_fidelity"] and episode["checks"]["sync"]
    assert episode["details"]["physics_steps"] == 610816
    assert episode["details"]["control_rows"] == 38176
    assert episode["details"]["stages"] == list(range(1, 16))
    assert episode["details"]["source_physical_acceptance"] is False
    with np.load(source / "timeline.npz") as capture:
        expected = capture["ctrl"][::5, 2:16].astype(np.float32)
    actions = np.asarray(reader.read_dataset(tmp_path / "dataset")["data"]["action"].to_pylist())
    np.testing.assert_array_equal(actions[:, 3:17], expected)


def test_inconsistent_control_metadata_and_seed_are_rejected(demo, tmp_path):
    from nexus.data.ingest import ingest_dataset

    task, scene, source = demo
    dataset = shutil.copytree(source, tmp_path / "bad")
    path = dataset / "control-spec.json"
    control = json.loads(path.read_bytes())
    control["action_fields"].reverse()
    write_json(path, control)
    write_json(dataset / "files-manifest.json", manifest(dataset))
    with pytest.raises(ValidationError, match="reordered"):
        ingest_dataset(dataset, task.robot, scene, tmp_path / "out")
    layout = dict(scene.layout, region_xy=[[.4, .5], [-.15, .15]])
    with pytest.raises(ValidationError, match="scene"):
        ingest_dataset(source, task.robot, replace(scene, layout=layout), tmp_path / "wrong_scene")


def test_user_v3_without_nexus_metadata_needs_poses_for_random_layout(demo, tmp_path):
    import pyarrow.parquet as pq
    from nexus.data.ingest import ingest_dataset

    task, scene, source = demo
    dataset = shutil.copytree(source, tmp_path / "user")
    path = next((dataset / "meta/episodes").rglob("*.parquet"))
    table = pq.read_table(path)
    pq.write_table(table.drop([c for c in table.column_names if c.startswith("nexus/")]), path)
    for name in ("control-spec.json", "meta/nexus_lineage.jsonl", "files-manifest.json"):
        (dataset / name).unlink()
    with pytest.raises(ValidationError, match="poses"):
        ingest_dataset(dataset, task.robot, scene, tmp_path / "no_poses")
    poses = tmp_path / "episodes_poses.json"
    write_json(poses, [{"red_cube": [.4201319132973514, .15189600057220437, .02],
                        "blue_cube": [.41029126, -.10904, .02]}])
    result = ingest_dataset(dataset, task.robot, scene, tmp_path / "known", poses_path=poses)
    assert result["accepted"] == 1 and result["episodes"][0]["checks"]["sync"]


def test_wrong_object_motion_does_not_count_as_transport():
    from nexus.data.augment import Transfer, _transport_checks

    frames = [dict(positions={"part": [0, 0, .02]}, finger_bodies=["a", "b"],
                   contacts=[("part", "table", 1.)]) for _ in range(40)]
    frames[5]["contacts"].append(("part", "a", 1.))
    checks = _transport_checks(frames, [Transfer(4, 24, "part", None)], 50)
    assert not all(checks.values())


def test_object_frame_rotation_changes_position_and_orientation():
    from scipy.spatial.transform import Rotation
    from nexus.data.augment import _transform

    xyz, rot = _transform(np.array([[1., 2., 0.]]), Rotation.from_euler("x", [90], degrees=True),
                          [1, 1, 0, 1, 0, 0, 0], [4, 5, 1, 2**-.5, 0, 0, 2**-.5])
    np.testing.assert_allclose(xyz, [[3, 5, 1]])
    np.testing.assert_allclose(rot.apply([0, 0, 1]).reshape(3), [1, 0, 0], atol=1e-12)


def test_task_checks_cannot_override_failed_physics(tmp_path):
    from nexus.core.registry import register_check
    from nexus.data.ingest import PhysicsReplay
    from nexus.scenes.compiler import SceneCompiler

    @register_check("test_shared_name")
    def positive(evidence, task):
        return True

    task = replace(TaskRegistry().get("stack_red_on_blue"), goal=[], steps=[], checks=["test_shared_name"])
    scene = SceneRegistry().get(task.scene)
    assets = AssetRegistry()
    xml, meta = SceneCompiler(assets).compile(scene, tmp_path)
    replay = PhysicsReplay(scene, assets.get(task.robot), task, 50, xml, meta)
    for _ in range(2):
        replay.step(replay.data.ctrl.copy())
    bundle = replay.bundle(task.instruction, checks={"test_shared_name": False})
    assert not bundle.acceptance.accepted and not bundle.acceptance.checks["test_shared_name"]


def test_recorded_randomization_reconstructs_world_without_task(tmp_path):
    from nexus.data.ingest import ingest_dataset
    from nexus.scenes.compiler import SceneCompiler

    task = replace(TaskRegistry().get("stack_red_on_blue"),
                   randomization=dict(color=True, camera=True, physics={"mass_pct": .08}, lighting=True))
    scene = SceneRegistry().get(task.scene)
    run_batch(task, scene, task_plan(task), tmp_path, episodes=1, seed=5, width=32, height=24)
    expected, _ = SceneCompiler().compile(scene, tmp_path / "expected", 5, randomization=task.randomization)
    replay = tmp_path / "replay"
    assert ingest_dataset(tmp_path / "dataset", task.robot, scene, replay)["accepted"] == 1
    saved = replay / "episodes/000000/scene.xml"
    assert saved.read_bytes() == expected.read_bytes()
