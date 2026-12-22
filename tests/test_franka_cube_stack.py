"""Full offline pipeline, including a controls-only replay with no object writes."""
import json
from pathlib import Path

import av
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
import pytest

from nexus.scenes.scene_registry import SceneRegistry
from nexus.planning.nl_compiler import NLCompiler
from nexus.runtime.acceptance import verify_episode
from nexus.runtime.runner import EpisodeRunner
from nexus.rendering.mujoco_renderer import render_episode
from nexus.data.lerobot_exporter import export_episode, verify_dataset
from nexus.robots.franka_panda import FrankaPandaAdapter


@pytest.mark.parametrize("seed", [2, 42, 101])
def test_real_stack_and_synchronized_export(tmp_path, seed, monkeypatch):
    scene = SceneRegistry().get("franka_tabletop_cubes")
    plan = NLCompiler().compile(scene, "使用franka机械臂，将桌面上的红色方块放在蓝色方块上")
    assert [step["skill"] for step in plan.steps] == ["grasp", "lift", "place_on", "retreat"]
    commands = []
    step = mj.mj_step

    def record(model, data, *args, **kwargs):
        if not args and not kwargs:
            commands.append(data.ctrl.copy())
        return step(model, data, *args, **kwargs)

    monkeypatch.setattr(mj, "mj_step", record)
    bundle = EpisodeRunner().run(scene, plan, tmp_path, seed)
    monkeypatch.setattr(mj, "mj_step", step)
    assert bundle.acceptance.accepted, bundle.acceptance
    assert all(json.loads((tmp_path / "scene_meta.json").read_text())["gates"].values())
    model = mj.MjModel.from_xml_path(str(bundle.scene_xml))
    assert model.neq == 0
    assert model.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC and model.opt.impratio >= 10
    for name in ("panda_leftpad", "panda_rightpad", "red_cube_geom"):
        assert model.geom(name).condim[0] == 4
    # Replay actual servo inputs at 500 Hz from the original XML. No recorded state
    # is fed into this simulation. All measured positions must agree every 20 ms.
    replay = mj.MjData(model)
    FrankaPandaAdapter.initialize(model, replay)
    assert len(commands) // 10 == len(bundle.frames)
    for i, ctrl in enumerate(commands, 1):
        replay.ctrl[:] = ctrl
        step(model, replay)
        if i % 10 == 0:
            np.testing.assert_allclose(replay.qpos, bundle.frames[i // 10 - 1]["qpos"], atol=1e-9, rtol=0)
    last = bundle.frames[-1]
    assert last["positions"]["red_cube"][2] > last["positions"]["blue_cube"][2] + .038
    meta = json.loads((tmp_path / "scene_meta.json").read_text())
    spans = bundle.acceptance.details["spans"]
    checks = bundle.acceptance.checks
    assert checks["1_grasp"] and checks["2_lift"] and checks["3_place_on"]
    assert checks["goal:on:red_cube:blue_cube"]
    damaged = [dict(f, contacts=[]) for f in bundle.frames]
    report = verify_episode(None, plan, damaged, meta, spans, EpisodeRunner().skills)
    assert not report.accepted and not report.checks["goal:on:red_cube:blue_cube"]
    damaged = bundle.frames[:-1] + [dict(last, contacts=[])]
    report = verify_episode(None, plan, damaged, meta, spans, EpisodeRunner().skills)
    assert report.checks["3_place_on"] and not report.checks["goal:on:red_cube:blue_cube"]

    rendered = render_episode(bundle, tmp_path / "render", width=96, height=72)
    dataset = export_episode(bundle, rendered, tmp_path / "dataset")
    info = verify_dataset(dataset)
    count = len(bundle.frames)
    assert info["codebase_version"] == "v3.0" and info["total_frames"] == count
    table = pq.read_table(dataset / "data/chunk-000/file-000.parquet")
    assert len(table) == count and table["observation.state"].type.list_size == 9
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(count)/50, atol=1e-6)
    assert set(rendered) == {"workcell", "wrist"}
    for cam, files in rendered.items():
        depth = np.load(files["depth"], mmap_mode="r")
        mask = np.load(files["segmentation"], mmap_mode="r")
        assert depth.shape == mask.shape == (count, 72, 96)
        assert depth.dtype == np.float32 and np.isfinite(depth).all() and depth.min() > 0
        assert mask.dtype == np.int32 and (mask == model.geom("red_cube_geom").id).any()
        with av.open(str(dataset / f"videos/observation.images.{cam}/chunk-000/file-000.mp4")) as container:
            assert sum(1 for _ in container.decode(video=0)) == count
