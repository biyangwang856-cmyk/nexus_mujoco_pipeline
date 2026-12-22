"""Exercise semantic labels on real camera frames and the documented YAML workflow."""
import json
import re
import shutil
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest

from nexus import ROOT
from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import AcceptanceReport, EpisodeBundle, SceneSpec
from nexus.core.errors import ValidationError
from nexus.data import reader
from nexus.rendering.mujoco_renderer import render_episode
from nexus.rendering.photoreal import check_segmentation_consistency
from nexus.rendering.semantics import build_semantics
from nexus.scenes.compiler import SceneCompiler


@pytest.mark.assets("battery-lab")
def test_render_resolves_every_geom_including_instances_and_child_bodies(tmp_path):
    assets = AssetRegistry()
    xml, meta = SceneCompiler(assets).compile("franka_cleaner_stage", tmp_path)
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    frames = []
    for _ in range(2):
        mj.mj_step(model, data, nstep=10)
        frames.append(dict(time=data.time, qpos=data.qpos.copy(), ctrl=data.ctrl.copy()))
    bundle = EpisodeBundle(xml, meta["robot"], "", frames, tuple(meta["cameras"]),
                           AcceptanceReport(True, meta["gates"]))
    output = tmp_path / "render"
    rendered = render_episode(bundle, output)
    manifest = json.loads((output / "render.json").read_bytes())
    assert manifest["semantics"] == "semantics.json"
    semantics = json.loads((output / manifest["semantics"]).read_bytes())
    assert set(semantics) == {str(i) for i in range(model.ngeom)}

    visible = set()
    assert set(rendered) == {"workcell", "wrist"}
    for paths in rendered.values():
        assert paths["rgb"].stat().st_size > 0
        mask = np.load(paths["segmentation"])
        assert mask.shape == np.load(paths["depth"]).shape == (2, 120, 160)
        visible.update(int(i) for i in np.unique(mask) if i >= 0)
    assert {semantics[str(i)]["kind"] for i in visible} == {"robot", "object", "instrument", "environment"}

    # Instance name, MJCF body name and library ID can all differ.
    owners = {"panda_link0": assets.get("franka_panda"),
              "cleaning_part": assets.get("cleaning_block_36mm"),
              "uc_station": assets.get("scientz_cleaner"), "world": None}
    for i in range(model.ngeom):
        body = model.geom_bodyid[i]
        owner = owners[model.body(model.body_rootid[body]).name]
        assert semantics[str(i)] == {
            "geom_name": model.geom(i).name, "body_name": model.body(body).name,
            "asset": owner.id if owner else None, "kind": owner.kind if owner else "environment",
            "tags": list(owner.tags) if owner else [],
        }

    rgb = tmp_path / "rgb"
    videos = render_episode(bundle, rgb, rgb_only=True)
    assert all(set(paths) == {"rgb"} for paths in videos.values())
    assert "semantics" not in json.loads((rgb / "render.json").read_bytes())
    assert not (rgb / "semantics.json").exists()


def test_instrument_owns_all_attached_geoms_after_scene_assembly(tmp_path):
    assets = AssetRegistry(shutil.copytree(ROOT / "library/assets", tmp_path / "assets"))
    source = tmp_path / "meter"
    source.mkdir()
    (source / "asset.yaml").write_text("id: meter\nkind: instrument\nmjcf: meter.xml\ntags: [sensor]\n")
    (source / "meter.xml").write_text("""
        <mujoco><worldbody>
          <body name="base"><geom size=".01"/></body>
          <body name="display" pos=".6 .3 .1"><geom size=".01"/></body>
          <geom name="lamp" pos=".6 .3 .2" size=".01"/>
        </worldbody></mujoco>
    """)
    assets.register(source)
    scene = SceneSpec("demo", "franka_panda", instruments=[{"asset": "meter", "name": "device"}],
                      layout={"positions": {"device": [.6, .3, .01]}})
    xml, meta = SceneCompiler(assets).compile(scene, tmp_path / "scene")
    model = mj.MjModel.from_xml_path(str(xml))
    labels = build_semantics(model, meta, assets)
    parts = [r for r in labels.values() if r["asset"] == "meter"]
    assert {r["body_name"] for r in parts} == {"device", "device_display", "world"}
    assert all(r["kind"] == "instrument" and r["tags"] == ["sensor"] for r in parts)
    assert labels[str(model.geom("table").id)]["kind"] == "environment"


def test_identical_and_ignored_masks_are_consistent():
    mask = np.array([[-1, 1], [1, 2]], dtype=np.int32)
    result = check_segmentation_consistency(mask, mask.copy())
    assert result == {"passed": True, "threshold": .85, "min_iou": 1., "mean_iou": 1.,
                      "per_label": {-1: 1., 1: 1., 2: 1.}}
    ignored = check_segmentation_consistency(mask, mask, ignore_ids=(-1, 1, 2))
    assert ignored["passed"] and ignored["min_iou"] == ignored["mean_iou"] == 1.
    assert ignored["per_label"] == {}


def test_iou_counts_shifted_missing_and_new_labels_over_all_frames():
    before = np.array([[[-1, 1, 1, 2]], [[2, 2, 3, -1]]])
    after = np.array([[[-1, -1, 1, 1]], [[2, 2, 4, -1]]])
    result = check_segmentation_consistency(before, after, ignore_ids=(-1,))
    assert result["passed"] is False
    assert result["per_label"] == {1: 1/3, 2: 2/3, 3: 0., 4: 0.}
    assert result["min_iou"] == 0 and result["mean_iou"] == .25
    boundary = check_segmentation_consistency(before, after, ignore_ids=(-1, 3, 4), min_iou=1/3)
    assert boundary["passed"] is True and boundary["threshold"] == boundary["min_iou"] == 1/3
    assert boundary["mean_iou"] == .5


def test_iou_rejects_shape_mismatch_and_invalid_thresholds():
    mask = np.zeros((2, 3), dtype=np.int32)
    with pytest.raises(ValidationError, match="shape"):
        check_segmentation_consistency(mask, mask[:1])
    for threshold in (-.01, 1.01, np.nan):
        with pytest.raises(ValidationError, match="min_iou"):
            check_segmentation_consistency(mask, mask, min_iou=threshold)


def test_readme_yaml_onboarding_and_batch(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    asset, scene, task = re.findall(r"<<'YAML'\n(.*?)\nYAML", readme, re.S)
    library = shutil.copytree(ROOT / "library", tmp_path / "library")

    def cli(*args):
        result = subprocess.run([sys.executable, "-m", "nexus.cli", "--library", library, *args],
                                check=True, stdout=subprocess.PIPE, text=True)
        return json.loads(result.stdout)

    source = tmp_path / "yellow_cube"
    source.mkdir()
    (source / "asset.yaml").write_text(asset)
    assert cli("asset", "register", source)["id"] == "yellow_cube"
    recipe = tmp_path / "scene.yaml"
    recipe.write_text(scene)
    assert all(cli("scene", "validate", recipe)["gates"].values())
    cli("scene", "save", recipe)
    job = library / "tasks/stack_yellow_on_blue/task.yaml"
    job.parent.mkdir()
    job.write_text(task)

    output = tmp_path / "batch"
    report = cli("batch", "--task", "stack_yellow_on_blue", "--episodes", "2", "--workers", "1",
                 "--width", "160", "--height", "120", "--output", output)
    assert report == json.loads((output / "batch_report.json").read_bytes())
    assert report["requested"] == report["accepted"] == 2 and report["failed"] == 0
    assert [row["status"] for row in report["episodes"]] == ["accepted", "accepted"]
    info = reader.verify_dataset(output / "dataset")
    assert info["codebase_version"] == "v3.0" and info["total_episodes"] == 2

    # Full rendering must use the same custom library as compilation.
    run = tmp_path / "run"
    cli("run", "--task", "stack_yellow_on_blue", "--width", "160", "--height", "120", "--output", run)
    acceptance = json.loads((run / "acceptance.json").read_bytes())
    assert acceptance["accepted"] and acceptance["checks"]["goal:on:yellow_cube:blue_cube"]
    labels = json.loads((run / "render/semantics.json").read_bytes())
    yellow, = [entry for entry in labels.values() if entry["asset"] == "yellow_cube"]
    assert yellow["tags"] == list(AssetRegistry(library / "assets").get("yellow_cube").tags)
