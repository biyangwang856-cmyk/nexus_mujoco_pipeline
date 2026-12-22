import mujoco as mj
import numpy as np
import pytest
from nexus.assets.asset_registry import AssetRegistry, load_model_spec
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.scene_registry import SceneRegistry
from nexus.core.contracts import SkillPlan
from nexus.planning.task_plan import task_plan
from nexus.runtime.runner import EpisodeRunner
from nexus.tasks.task_registry import TaskRegistry


@pytest.mark.assets("linkerhand_o6")
def test_carrier_uses_official_meshes_and_mimic():
    model = load_model_spec(AssetRegistry().get("linkerhand_o6_arm")).compile()
    assert model.nu == 12
    assert model.nmesh == 24
    assert np.all(model.eq_type == mj.mjtEq.mjEQ_JOINT)
    np.testing.assert_allclose(model.eq_data[:, 1], [1.86, .89, .89, .89, .89])
    for finger in ("thumb", "index"):
        geom = model.geom(f"rh_{finger}_distal_col_geom")
        assert geom.type[0] == mj.mjtGeom.mjGEOM_MESH and geom.contype[0]


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
def test_wafer_has_edge_clearance_and_open_case(tmp_path):
    xml, meta = SceneCompiler().compile("o6_coin_cell_stage", tmp_path)
    model = mj.MjModel.from_xml_path(str(xml))
    assert model.body("case_shell").geomnum[0] > 2
    assert meta["objects"]["separator"]["pos"][2] > .01
    assert model.body("press").id
    assert model.body("separator").mass[0] == .000065


@pytest.mark.assets("battery-lab", "linkerhand_o6")
def test_headless_panel_uses_asset_texture(tmp_path):
    from nexus.rendering.mujoco_renderer import _RayCamera

    xml, _ = SceneCompiler().compile("o6_cleaner_stage", tmp_path)
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    rgb, _, ids = _RayCamera(model, model.camera("workcell").id, 320, 240).render(data)
    assert np.ptp(rgb[ids == model.geom("uc_art").id], axis=0).max() > 100
    assert not np.any(ids == model.geom("uc_chassis").id)


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
def test_spoked_valve_and_axial_button_use_finger_contact(tmp_path):
    for stage, target, action, joint, threshold in [
        ("o6_coin_cell_stage", "press_valve", "twist_cw", "press_valve_hinge", 1.4),
        ("o6_cleaner_stage", "uc_cap_right", "press_confirm", "uc_slide_right", .001),
    ]:
        scene = SceneRegistry().get(stage)
        call = dict(skill="o6_finger_twist_and_press", target=target, action=action, hand="right")
        plan = SkillPlan("operate", [call], "task", goal=[f"actuated:{target}:{action}:1"])
        bundle = EpisodeRunner().run(scene, plan, tmp_path / stage)
        assert bundle.acceptance.accepted
        assert max(f["joints"][joint] for f in bundle.frames) > threshold


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
def test_terminal_check_rejects_late_displacement(tmp_path):
    from nexus.runtime.acceptance import verify_episode
    import json

    task = TaskRegistry().get("o6_coin_cell_separator")
    scene = SceneRegistry().get(task.scene)
    plan = task_plan(task)
    runner = EpisodeRunner()
    episode = runner.run(scene, plan, tmp_path)
    assert episode.acceptance.accepted
    meta = json.loads((tmp_path / "scene_meta.json").read_text())
    spans = episode.acceptance.details["spans"]
    episode.frames[-1]["contacts"] = []
    report = verify_episode(None, plan, episode.frames, meta, spans, runner.skills)
    assert not report.accepted


@pytest.mark.assets("battery-lab", "linkerhand_o6")
def test_table_destination_is_clear_of_instrument(tmp_path):
    scene = SceneRegistry().get("o6_cleaner_stage")
    plan = SkillPlan("unload", [dict(skill="o6_precision_pinch_place", object="cleaning_part",
                                    target="table", hand="right")], "task", goal=["at:cleaning_part:table"])
    episode = EpisodeRunner().run(scene, plan, tmp_path)
    assert episode.acceptance.accepted
    x, y, z = episode.frames[-1]["positions"]["cleaning_part"]
    assert abs(z - .01) < .001
    assert np.linalg.norm([x-.26, y+.1]) > .05
