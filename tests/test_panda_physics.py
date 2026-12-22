"""Isolated physics checks independent of scene compilation and plan validation."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest


PANDA = Path(__file__).resolve().parents[1] / "library/assets/robots/franka_panda/panda.xml"


def _workcell(seed, *, container=False):
    root = ET.parse(PANDA)
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        compiler.set("meshdir", str((PANDA.parent / compiler.get("meshdir")).resolve()))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", type="box", pos=".4 0 -.025", size=".6 .5 .025")
    rng = np.random.default_rng(seed)
    x, y = rng.uniform((.38, -.17), (.54, .17))
    cube = ET.SubElement(world, "body", name="block", pos=f"{x} {y} .02")
    ET.SubElement(cube, "freejoint")
    ET.SubElement(cube, "geom", type="box", size=".02 .02 .02", mass=".045",
                  friction="1.5 .005 .0001", condim="4")
    if container:
        cup = ET.SubElement(world, "body", name="cup", pos=".44 .125 .045")
        # A 9 cm deep open box, with a 5 mm bottom and four separate walls.
        ET.SubElement(cup, "geom", type="box", pos="0 0 -.0425", size=".05 .05 .0025")
        for sign in (-1, 1):
            side = sign * .0475
            ET.SubElement(cup, "geom", type="box", pos=f"{side} 0 0", size=".0025 .05 .045")
            ET.SubElement(cup, "geom", type="box", pos=f"0 {side} 0", size=".045 .0025 .045")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root.getroot(), encoding="unicode"))
    return model, mujoco.MjData(model)


def test_panda_is_standalone_and_defaults_to_downward_tcp():
    assert PANDA.is_file()
    model = mujoco.MjModel.from_xml_path(str(PANDA))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nq == model.nu == 9
    assert model.neq == 0
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert model.opt.impratio >= 10
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
    np.testing.assert_allclose(data.site("panda_tcp").xmat.reshape(3, 3)[:, 2],
                               [0, 0, -1], atol=1e-6)
    assert model.camera("wrist").bodyid == model.body("panda_hand").id
    assert model.camera("workcell").bodyid == 0


def test_panda_rejects_unreachable_target_and_empty_grasp():
    from nexus.core.errors import PhysicalFailure
    from nexus.robots.franka_panda import FrankaPandaAdapter

    model, data = _workcell(0)
    robot = FrankaPandaAdapter(model, data, lambda: None)
    initial = data.qpos.copy()
    with pytest.raises(ValueError, match="IK"):
        robot.ik([10, 1, 0])
    np.testing.assert_array_equal(data.qpos, initial)
    with pytest.raises(PhysicalFailure, match="contact"):
        robot.close_gripper("block")


@pytest.mark.parametrize("seed", [2, 42, 101])
def test_only_actuators_are_needed_to_replay_a_sustained_pinch(seed):
    """An object teleport or hidden force would make control-only replay diverge."""
    from nexus.robots.franka_panda import FrankaPandaAdapter

    model, data = _workcell(seed)
    controls = []
    robot = FrankaPandaAdapter(model, data, lambda: controls.append(data.ctrl.copy()))
    robot.wait(.1)
    point = data.body("block").xpos.copy()
    robot.move_ee(point + [0, 0, .12])
    robot.move_ee(point)
    robot.close_gripper("block")
    robot.move_ee(point + [0, 0, .12])
    robot.wait(.35)
    assert data.body("block").xpos[2] > .13
    replay = mujoco.MjData(model)
    FrankaPandaAdapter.initialize(model, replay)
    for ctrl in controls:
        replay.ctrl[:] = ctrl
        mujoco.mj_step(model, replay)
    np.testing.assert_allclose(replay.qpos, data.qpos, atol=1e-9)
    robot.open_gripper()
    robot.wait(.35)
    assert data.body("block").xpos[2] == pytest.approx(.02, abs=.001)


def test_wrist_camera_sees_the_tabletop_work_area_at_home():
    model, data = _workcell(2)
    mujoco.mj_forward(model, data)
    camera = data.camera("wrist")
    # The cube should be in the camera's frustum before the arm begins moving.
    offset = camera.xmat.reshape(3, 3).T @ (data.body("block").xpos - camera.xpos)
    half_size = -offset[2] * np.tan(np.deg2rad(model.camera("wrist").fovy[0] / 2))
    assert abs(offset[1]) < half_size and abs(offset[0]) < 4/3 * half_size


def test_grasp_evidence_requires_both_fingers_in_one_frame():
    from nexus.skills.atomic import Grasp
    from nexus.skills.base import EpisodeEvidence

    def frame(*fingers):
        return {"finger_bodies": ("a", "b"),
                "contacts": [(finger, "block", 2.) for finger in fingers]}

    left_then_right = EpisodeEvidence([frame("a"), frame("b")], {})
    assert not Grasp().verify(left_then_right, object="block")
    assert Grasp().verify(EpisodeEvidence([frame("a", "b")], {}), object="block")


def test_place_evidence_rejects_unreleased_cube_and_side_contact():
    from nexus.skills.atomic import PlaceOn
    from nexus.skills.base import EpisodeEvidence

    sizes = {"half_size": [.02] * 3}
    frame = {"finger_bodies": ("a", "b"), "contacts": [("block", "other", .4)],
             "positions": {"block": [.4, .04, .02], "other": [.4, 0, .02]}}
    held = dict(frame, contacts=[("a", "block", 1.), ("b", "block", 1.)],
                positions={"block": [.4, .04, .14], "other": [.4, 0, .02]})
    frame["finger_opening"] = [.04, .04]
    frame["contacts"].append(("other", "table", .8))
    evidence = EpisodeEvidence([held, frame], {"support": "table", "objects": {"block": sizes, "other": sizes}})
    params = dict(object="block", target="other")
    assert not PlaceOn().verify(evidence, **params)
    frame["positions"]["block"] = [.4, 0, .06]
    assert PlaceOn().verify(evidence, **params)
    frame["contacts"].append(("a", "block", .9))
    assert not PlaceOn().verify(evidence, **params)


@pytest.mark.parametrize("lower_to_rim", [True, False])
def test_container_transfer_and_free_release(lower_to_rim):
    from nexus.robots.franka_panda import FrankaPandaAdapter
    from nexus.skills.atomic import Grasp, Lift, MoveHeld, PlaceIn, Release
    from nexus.skills.base import EpisodeEvidence, ExecutionContext

    model, data = _workcell(2, container=True)
    robot = FrankaPandaAdapter(model, data, lambda: None)
    meta = {"objects": {"cup": {"half_size": [.05, .05, .045]}, "block": {"half_size": [.02] * 3}}}
    ctx = ExecutionContext(robot, model, data, meta)

    def evidence():
        contacts = []
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            mujoco.mj_contactForce(model, data, i, wrench)
            a, b = (model.body(model.geom_bodyid[g]).name for g in contact.geom)
            contacts.append((a, b, wrench[0]))
        return EpisodeEvidence([{
            "positions": {name: data.body(name).xpos.tolist() for name in ("cup", "block")},
            "contacts": contacts, "finger_bodies": robot.finger_bodies,
        }], meta)

    Grasp().execute(ctx, object="block")
    Lift().execute(ctx, object="block", height=.15)
    params = dict(object="block", target="cup")
    if lower_to_rim:
        PlaceIn().execute(ctx, **params)
    else:
        MoveHeld().execute(ctx, **params, height=.07)
        assert MoveHeld().verify(evidence(), **params, height=.07)
        assert not Release().verify(evidence(), object="block")
        Release().execute(ctx, object="block")
    robot.wait(.35)
    np.testing.assert_allclose(data.body("block").xpos, [.44, .125, .025], atol=.002)
    assert Release().verify(evidence(), object="block")
    assert PlaceIn().verify(evidence(), **params)


def test_grasp_verifier_combines_load_across_pad_contact_points():
    from nexus.skills.atomic import Grasp
    from nexus.skills.base import EpisodeEvidence

    frame = {"finger_bodies": ("a", "b"),
             "contacts": [("a", "block", .06), ("b", "block", .11), ("block", "a", .07)]}
    assert Grasp().verify(EpisodeEvidence([frame], {}), object="block")
