"""Exercise the full-arm branch without redistributing the optional robot packs."""
from dataclasses import replace
from hashlib import sha256
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from nexus.assets.asset_registry import AssetRegistry, load_model_spec
from nexus.robots.g2_o6 import G2O6Adapter


def _arm_fixture():
    # Seven revolute joints per arm, with the same link and transmission names
    # as the G2 packs. Non-collinear links give the Jacobian full row rank.
    root = ET.fromstring('<mujoco><compiler angle="radian"/><worldbody><body name="base_link"/>'
                         '</worldbody><actuator/></mujoco>')
    for side, y in (("l", .4), ("r", -.4)):
        link = ET.SubElement(root.find("worldbody/body"), "body", pos=f"0 {y} .5")
        for i, axis in enumerate(["0 0 1", "0 1 0", "1 0 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1"], 1):
            link = ET.SubElement(link, "body", pos=".04 0 .1" if i % 2 else ".1 0 .01")
            joint = f"idx{20+i if side == 'l' else 60+i}_arm_{side}_joint{i}"
            ET.SubElement(link, "joint", name=joint, axis=axis, range="-2 2")
            ET.SubElement(link, "geom", size=".01")
            ET.SubElement(root.find("actuator"), "position", joint=joint, name=joint+"_target", kp="200")
        ET.SubElement(link, "body", name=f"arm_{side}_end_link")
    return ET.tostring(root)


@pytest.mark.assets("linkerhand_o6")
def test_g2_arm_ik_uses_correct_side_and_scratch_data(tmp_path, monkeypatch):
    from nexus.assets import g2
    source = tmp_path / "scene.xml"
    source.write_bytes(_arm_fixture())
    monkeypatch.setattr(g2, "G2", source)
    spec = AssetRegistry().get("g2crsb_o6_v2")
    spec = replace(spec, metadata={**spec.metadata, "sha256": sha256(source.read_bytes()).hexdigest()})
    model = load_model_spec(spec).compile()
    data = mj.MjData(model)
    robot = G2O6Adapter(model, data, lambda: None)
    for hand in ("left", "right"):
        ids = model.actuator_trnid[robot.arms[hand], 0]
        reference = mj.MjData(model)
        reference.qpos[model.jnt_qposadr[ids]] = [.03, -.05, .01, .14, .03, -.06, .02]
        mj.mj_forward(model, reference)
        target, quat = robot.palm_pose(hand, reference)
        result = robot.ik(target, quat, hand)
        assert result.shape == (7,)
        np.testing.assert_array_equal(data.qpos, model.qpos0)
        check = mj.MjData(model)
        check.qpos[model.jnt_qposadr[ids]] = result
        mj.mj_forward(model, check)
        np.testing.assert_allclose(robot.palm_pose(hand, check)[0], target, atol=1e-5)
    with pytest.raises(ValueError, match="IK"):
        robot.ik([10., 10., 10.])
