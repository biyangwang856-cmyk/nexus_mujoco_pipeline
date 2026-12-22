"""A stable placement can still be outside the arm's kinematic reach."""
from dataclasses import replace
import xml.etree.ElementTree as ET

import mujoco as mj
import pytest

from nexus.core.errors import SceneGateError
from nexus.core.registry import ROBOTS
from nexus.scenes.scene_registry import SceneRegistry
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.gates import SceneGates


def test_unreachable_grasp_rejected_even_when_object_settles(tmp_path):
    scene = SceneRegistry().get("franka_tabletop_cubes")
    positions = {"red_cube": [.87, .0], "blue_cube": [.45, -.1]}
    with pytest.raises(SceneGateError, match="red_cube.*IK"):
        SceneCompiler().compile(replace(scene, layout={"positions": positions}), tmp_path)


@pytest.mark.assets("battery-lab")
@pytest.mark.parametrize("site", ["uc_basket_zone", "uc_contact_right"])
def test_unreachable_site_or_control_rejected_from_actual_xml(tmp_path, site):
    xml, meta = SceneCompiler().compile("franka_cleaner_stage", tmp_path)
    tree = ET.parse(xml)
    tree.find(f".//site[@name='{site}']").set("pos", "1 0 .2")
    tree.write(xml)
    with pytest.raises(SceneGateError, match=f"{site}.*IK"):
        SceneGates.verify(xml, meta)


def test_random_region_resamples_after_ik_failure(tmp_path):
    scene = SceneRegistry().get("franka_tabletop_cubes")
    layout = {"mode": "random_region", "region_xy": [[.45, .95], [-.01, .01]]}
    # Seed 4 samples x=.922 first, then .938, then .754, all on the table.
    scene = replace(scene, objects=["blue_cube"], layout=layout)
    _, meta = SceneCompiler().compile(scene, tmp_path, seed=4)
    assert meta["placement_attempts"] > 1
    assert meta["objects"]["blue_cube"]["pos"][0] < .8
    assert meta["gates"]["reachable"]


def test_random_region_limits_unsatisfiable_clearance_to_fifty_attempts(tmp_path):
    scene = SceneRegistry().get("franka_tabletop_cubes")
    layout = {"mode": "random_region", "region_xy": [[.4, .401], [0, .001]]}
    with pytest.raises(SceneGateError, match="50 attempts.*placement"):
        SceneCompiler().compile(replace(scene, layout=layout), tmp_path)


@pytest.mark.assets("battery-lab", "linkerhand_o6")
def test_two_instrument_instances_have_distinct_physical_addresses(tmp_path):
    scene = SceneRegistry().get("o6_cleaner_stage")
    baths = [{"asset": "scientz_cleaner", "name": name} for name in ("first", "second")]
    layout = {"positions": {"first": [.25, .15], "second": [.69, .15]}}
    xml, meta = SceneCompiler().compile(replace(scene, objects=[], instruments=baths, layout=layout), tmp_path)
    model = mj.MjModel.from_xml_path(str(xml))
    for name in ("first", "second"):
        info = meta["instruments"][name]
        zone = info["sites"]["uc_basket"]
        assert model.geom(zone["rim_geom"]).bodyid == model.body(zone["body"]).id
        assert model.site(zone["site"]).bodyid == model.body(zone["body"]).id
        assert info["controls"]["uc_cap_right"]["joints"][0] == info["prefix"] + "uc_turn_right"
    assert meta["instruments"]["first"]["prefix"] != meta["instruments"]["second"]["prefix"]


def test_initializing_arm_for_admission_does_not_command_other_actuators():
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body>
          <joint name="idx61_arm_r_joint1" ref="20"/>
          <geom size=".05"/>
          <body>
            <joint name="fixture" ref="30"/>
            <geom size=".02"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position joint="idx61_arm_r_joint1"/>
        <position joint="fixture"/>
      </actuator>
    </mujoco>""")
    data = mj.MjData(model)
    ROBOTS.get("g2_o6").initialize(model, data)
    assert data.ctrl[0] == pytest.approx(data.qpos[0])
    assert data.ctrl[1] == 0
