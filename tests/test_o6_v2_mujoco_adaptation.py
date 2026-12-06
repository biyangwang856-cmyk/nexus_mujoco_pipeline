"""Unit tests for G2_crsB_o6_v2 dexterous hand adaptation in nexus_mujoco_pipeline."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "vendor" / "platform", ROOT / "vendor" / "antigravity"):
    s = str(extra)
    if s not in sys.path:
        sys.path.insert(0, s)

import lab_acceptance
import lab_contracts
import o6_hand
import robot_adapters
import task_plan


def _synthetic_g2_90d_scene():
    return ET.fromstring(
        """
        <mujoco model="g2_90d_test">
          <compiler meshdir="meshes" angle="radian" />
          <asset />
          <worldbody>
            <body name="base_link">
              <body name="arm_l_end_link" pos="0 0.2 1.0">
                <site name="tcp_l" pos="0 0 0.15" />
                <body name="gripper_l_base_link" pos="0 0 0.01">
                  <body name="gripper_l_support_link1" pos="0 0.02 0.05">
                    <joint name="idx31_gripper_l_inner_joint1" type="hinge" axis="1 0 0" range="-0.8 0" />
                  </body>
                </body>
              </body>
              <body name="arm_r_end_link" pos="0 -0.2 1.0">
                <site name="tcp_r" pos="0 0 0.15" />
                <body name="gripper_r_base_link" pos="0 0 0.01">
                  <body name="gripper_r_support_link1" pos="0 0.02 0.05">
                    <joint name="idx71_gripper_r_inner_joint1" type="hinge" axis="1 0 0" range="-0.8 0" />
                  </body>
                </body>
              </body>
            </body>
          </worldbody>
          <actuator>
            <position name="idx21_arm_l_joint1" joint="idx21_arm_l_joint1" kp="100" />
            <position name="idx31_gripper_l_inner_joint1" joint="idx31_gripper_l_inner_joint1" kp="50" />
            <position name="idx61_arm_r_joint1" joint="idx61_arm_r_joint1" kp="100" />
            <position name="idx71_gripper_r_inner_joint1" joint="idx71_gripper_r_inner_joint1" kp="50" />
          </actuator>
          <equality>
            <joint name="legacy_90d_eq" joint1="idx31_gripper_l_inner_joint1" joint2="idx31_gripper_l_inner_joint1" />
          </equality>
          <contact>
            <exclude body1="gripper_l_base_link" body2="gripper_l_support_link1" />
          </contact>
        </mujoco>
        """
    )


def _write_synthetic_o6_assets(tmp_path: Path):
    o6_dir = tmp_path / "linkerhand_o6"
    (o6_dir / "meshes" / "visual").mkdir(parents=True)
    (o6_dir / "meshes" / "collision").mkdir(parents=True)
    for side in ("l", "r"):
        p = f"{side}h"
        xml = f"""
        <mujoco model="linkerhand_o6_{'left' if side == 'l' else 'right'}">
          <compiler meshdir="meshes" angle="radian" />
          <default>
            <default class="hand_linkerhand_o6_visual"><geom type="mesh" contype="0" conaffinity="0" group="1" /></default>
            <default class="hand_linkerhand_o6_collision"><geom type="mesh" contype="1" conaffinity="1" group="3" /></default>
            <default class="hand_linkerhand_o6_joint"><joint damping="4.0" frictionloss="0.5" /></default>
          </default>
          <asset>
            <mesh name="hand_base_vis" file="visual/{p}_hand_base_link_vis.obj" />
            <mesh name="hand_base_col" file="collision/{p}_hand_base_link_col.obj" />
            <mesh name="thumb_distal_col" file="collision/{p}_thumb_distal_col.obj" />
            <mesh name="index_distal_col" file="collision/{p}_index_distal_col.obj" />
          </asset>
          <worldbody>
            <body name="{p}_hand_base_link" pos="0 0 0">
              <geom class="hand_linkerhand_o6_visual" mesh="hand_base_vis" />
              <geom class="hand_linkerhand_o6_collision" mesh="hand_base_col" />
              <site name="wrist_mount" pos="0 0 0" />
              <body name="{p}_thumb_metacarpals" pos="0.01 0.02 0.03">
                <joint name="{p}_thumb_cmc_yaw" type="hinge" axis="0 0 1" range="0 1.36" />
                <joint name="{p}_thumb_cmc_pitch" type="hinge" axis="1 0 0" range="0 0.58" />
                <body name="{p}_thumb_distal" pos="0 0 0.045">
                  <joint name="{p}_thumb_ip" type="hinge" axis="1 0 0" range="0 1.08" />
                  <geom class="hand_linkerhand_o6_collision" mesh="thumb_distal_col" />
                </body>
              </body>
              <body name="{p}_index_distal" pos="0 0.02 0.10">
                <joint name="{p}_index_mcp_pitch" type="hinge" axis="0 1 0" range="0 1.60" />
                <joint name="{p}_index_dip" type="hinge" axis="0 1 0" range="0 1.43" />
                <geom class="hand_linkerhand_o6_collision" mesh="index_distal_col" />
              </body>
              <body name="{p}_middle_distal" pos="0 0 0.10">
                <joint name="{p}_middle_mcp_pitch" type="hinge" axis="0 1 0" range="0 1.60" />
                <joint name="{p}_middle_dip" type="hinge" axis="0 1 0" range="0 1.43" />
              </body>
              <body name="{p}_ring_distal" pos="0 -0.01 0.10">
                <joint name="{p}_ring_mcp_pitch" type="hinge" axis="0 1 0" range="0 1.60" />
                <joint name="{p}_ring_dip" type="hinge" axis="0 1 0" range="0 1.43" />
              </body>
              <body name="{p}_pinky_distal" pos="0 -0.02 0.09">
                <joint name="{p}_pinky_mcp_pitch" type="hinge" axis="0 1 0" range="0 1.60" />
                <joint name="{p}_pinky_dip" type="hinge" axis="0 1 0" range="0 1.43" />
              </body>
            </body>
          </worldbody>
          <actuator>
            <position name="{p}_thumb_cmc_yaw_act" joint="{p}_thumb_cmc_yaw" kp="600" kv="4.5" ctrlrange="0 1.36" forcelimited="true" forcerange="-1 1" />
            <position name="{p}_thumb_cmc_pitch_act" joint="{p}_thumb_cmc_pitch" kp="600" kv="4.5" ctrlrange="0 0.58" forcelimited="true" forcerange="-3.8148 3.8148" />
            <position name="{p}_index_mcp_pitch_act" joint="{p}_index_mcp_pitch" kp="600" kv="4.5" ctrlrange="0 1.60" forcelimited="true" forcerange="-2.55 2.55" />
            <position name="{p}_middle_mcp_pitch_act" joint="{p}_middle_mcp_pitch" kp="600" kv="4.5" ctrlrange="0 1.60" forcelimited="true" forcerange="-2.55 2.55" />
            <position name="{p}_ring_mcp_pitch_act" joint="{p}_ring_mcp_pitch" kp="600" kv="4.5" ctrlrange="0 1.60" forcelimited="true" forcerange="-2.55 2.55" />
            <position name="{p}_pinky_mcp_pitch_act" joint="{p}_pinky_mcp_pitch" kp="600" kv="4.5" ctrlrange="0 1.60" forcelimited="true" forcerange="-2.55 2.55" />
          </actuator>
          <equality>
            <joint name="{p}_couple_thumb" joint1="{p}_thumb_ip" joint2="{p}_thumb_cmc_pitch" polycoef="0 1.86 0 0 0" />
            <joint name="{p}_couple_index" joint1="{p}_index_dip" joint2="{p}_index_mcp_pitch" polycoef="0 0.89 0 0 0" />
          </equality>
          <contact>
            <exclude body1="{p}_hand_base_link" body2="{p}_thumb_metacarpals" />
          </contact>
        </mujoco>
        """
        fname = "linkerhand_o6_left.xml" if side == "l" else "linkerhand_o6_right.xml"
        (o6_dir / fname).write_text(xml, encoding="utf-8")
    return o6_dir


def test_g2_o6_v2_adapter_loads():
    adapter = robot_adapters.load_robot("g2crsb_o6_v2", root=ROOT)
    assert isinstance(adapter, robot_adapters.G2O6Adapter)
    assert adapter.robot_id == "g2crsb_o6_v2"
    assert set(adapter.arms) == {"left", "right"}
    assert "dexterous_hand_o6" in adapter.capabilities
    assert "dorsal_wrist_camera_12deg" in adapter.capabilities


def test_o6_primitives_respect_mjcf_limits():
    for profile in ("open", "pinch_3finger", "poke_index", "hook_edge", "palm_press", "fist"):
        for side in ("l", "r"):
            targets = o6_hand.o6_grip_targets(0.8, side=side, profile=profile)
            assert len(targets) == 6
            for suffix, (lo, hi) in o6_hand.O6_JOINT_LIMITS.items():
                val = targets[f"{side}h_{suffix}"]
                assert lo <= val <= hi
    pinch = o6_hand.o6_grip_targets(1.0, side="r", profile="pinch_3finger")
    assert pinch["rh_ring_mcp_pitch"] == 0.0
    assert pinch["rh_pinky_mcp_pitch"] == 0.0
    palm = o6_hand.o6_grip_targets(0.0, side="l", profile="palm_press")
    assert palm["lh_thumb_cmc_yaw"] == 0.0
    assert palm["lh_thumb_cmc_pitch"] == pytest.approx(0.58)
    assert palm["lh_index_mcp_pitch"] == pytest.approx(0.22)


def test_swap_g2_to_o6_v2_xml_structure(tmp_path):
    o6_dir = _write_synthetic_o6_assets(tmp_path)
    root = _synthetic_g2_90d_scene()
    o6_hand.swap_g2_to_o6_v2(root, o6_dir)

    body_names = {b.get("name") for b in root.findall(".//body")}
    assert "gripper_l_base_link" not in body_names
    assert "gripper_r_base_link" not in body_names
    assert {"lh_hand_base_link", "rh_hand_base_link", "lh_thumb_distal", "rh_thumb_distal"} <= body_names

    act_names = [a.get("name") for a in root.findall("./actuator/*")]
    assert "idx31_gripper_l_inner_joint1" not in act_names
    assert "idx71_gripper_r_inner_joint1" not in act_names
    assert "idx21_arm_l_joint1" in act_names
    assert "idx61_arm_r_joint1" in act_names
    assert o6_hand.is_o6_model(act_names)
    for side in ("l", "r"):
        for name in o6_hand.o6_actuator_names(side):
            assert name in act_names

    # Verify exact flange/TCP geometry and dorsal -X wrist cameras.
    for side, cam_name in (("l", "left_wrist"), ("r", "right_wrist")):
        end_link = root.find(f".//body[@name='arm_{side}_end_link']")
        hand_base = end_link.find(f"body[@name='{side}h_hand_base_link']")
        assert np.allclose(np.fromstring(hand_base.attrib["pos"], sep=" "), [0.0, 0.0, 0.007])
        tcp = hand_base.find(f"site[@name='tcp_{side}']")
        assert np.allclose(np.fromstring(tcp.attrib["pos"], sep=" "), [0.0, 0.0, 0.145])
        cam = end_link.find(f"camera[@name='{cam_name}']")
        assert cam is not None
        cam_pos = np.fromstring(cam.attrib["pos"], sep=" ")
        assert cam_pos[0] < 0.0  # dorsal -X side, zero palm protrusion

    # Verify underactuated couplings imported and legacy 90D equality removed.
    eq_names = {e.get("name") for e in root.findall("./equality/*")}
    assert "legacy_90d_eq" not in eq_names
    assert {"lh_couple_thumb", "rh_couple_thumb", "lh_couple_index", "rh_couple_index"} <= eq_names


def _base_centrifuge_steps(lid_arm="right", close_at_end=False):
    steps = [
        {"skill": "open_lid", "arm": lid_arm},
        {"skill": "grasp", "object": "sample_tube", "arm": "right"},
        {"skill": "lift", "object": "sample_tube", "arm": "right"},
        {"skill": "place_held", "object": "sample_tube", "arm": "right", "target": "rotor_well"},
        {"skill": "retreat", "arm": "right"},
        {"skill": "close_lid", "arm": lid_arm},
        {"skill": "start_centrifuge", "arm": lid_arm},
        {"skill": "wait_centrifuge"},
        {"skill": "open_lid", "arm": lid_arm},
        {"skill": "grasp", "object": "sample_tube", "arm": "right"},
        {"skill": "lift", "object": "sample_tube", "arm": "right"},
        {"skill": "place_held", "object": "sample_tube", "arm": "right", "target": "tube_rack"},
        {"skill": "retreat", "arm": "right"},
    ]
    if close_at_end:
        steps.extend([
            {"skill": "close_lid", "arm": lid_arm},
            {"skill": "retreat", "arm": lid_arm},
        ])
    return steps


def test_centrifuge_plan_validation_dual_mode():
    # 1. Existing 90D 13-step plan stays 100% compatible.
    plan_90d = {
        "supported": True,
        "robot_id": "g2crsb90d",
        "goal": "centrifuge_tube",
        "count": 1,
        "distinct_scenes": False,
        "repeat": False,
        "tube_slot": 1,
        "cycle_program": "DEMO-01",
        "steps": _base_centrifuge_steps(lid_arm="right", close_at_end=False),
    }
    validated_90d = task_plan.validate(plan_90d, ["centrifuge_tube"])
    assert validated_90d["robot_id"] == "g2crsb90d"
    assert not validated_90d.get("close_lid_at_end")

    # 2. O6_v2 bimanual 15-step end-closed plan validates cleanly.
    plan_o6 = {
        "supported": True,
        "robot_id": "g2crsb_o6_v2",
        "goal": "centrifuge_tube",
        "count": 1,
        "distinct_scenes": False,
        "repeat": False,
        "tube_slot": 1,
        "cycle_program": "DEMO-01",
        "steps": _base_centrifuge_steps(lid_arm="left", close_at_end=True),
    }
    validated_o6 = task_plan.validate(plan_o6, ["centrifuge_tube"])
    assert validated_o6["robot_id"] == "g2crsb_o6_v2"
    assert validated_o6["close_lid_at_end"] is True
    assert len(validated_o6["steps"]) == 15


def test_centrifuge_acceptance_verifies_final_close_lid():
    steps = _base_centrifuge_steps(lid_arm="left", close_at_end=True)
    plan = {"goal": "centrifuge_tube", "tube_slot": 1, "cycle_program": "DEMO-01", "close_lid_at_end": True, "steps": steps}

    def make_row(phase, **kw):
        base = {
            "phase": phase,
            "lid_key_n": 0.0,
            "start_key_n": 0.0,
            "tube_slot": 1,
            "tube_seated": False,
            "tube_in_rack": False,
            "lid_rad": 0.0,
            "rotor_rad": 0.0,
            "rotor_speed_rad_s": 0.0,
            "rotor_running": False,
            "rotor_finished": False,
            "device_events": [],
            "grips": {"sample_tube": {"l": False, "r": False}},
            "well_radial_m": 0.001,
            "well_seat_load_n": 0.5,
        }
        base.update(kw)
        return base

    rows = [make_row("settle")]
    trace = []
    for idx, step in enumerate(steps):
        start = len(rows)
        phase = f"{idx:02d}_{step['skill']}"
        sk = step["skill"]
        if sk == "open_lid":
            finished = idx > 5
            rows.extend([make_row(phase, lid_key_n=0.5, lid_rad=1.35, rotor_finished=finished, rotor_rad=13.0 if finished else 0.0) for _ in range(5)])
        elif sk == "close_lid":
            rows.extend([make_row(phase, lid_key_n=0.5, lid_rad=0.01, tube_in_rack=(idx > 10), rotor_rad=13.0 if idx > 10 else 0.0) for _ in range(5)])
        elif sk == "start_centrifuge":
            rows.extend([make_row(phase, start_key_n=0.5, lid_rad=0.01, tube_seated=True) for _ in range(5)])
        elif sk == "wait_centrifuge":
            rows.extend([make_row(phase, lid_rad=0.01, tube_seated=True, rotor_running=True, rotor_rad=13.0, rotor_speed_rad_s=2.0) for _ in range(5)])
        elif sk == "place_held" and step["target"] == "rotor_well":
            rows.extend([make_row(phase, tube_seated=True, lid_rad=1.35) for _ in range(16)])
        elif sk == "place_held" and step["target"] == "tube_rack":
            rows.extend([make_row(phase, tube_in_rack=True, lid_rad=1.35, rotor_rad=13.0, device_events=["rotor_stopped"]) for _ in range(12)])
        else:
            rows.extend([make_row(phase, tube_in_rack=(idx > 10), lid_rad=0.01 if idx > 12 else 1.35, rotor_rad=13.0 if idx > 7 else 0.0, device_events=["rotor_stopped"] if idx > 7 else []) for _ in range(5)])
        trace.append({"step": step, "phase": phase, "start_tick": start, "end_tick": len(rows)})
    rows.extend([make_row("settled", tube_in_rack=True, lid_rad=0.01, rotor_rad=13.0, device_events=["rotor_stopped"]) for _ in range(25)])

    checks, _metrics = lab_acceptance.verify_lab(rows, plan, trace)
    assert all(checks.values()), checks
    assert checks["lid_closed_at_verdict"] is True


def test_dataset_resolves_actuator_trnid_without_index_drift():
    import types

    # Simulate an O6 model where actuator_trnid maps columns directly to joint qpos addresses.
    class FakeModel:
        actuator_trnid = np.array([[0, -1], [1, -1], [5, -1], [8, -1]], dtype=np.int32)
        jnt_qposadr = np.array([0, 1, 2, 3, 4, 12, 13, 14, 19], dtype=np.int32)

    fake_plant = types.SimpleNamespace(model=FakeModel())
    # Import helper lazily without requiring mujoco runtime.
    import importlib.util

    spec = importlib.util.spec_from_file_location("dataset_mod", ROOT / "dataset.py")
    # Verify resolve_actuator_qpos_addresses logic directly via AST/exec fallback if mujoco is absent.
    source = (ROOT / "dataset.py").read_text(encoding="utf-8")
    ns = {}
    start = source.index("def resolve_actuator_qpos_addresses")
    end = source.index("\n\ndef export_episode")
    exec(source[start:end], ns)
    addrs = ns["resolve_actuator_qpos_addresses"](
        fake_plant, [0, 2, 3], ["idx21_arm_l_joint1", "lh_thumb_cmc_yaw", "rh_thumb_cmc_yaw"]
    )
    assert addrs == [0, 12, 19]
