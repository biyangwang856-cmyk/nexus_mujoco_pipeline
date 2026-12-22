"""Unit tests for G2_crsB_o6_v2 dexterous hand adaptation in nexus_mujoco_pipeline."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "vendor" / "platform", ROOT / "vendor" / "antigravity", ROOT / "vendor" / "deepmind"):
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
              <body name="head_link3" pos="0 0 1.5" />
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
    for profile in (
        "open", "pinch_3finger", "tube_wrap", "well_pinch", "well_pinch_tucked",
        "poke_index", "hook_edge", "palm_press", "fist",
    ):
        for side in ("l", "r"):
            targets = o6_hand.o6_grip_targets(0.8, side=side, profile=profile)
            assert len(targets) == 6
            for suffix, (lo, hi) in o6_hand.O6_JOINT_LIMITS.items():
                val = targets[f"{side}h_{suffix}"]
                assert lo <= val <= hi
    pinch = o6_hand.o6_grip_targets(1.0, side="r", profile="pinch_3finger")
    assert pinch["rh_ring_mcp_pitch"] == 0.0
    assert pinch["rh_pinky_mcp_pitch"] == 0.0
    wrap = o6_hand.o6_grip_targets(1.0, side="r", profile="tube_wrap")
    assert wrap["rh_ring_mcp_pitch"] > 1.0
    assert wrap["rh_pinky_mcp_pitch"] > 1.0
    tucked = o6_hand.o6_grip_targets(0.05, side="r", profile="well_pinch_tucked")
    assert tucked["rh_ring_mcp_pitch"] == pytest.approx(1.45)
    assert tucked["rh_pinky_mcp_pitch"] == pytest.approx(1.45)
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

    # Verify egocentric head camera mounted cleanly on head_link3 (matching real G2 / Isaac Sim 3-camera layout).
    head_link3 = root.find(".//body[@name='head_link3']")
    head_cam = head_link3.find("camera[@name='head']")
    assert head_cam is not None
    head_pos = np.fromstring(head_cam.attrib["pos"], sep=" ")
    assert head_pos[0] > 0.10  # cleanly in front of G2 head visor (zero clipping)
    assert head_cam.attrib["fovy"] == "65"
    mujoco_runner = _import_with_mujoco_stub("mujoco_runner")
    assert mujoco_runner.cameras_for("g2crsb_o6_v2") == ("head", "left_wrist", "right_wrist")
    assert mujoco_runner.cameras_for("g2crsb90d") == ("workcell", "left_wrist", "right_wrist")

    # Verify underactuated couplings imported with stable solref and legacy 90D equality removed.
    eq_elems = root.findall("./equality/*")
    eq_names = {e.get("name") for e in eq_elems}
    assert "legacy_90d_eq" not in eq_names
    assert {"lh_couple_thumb", "rh_couple_thumb", "lh_couple_index", "rh_couple_index"} <= eq_names
    for eq in eq_elems:
        if eq.get("name", "").startswith(("lh_", "rh_")):
            assert eq.get("solref") == "0.008 1"
    # Verify compliant actuator gains and high-friction silicone fingertip contact properties.
    for act in root.findall("./actuator/*"):
        if act.get("name", "").startswith(("lh_", "rh_")):
            assert act.get("kp") == "60"
            assert act.get("kv") == "2.5"
    thumb_col = root.find(".//geom[@name='rh_thumb_distal_col_geom']")
    assert thumb_col is not None
    assert thumb_col.get("condim") == "6"
    assert thumb_col.get("friction") == "1.6 0.02 0.001"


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


def test_o6_coupled_qpos_and_poke_geom():
    poke = o6_hand.o6_grip_targets(0.0, side="l", profile="poke_index")
    full = o6_hand.o6_coupled_qpos(poke, side="l")
    assert o6_hand.o6_poke_geom_name("l") == "lh_index_distal_col_geom"
    assert o6_hand.o6_poke_geom_name("r") == "rh_index_distal_col_geom"
    assert full["lh_index_mcp_pitch"] == pytest.approx(0.0)
    assert full["lh_index_dip"] == pytest.approx(0.0)
    assert full["lh_thumb_ip"] == pytest.approx(min(1.08, 1.86 * poke["lh_thumb_cmc_pitch"]))
    assert full["lh_middle_dip"] == pytest.approx(min(1.43, 0.89 * poke["lh_middle_mcp_pitch"]))


def _import_with_mujoco_stub(module_name):
    import importlib
    import types
    from unittest import mock

    stub = types.ModuleType("mujoco")
    stub.mjtGeom = types.SimpleNamespace(mjGEOM_CAPSULE=3, mjGEOM_CYLINDER=5, mjGEOM_BOX=6, mjGEOM_MESH=7)
    stub.mj_forward = lambda _m, _d: None
    stub.mj_geomDistance = lambda *_a, **_k: 0.0
    stub.mj_contactForce = lambda *_a, **_k: None
    stub.mj_step = lambda *_a, **_k: None
    stub.mj_resetData = lambda *_a, **_k: None
    patches = {"mujoco": stub} if "mujoco" not in sys.modules else {}
    with mock.patch.dict(sys.modules, patches):
        if module_name in sys.modules:
            return importlib.reload(sys.modules[module_name])
        return importlib.import_module(module_name)


def test_lab_runner_pad_clouds_uses_o6_mesh_and_coupled_qpos():
    import types

    lab_runner = _import_with_mujoco_stub("lab_runner")
    lab_runner.finger_vertices = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("90D finger_vertices must not run on O6"))

    joint_names = list(o6_hand.o6_actuator_names("r")) + [f"rh_{s}" for s in o6_hand.O6_PASSIVE_SUFFIXES]
    qpos_map = {name: np.zeros(1) for name in joint_names}
    mesh_verts = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.02], [0.0, 0.01, 0.03]], dtype=float)

    class FakeModel:
        mesh_vert = mesh_verts

        def geom(self, name):
            assert name == "rh_index_distal_col_geom"
            return types.SimpleNamespace(id=0, type=[7], dataid=[0])

        def mesh(self, idx):
            assert idx == 0
            return types.SimpleNamespace(vertadr=[0], vertnum=[3])

    class FakeScratch:
        qpos = np.zeros(11)

        def joint(self, key):
            return types.SimpleNamespace(qpos=qpos_map[key])

        def site(self, name):
            assert name == "tcp_r"
            return types.SimpleNamespace(xpos=np.array([0.0, 0.0, 0.15]), xmat=np.eye(3).reshape(-1))

        def geom(self, gid):
            assert gid == 0
            return types.SimpleNamespace(xpos=np.array([0.01, 0.02, 0.16]), xmat=np.eye(3).reshape(-1))

    skills = object.__new__(lab_runner.LabSkills)
    skills.side = "r"
    skills.model = FakeModel()
    skills.data = types.SimpleNamespace(qpos=np.zeros(11))
    skills.plant = types.SimpleNamespace(
        goal="centrifuge_tube",
        actuator_names=list(o6_hand.o6_actuator_names("r")),
        joint_names=joint_names,
        scratch=FakeScratch(),
        grip=lambda c, side, profile="pinch_3finger": o6_hand.o6_grip_targets(c, side=side, profile=profile),
    )

    clouds = skills.pad_clouds(0.86, pad_names=(o6_hand.o6_poke_geom_name("r"),), profile="poke_index")
    assert len(clouds) == 1
    assert clouds[0].shape == (3, 3)
    np.testing.assert_allclose(clouds[0], mesh_verts + np.array([0.01, 0.02, 0.01]), atol=1e-9)
    # Active AND coupled passive joints must be populated for mj_forward.
    assert qpos_map["rh_index_mcp_pitch"][0] == pytest.approx(0.0)
    assert qpos_map["rh_middle_dip"][0] == pytest.approx(0.89 * o6_hand.O6_PRIMITIVES["poke_index"][3])


def test_advanced_lab_runner_press_key_uses_o6_poke_and_execute_plan_switches_arms():
    import types

    advanced = _import_with_mujoco_stub("advanced_lab_runner")

    # 1. press_key passes poke_index + index fingertip geom when model is O6.
    recorded = {}
    skills = object.__new__(advanced.AdvancedLabSkills)
    skills.side = "l"
    skills.plant = types.SimpleNamespace(
        actuator_names=list(o6_hand.o6_actuator_names("l")) + list(o6_hand.o6_actuator_names("r")),
        site=lambda _n: types.SimpleNamespace(xpos=np.array([0.5, 0.0, 0.9])),
        events=[],
    )
    skills.model = types.SimpleNamespace(joint=lambda _n: types.SimpleNamespace(id=0))
    skills.data = types.SimpleNamespace(xaxis=[np.array([0.898, 0.0, -0.439])])

    def fake_engage(geom_name, sites, push, fronts, **kw):
        recorded.update(geom_name=geom_name, fronts=fronts, kw=kw)
        return np.array([0.5, 0.0, 0.91]), np.eye(3), "key_lid", np.array([0.898, 0.0, -0.439])

    skills.engage = fake_engage
    skills.along = lambda *_a, **_k: skills.plant.events.append("lid_open_requested")
    skills.tick = lambda *_a, **_k: None
    skills.tcp = lambda: (np.array([0.5, 0.0, 0.91]), np.eye(3))
    skills.home_ctrl = None
    skills.press_key("lid")
    assert recorded["geom_name"] == "z32_lid_paddle"
    assert recorded["kw"]["profile"] == "poke_index"
    assert recorded["kw"]["pad_names"] == ("lh_index_distal_col_geom",)
    assert "rolls" in recorded["kw"]
    assert all(r < 0.0 for r in recorded["kw"]["rolls"])
    assert pytest.approx(np.pi / 2) not in recorded["kw"]["rolls"]
    # O6 press_key must never include overhead -UP reverse-wrist pokes in fronts.
    assert all(float(f[0]) > 0.5 for f in recorded["fronts"])

    # 1b. Without 90D paddle extensions (O6 native Z32HK panel mode), press_key targets native key_lid_cap directly.
    recorded.clear()
    skills.plant = types.SimpleNamespace(
        actuator_names=list(o6_hand.o6_actuator_names("l")) + list(o6_hand.o6_actuator_names("r")),
        site=lambda n: (_ for _ in ()).throw(KeyError(n)) if "paddle" in n else types.SimpleNamespace(xpos=np.array([0.44, 0.08, 0.87])),
        events=[],
    )
    skills.press_key("lid")
    assert recorded["geom_name"] == "key_lid_cap"
    assert recorded["kw"]["profile"] == "poke_index"
    assert recorded["kw"]["pad_names"] == ("lh_index_distal_col_geom",)
    assert all(r < 0.0 for r in recorded["kw"]["rolls"])
    assert recorded["kw"]["approach_distance"] == pytest.approx(0.026)
    assert all(float(f[0]) > 0.5 for f in recorded["fronts"])

    # 2. execute_plan switches between left and right arms per step["arm"].
    selected_arms = []
    runner = object.__new__(advanced.AdvancedLabSkills)
    runner.rows = []
    runner.stage = "init"
    runner.plant = types.SimpleNamespace(actuator_names=[], q=lambda _n: 0.0)
    runner.tick = lambda *_a, **_k: None
    runner.mark = lambda name: setattr(runner, "stage", name)
    runner.select = lambda side: selected_arms.append(side)
    runner.toggle_lid = lambda _open: None
    runner.grasp = lambda _obj: None
    runner.lift = lambda _obj: None
    runner.place_lab = lambda _obj, _tgt: None
    runner.retract_lab = lambda: None
    runner.press_key = lambda _key: None
    runner.wait_rotor = lambda: None

    plan = {"steps": _base_centrifuge_steps(lid_arm="left", close_at_end=True)}
    trace = []
    runner.execute_plan(plan, trace)
    assert len(trace) == 15
    assert selected_arms == ["l", "r", "r", "r", "r", "l", "l", "r", "l", "r", "r", "r", "r", "l", "l"]


def test_o6_tube_grasp_options_uses_pronated_forehand_and_filters_wrapped_ik():
    import types

    advanced = _import_with_mujoco_stub("advanced_lab_runner")
    skills = object.__new__(advanced.AdvancedLabSkills)
    skills.side = "r"
    skills.stage = "01_grasp"
    skills.events = []
    skills.nodes = {f"j{i}": i for i in range(7)}
    skills.low = np.full(7, -3.07)
    skills.high = np.full(7, 3.07)
    skills.parked = {"r": np.array([0.2, -0.5, 0.2, 1.3, 0.0, 0.2, 0.0])}
    skills.model = object()
    skills.data = types.SimpleNamespace(
        qpos=np.zeros(7),
        geom=lambda n: types.SimpleNamespace(xpos=np.array([0.50, -0.27, 1.00])),
    )
    skills.plant = types.SimpleNamespace(
        actuator_names=list(o6_hand.o6_actuator_names("r")),
        scratch=types.SimpleNamespace(qpos=np.zeros(7)),
    )
    skills._o6_grasp_profile = lambda _name: "well_pinch_tucked"
    skills._set_scratch_grip = lambda *_a, **_k: None
    skills.forbidden = lambda *_a, **_k: None
    skills.finger_distances = lambda *_a, **_k: (0.001, 0.001)

    q_wrapped = np.array([-3.06, -0.5, 0.2, 1.3, 0.0, 0.2, 0.0])  # wrapped shoulder near hard stop
    q_far = np.array([1.2, -1.2, 0.8, 1.8, 0.5, 0.5, 0.4])
    q_near = np.array([0.3, -0.45, 0.25, 1.25, 0.05, 0.15, 0.05])
    skills.ik = lambda *_a, **_k: [(q_wrapped, 0.0), (q_far, 0.0), (q_near, 0.0)]

    options = list(skills.o6_tube_grasp_options("sample_tube"))
    assert len(options) > 0
    _point, rot, closure, _gaps = options[0]
    assert closure == pytest.approx(0.72)
    # Palm normal (+X local) points downward (-Z world) -> dorsal wrist camera (-X local) faces upward (+Z world).
    assert rot[2, 0] < -0.5
    # Best-ranked IK must pick the elbow-down comfortable branch and reject the wrapped q[0] = -3.06 branch.
    np.testing.assert_allclose(skills._o6_grasp_seed, q_near)


def test_centrifuge_fixture_o6_removes_paddles_and_exposes_tube_geoms(tmp_path, monkeypatch):
    import advanced_lab_scene

    monkeypatch.setattr(
        advanced_lab_scene,
        "cut_closed_panels",
        lambda src, dst: (dst.parent.mkdir(parents=True, exist_ok=True), dst.write_bytes(b"ok")),
    )

    def make_root():
        return ET.fromstring(
            """
            <mujoco model="centrifuge_fixture_test">
              <asset>
                <mesh name="housing" file="housing.msh" />
              </asset>
              <worldbody>
                <geom name="tabletop" type="box" pos="0.5 0 0.72" size="0.3 0.5 0.02" />
                <body name="z32hk" pos="0 0 0">
                  <geom name="cabinet_contact" type="box" size="0.1 0.1 0.1" />
                  <geom name="cover_contact" type="box" size="0.1 0.1 0.1" />
                  <geom name="cover_gasket" type="box" size="0.1 0.1 0.1" />
                  <body name="closed_cover" pos="0 0 0">
                    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1" />
                    <geom name="cover_vis" type="box" size="0.1 0.1 0.01" />
                  </body>
                  <frame>
                    <body name="key_lid" pos="0 0 0">
                      <joint name="key_lid_slide" type="slide" axis="0 0 1" range="0 0.002" />
                      <geom name="key_lid_cap" type="box" size="0.01 0.01 0.005" contype="2" conaffinity="1" />
                    </body>
                    <body name="key_start" pos="0 0 0">
                      <joint name="key_start_slide" type="slide" axis="0 0 1" range="0 0.002" />
                      <geom name="key_start_cap" type="box" size="0.01 0.01 0.005" contype="2" conaffinity="1" />
                    </body>
                  </frame>
                </body>
                <body name="ot_50ml_tube" pos="0 0 0">
                  <freejoint />
                  <geom name="ot_tube_body_visual" type="cylinder" size="0.014 0.05" group="5" />
                  <geom name="ot_cap_collision" type="cylinder" size="0.016 0.01" group="5" />
                </body>
                <body name="ot_50ml_rack" pos="0 0 0" />
                <body name="ot_50ml_top_plate" pos="0 0 0" />
              </worldbody>
            </mujoco>
            """
        )

    # 1. O6 mode: no fake blue/green 90D paddle sticks; native buttons keep conaffinity="1"; tube geoms moved from group 5 -> 2.
    root_o6 = make_root()
    advanced_lab_scene.centrifuge_fixture(root_o6, tmp_path / "o6", 1, use_o6=True)
    geom_names_o6 = {g.get("name") for g in root_o6.findall(".//geom")}
    assert "z32_lid_paddle" not in geom_names_o6
    assert "z32_start_paddle" not in geom_names_o6
    assert "z32_lid_extension" not in geom_names_o6
    assert "z32_start_extension" not in geom_names_o6
    for key in ("lid", "start"):
        cap = root_o6.find(f".//geom[@name='key_{key}_cap']")
        assert cap is not None
        assert cap.get("contype") == "2"
        assert cap.get("conaffinity") == "1"
        assert cap.get("friction") == "1.1 .006 .001"
    tube = root_o6.find(".//body[@name='sample_tube']")
    assert tube is not None
    assert all(g.get("group") == "2" for g in tube.findall("geom"))

    # 2. 90D legacy mode: keeps paddle extensions untouched.
    root_90d = make_root()
    advanced_lab_scene.centrifuge_fixture(root_90d, tmp_path / "90d", 1, use_o6=False)
    geom_names_90d = {g.get("name") for g in root_90d.findall(".//geom")}
    assert {"z32_lid_paddle", "z32_start_paddle", "z32_lid_extension", "z32_start_extension"} <= geom_names_90d


def test_crimper_fixture_o6_mounts_passive_tweezers_and_preserves_90d(tmp_path, monkeypatch):
    import advanced_lab_scene

    suction_calls = []
    monkeypatch.setattr(advanced_lab_scene, "suction_tool", lambda root, _base: suction_calls.append(root))

    tw_dir = tmp_path / "advanced" / "instruments"
    tw_dir.mkdir(parents=True)
    (tw_dir / "tweezers.xml").write_text(
        """
        <mujoco model="tweezers">
          <default><default class="tw_geom"><geom contype="8" conaffinity="1" friction="0.6" /></default></default>
          <worldbody>
            <body name="tweezers" pos="0 0 0" childclass="tw_geom">
              <freejoint />
              <site name="tw_tip_a" pos="0.09 0 0" />
              <body name="tw_arm_b" pos="0 0 0">
                <joint name="tw_close" type="hinge" axis="0 0 1" range="-0.04 0" />
                <site name="tw_tip_b" pos="0.09 0 0" />
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
        encoding="utf-8",
    )

    def make_crimp_root():
        parts_xml = "\n".join(
            f'<body name="{p}" pos="0 0 0"><freejoint />'
            f'<geom name="{p}_col" type="cylinder" size="{r} {h}" mass="0.001" /></body>'
            for p, (r, h) in advanced_lab_scene.PART_DIMENSIONS.items()
        )
        return ET.fromstring(
            f"""
            <mujoco model="crimp_fixture_test">
              <option timestep="0.002" />
              <asset />
              <worldbody>
                <geom name="tabletop" type="box" pos="0.5 0 0.87" size="0.3 0.5 0.02" />
                <body name="press" pos="0 0 0">
                  <body name="press_ram" pos="0 0 0.2">
                    <joint name="press_ram_slide" type="slide" axis="0 0 -1" range="0 0.05" />
                    <geom name="press_lower_face" type="cylinder" size="0.015 0.005" />
                    <site name="press_tool_contact" pos="0 0 -0.005" />
                  </body>
                  <body name="press_handle" pos="0 0 0.15">
                    <joint name="press_pump_hinge" type="hinge" axis="1 0 0" range="0 0.4" />
                    <geom name="press_grip" type="capsule" size="0.01 0.04" />
                  </body>
                </body>
                <body name="press_dummy" pos="0 0 0" />
                {parts_xml}
              </worldbody>
            </mujoco>
            """
        )

    # 1. O6 mode: no suction tool, no fake press_pump_paddle, cylindrical nest floor, passive elastic tweezers + stand.
    root_o6 = make_crimp_root()
    advanced_lab_scene.crimper_fixture(root_o6, tmp_path / "base.xml", use_o6=True, sources=tmp_path)
    advanced_lab_scene.o6_tweezers_fixture(root_o6, tmp_path)
    assert suction_calls == []
    geoms_o6 = {g.get("name"): g for g in root_o6.findall(".//geom")}
    assert "press_pump_paddle" not in geoms_o6
    assert geoms_o6["press_nest_floor"].get("type") == "cylinder"
    assert {"tweezer_stand_base", "tweezer_stand_deck", "o6_crimp_tray_mat", "tw_cradle_bar", "tw_rear_lug"} <= set(geoms_o6)
    assert {"tw_index_seat", "tw_palm_vise", "tw_thumb_catch", "tw_tip_pad_a", "tw_tip_pad_b", "tweezer_stand_rear_rail"} <= set(geoms_o6)
    assert {"tweezer_stand_post_p", "tweezer_stand_post_n", "tweezer_stand_rail_p", "tweezer_stand_rail_n"} <= set(geoms_o6)
    # Bare silver tweezers on fingers: zero fake finger blocks, and all auxiliary alignment/tip pads invisible.
    for removed in ("tw_grip_collar", "tw_thumb_pad", "tw_thumb_stop", "tw_press_pad"):
        assert removed not in geoms_o6
    for pad_name in ("tw_cradle_bar", "tw_rear_lug", "tw_index_seat", "tw_palm_vise", "tw_thumb_catch", "tw_tip_pad_a", "tw_tip_pad_b", "tweezer_stand_rear_rail"):
        assert geoms_o6[pad_name].get("group") == "3"
        assert geoms_o6[pad_name].get("rgba") == "0 0 0 0"
    # Horizontal lateral tweezers frame keeps shaft parallel to thin sheets (pitch=0, +Y upward) and legacy helper stays valid.
    assert advanced_lab_scene.O6_TWEEZER_PITCH_DEG == 0.0
    R_sup, R_ref = advanced_lab_scene.o6_tweezer_frame_sup()
    assert abs(float(R_ref[2, 0])) < 1e-9
    assert np.allclose(R_sup[:, 0], R_ref[:, 0])
    assert np.allclose(R_sup[:, 1], -R_ref[:, 1])
    assert np.allclose(R_sup[:, 2], -R_ref[:, 2])
    assert np.isclose(np.linalg.det(R_sup), 1.0)
    assert np.isclose(np.linalg.det(advanced_lab_scene.o6_tweezer_in_tcp()), 1.0)
    tw_joint = root_o6.find(".//joint[@name='tw_close']")
    assert tw_joint is not None and float(tw_joint.get("stiffness")) > 0.0
    tw_range = [float(v) for v in tw_joint.get("range").split()]
    assert tw_range[0] < 0.0 and tw_range[1] <= 0.10
    # Zero fake actuator on tweezers hinge: closed physically by O6 thumb directly on bare tw_arm_b.
    assert all(a.get("joint") != "tw_close" for a in root_o6.findall("./actuator/*"))

    # 2. 90D legacy mode: keeps suction_tool, press_pump_paddle, box nest floor, and no tweezers.
    root_90d = make_crimp_root()
    advanced_lab_scene.crimper_fixture(root_90d, tmp_path / "base.xml", use_o6=False, sources=tmp_path)
    assert len(suction_calls) == 1
    geoms_90d = {g.get("name"): g for g in root_90d.findall(".//geom")}
    assert "press_pump_paddle" in geoms_90d
    assert geoms_90d["press_nest_floor"].get("type") == "box"
    assert root_90d.find(".//body[@name='tweezers']") is None


def test_crimp_acceptance_dual_mode_o6_bilateral_and_90d_suction():
    from advanced_lab_scene import PART_DIMENSIONS

    order = list(lab_contracts.DEFAULT_PARTS)
    steps = []
    for part in order:
        steps.extend([
            {"skill": "grasp", "arm": "right", "object": part},
            {"skill": "lift", "arm": "right", "object": part},
            {"skill": "place_held", "arm": "right", "object": part, "target": "assembly_nest"},
            {"skill": "retreat", "arm": "right"},
        ])
    steps.extend([
        {"skill": "transfer_cell", "arm": "right"},
        {"skill": "pump_press", "arm": "right"},
        {"skill": "retreat", "arm": "right"},
    ])

    nest_xyz = [0.488, -0.174, 0.9295]
    # Exact stacked Z positions (zero gap between adjacent layers).
    z_map = {}
    surf = nest_xyz[2]
    for p in order:
        half = PART_DIMENSIONS[p][1]
        z_map[p] = (surf + 0.0016) if p == "case_shell" else (surf + half)
        surf = (z_map[p] - 0.0010) if p == "case_shell" else (z_map[p] + half)

    def build_run(robot_id, *, cheat_suction=False, drop_grip=False):
        plan = {"goal": "assemble_crimp_cell", "robot_id": robot_id, "parts_order": order, "steps": steps}
        rows = []
        trace = []
        t = 0.0
        placed_so_far = []
        seals = []

        def add_row(phase, *, grips_on=None, suction_part=None, contacts=(), shuttle_m=0.0, shuttle_latched=False,
                    shuttle_hand_n=0.0, pump_rad=0.0, pump_n=0.0, ram_m=0.0, press_n=0.0, stack_ok=False):
            nonlocal t
            poses = {p: ([nest_xyz[0], nest_xyz[1], z_map[p]], np.eye(3).tolist()) for p in order}
            grips = {p: {"l": False, "r": (p == grips_on)} for p in order}
            rows.append({
                "t": round(t, 4),
                "phase": phase,
                "nest_xyz": nest_xyz,
                "poses": poses,
                "grips": grips,
                "suction_part": suction_part,
                "suction_seals": list(seals),
                "contact_pairs": list(contacts),
                "shuttle_m": shuttle_m,
                "shuttle_latched": shuttle_latched,
                "shuttle_hand_n": shuttle_hand_n,
                "pump_rad": pump_rad,
                "pump_n": pump_n,
                "ram_m": ram_m,
                "press_n": press_n,
                "stack_on_fixture": stack_ok,
            })
            t += 0.02

        add_row("settle")
        is_o6 = robot_id in {"g2crsb_o6", "g2crsb_o6_v2"}
        for idx, step in enumerate(steps):
            start = len(rows)
            phase = f"{idx:02d}_{step['skill']}"
            sk = step["skill"]
            if sk == "grasp":
                obj = step["object"]
                if not is_o6:
                    seals.append({"part": obj, "load_n": 0.002, "time_s": round(t + 0.02, 4)})
                for k in range(4):
                    g = None if (drop_grip and obj == "separator" and k == 3) else (obj if is_o6 else None)
                    sp = obj if (not is_o6 or (cheat_suction and obj == "case_shell")) else None
                    add_row(phase, grips_on=g, suction_part=sp)
            elif sk == "place_held":
                obj = step["object"]
                sup = "press_nest_floor" if not placed_so_far else placed_so_far[-1]
                for _ in range(12):
                    add_row(phase, contacts=[([f"{obj}_body", f"{sup}_body"], [obj, sup])])
                placed_so_far.append(obj)
            elif sk == "transfer_cell":
                for _ in range(5):
                    add_row(phase, shuttle_m=0.1315, shuttle_latched=True, shuttle_hand_n=2.0, stack_ok=True)
            elif sk == "pump_press":
                for _ in range(20):
                    add_row(phase, shuttle_m=0.1315, shuttle_latched=True, pump_rad=0.30, pump_n=3.5,
                            ram_m=0.029, press_n=22.0, stack_ok=True)
            else:
                for _ in range(3):
                    add_row(phase, shuttle_m=0.1315 if idx >= 20 else 0.0,
                            shuttle_latched=idx >= 20, stack_ok=len(placed_so_far) == len(order))
            trace.append({"step": step, "phase": phase, "start_tick": start, "end_tick": len(rows)})
        for _ in range(25):
            add_row("settled", shuttle_m=0.1315, shuttle_latched=True, stack_ok=True)
        return lab_acceptance.verify_lab(rows, plan, trace)

    checks_o6, _ = build_run("g2crsb_o6_v2")
    assert all(checks_o6.values()), checks_o6

    checks_cheat, _ = build_run("g2crsb_o6_v2", cheat_suction=True)
    assert checks_cheat["actual_pickup_contacts"] is False

    checks_drop, _ = build_run("g2crsb_o6_v2", drop_grip=True)
    assert checks_drop["actual_pickup_contacts"] is False

    checks_90d, _ = build_run("g2crsb90d")
    assert all(checks_90d.values()), checks_90d

