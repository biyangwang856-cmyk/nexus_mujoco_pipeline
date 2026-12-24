"""Unit and physics tests for Narcissus-inspired scene, trajectory, ablation, stress, and visual verifiers."""
from dataclasses import replace
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from nexus.checks.physics_ablation import (
    verify_control_replay,
    verify_friction_ablation,
    verify_open_jaw_drop,
)
from nexus.checks.robosim_verifier import (
    audit_model_facts,
    run_robosim_physics_suite,
    run_task_gauntlet,
)
from nexus.core.contracts import SceneGateReport, SkillPlan
from nexus.core.errors import SceneGateError, ValidationError
from nexus.core.skill_registry import SkillRegistry
from nexus.planning.task_plan import task_plan
from nexus.rendering.visual_audit import FakeVLMJudge, audit_rendered_frames
from nexus.runtime.acceptance import verify_episode
from nexus.runtime.runner import EpisodeRunner
from nexus.runtime.stress import HardwareStressConfig, replay_under_stress
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.gates import SceneGates
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


# ---------------------------------------------------------------------------
# P0: Scene Verifier (Anti-Shortcut, Support Balance, Preflight, Visibility)
# ---------------------------------------------------------------------------


def test_scene_gates_evaluate_returns_structured_report_for_valid_scene(tmp_path):
    xml, meta = SceneCompiler().compile("franka_tabletop_cubes", tmp_path, seed=0)
    report = SceneGates.evaluate(xml, meta)
    assert isinstance(report, SceneGateReport)
    assert report.passed
    assert report.blockers() == []
    for key in ("gravity", "no_weld", "valid_timestep", "free_objects_valid",
                "solid_fixtures", "no_interpenetration", "stable",
                "support_balance", "reachable", "kinematic_preflight"):
        assert report.checks[key] is True
    assert "support_balance" in report.metrics
    assert "camera_visibility" in report.metrics
    assert set(report.metrics["camera_visibility"]["visible_objects"]) == {"red_cube", "blue_cube"}


def test_scene_gates_reject_connect_shortcut_on_free_object(tmp_path):
    xml, meta = SceneCompiler().compile("franka_tabletop_cubes", tmp_path, seed=0)
    tree = ET.parse(xml)
    eq = tree.find("equality")
    if eq is None:
        eq = ET.SubElement(tree.getroot(), "equality")
    ET.SubElement(eq, "connect", body1="red_cube", body2="panda_hand", anchor="0 0 0")
    tree.write(xml)
    report = SceneGates.evaluate(xml, meta)
    assert not report.passed
    assert report.checks["no_weld"] is False
    with pytest.raises(SceneGateError, match="connect"):
        SceneGates.verify(xml, meta)


def test_scene_gates_reject_non_solid_table_or_zero_friction_object(tmp_path):
    xml, meta = SceneCompiler().compile("franka_tabletop_cubes", tmp_path, seed=0)
    tree = ET.parse(xml)
    table = tree.find(".//geom[@name='table']")
    table.set("contype", "0")
    table.set("conaffinity", "0")
    tree.write(xml)
    report = SceneGates.evaluate(xml, meta)
    assert not report.passed
    assert report.checks["solid_fixtures"] is False
    with pytest.raises(SceneGateError, match="Non-solid"):
        SceneGates.verify(xml, meta)

    # Now restore table but set extreme infinite-stick friction on red_cube
    xml2, meta2 = SceneCompiler().compile("franka_tabletop_cubes", tmp_path / "b", seed=0)
    tree2 = ET.parse(xml2)
    cube_geom = tree2.find(".//body[@name='red_cube']/geom")
    cube_geom.set("friction", "50 0.1 0.01")
    tree2.write(xml2)
    report2 = SceneGates.evaluate(xml2, meta2)
    assert not report2.passed
    assert report2.checks["solid_fixtures"] is False


def test_scene_gates_camera_visibility_flags_out_of_frustum_camera(tmp_path):
    xml, meta = SceneCompiler().compile("franka_tabletop_cubes", tmp_path, seed=0)
    tree = ET.parse(xml)
    cam = tree.find(".//camera[@name='workcell']")
    cam.set("pos", "0.4 0.0 2.0")
    cam.set("xyaxes", "1 0 0 0 -1 0")  # MuJoCo cameras look along -Z_cam -> looking straight UP (+Z) away from tabletop!
    cam.attrib.pop("quat", None)
    tree.write(xml)
    report = SceneGates.evaluate(xml, meta)
    # Camera visibility is a warning by default (does not break blocker gates), but is clearly reported.
    assert report.passed
    vis_gate = next(g for g in report.gates if g.name == "camera_visibility")
    assert vis_gate.passed is False
    assert set(vis_gate.metrics["out_of_frustum"]) == {"red_cube", "blue_cube"}


# ---------------------------------------------------------------------------
# P1: Trajectory Layer-0 Physics & Kinematics Verifier
# ---------------------------------------------------------------------------


def test_trajectory_verifier_catches_penetration_external_force_jumps_and_tail_drift():
    plan = SkillPlan("demo", [{"skill": "retreat", "height": 0.05}], "task")
    meta = {"objects": {"red_cube": {"body": "red_cube"}}}

    def make_good_frames(n=25):
        out = []
        for i in range(n):
            z = 0.05 + 0.004 * min(i, 14)
            out.append({
                "time": i / 50.0,
                "tcp": [0.4, 0.0, z],
                "ee_pos": [0.4, 0.0, z],
                "state": [0.0, 0.005 * i, 0.0],
                "warnings": 0,
                "external_force_max": 0.0,
                "max_penetration_m": 0.0005,
                "worst_penetration_pair": ["red_cube", "table"],
                "joint_limit_excess": 0.0,
                "positions": {"red_cube": [0.45, 0.0, 0.02]},
            })
        return out

    base = make_good_frames()
    ok = verify_episode(None, plan, base, meta, [(0, 15)], SkillRegistry())
    assert ok.accepted
    assert ok.checks["no_warnings"]
    assert ok.checks["no_external_force"]
    assert ok.checks["no_deep_penetration"]
    assert ok.checks["joint_limits"]
    assert ok.checks["smooth_kinematics"]
    assert ok.checks["terminal_stability"]

    # 1. Inject deep penetration
    bad_pen = make_good_frames()
    bad_pen[8]["max_penetration_m"] = 0.015
    r_pen = verify_episode(None, plan, bad_pen, meta, [(0, 15)], SkillRegistry())
    assert not r_pen.accepted and not r_pen.checks["no_deep_penetration"]
    assert any(g["name"] == "no_deep_penetration" for g in r_pen.details["failed_gates"])

    # 2. Inject external cheat force
    bad_ext = make_good_frames()
    bad_ext[4]["external_force_max"] = 2.5
    r_ext = verify_episode(None, plan, bad_ext, meta, [(0, 15)], SkillRegistry())
    assert not r_ext.accepted and not r_ext.checks["no_external_force"]

    # 3. Inject violent single-step joint snap (tracking torque cutoff risk)
    bad_snap = make_good_frames()
    bad_snap[6]["state"] = [0.0, 1.2, 0.0]
    r_snap = verify_episode(None, plan, bad_snap, meta, [(0, 15)], SkillRegistry())
    assert not r_snap.accepted and not r_snap.checks["smooth_kinematics"]

    # 4. Inject joint limit violation
    bad_lim = make_good_frames()
    bad_lim[5]["joint_limit_excess"] = 0.12
    r_lim = verify_episode(None, plan, bad_lim, meta, [(0, 15)], SkillRegistry())
    assert not r_lim.accepted and not r_lim.checks["joint_limits"]

    # 5. Inject object sliding/exploding during terminal tail
    bad_tail = make_good_frames()
    bad_tail[-1]["positions"]["red_cube"] = [0.55, 0.0, 0.02]
    r_tail = verify_episode(None, plan, bad_tail, meta, [(0, 15)], SkillRegistry())
    assert not r_tail.accepted and not r_tail.checks["terminal_stability"]


# ---------------------------------------------------------------------------
# P1 + P2 Live MuJoCo Integration: Replay, Open-Jaw, Friction Ablation, Stress
# ---------------------------------------------------------------------------


def test_live_panda_episode_passes_narcissus_replay_ablation_and_stress(tmp_path):
    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    plan = task_plan(task)
    runner = EpisodeRunner()
    ep_dir = tmp_path / "episode"
    bundle = runner.run(scene, plan, ep_dir, seed=0, task=task)

    # Layer-0 + Skill + Goal checks all pass on live MuJoCo rollout
    assert bundle.acceptance.accepted
    assert bundle.acceptance.checks["no_warnings"]
    assert bundle.acceptance.checks["no_external_force"]
    assert bundle.acceptance.checks["no_deep_penetration"]
    assert bundle.acceptance.checks["joint_limits"]
    assert bundle.acceptance.checks["smooth_kinematics"]
    assert bundle.acceptance.checks["terminal_stability"]

    # 1. Deterministic control-only replay verification (zero drift)
    controls = np.load(ep_dir / "controls.npy")
    meta = SceneCompiler().compile(scene, tmp_path / "meta_check", seed=0)[1]
    replay = verify_control_replay(bundle.scene_xml, controls, bundle.frames, meta["adapter"], meta=meta)
    assert replay["passed"], replay
    assert replay["max_qpos_error"] < 1e-8

    # 2. Pick a lifted frame (end of pick / lift) and run Narcissus Open-Jaw & Friction-Ablation controls!
    lifted = max(bundle.frames, key=lambda f: f["positions"]["red_cube"][2])
    assert lifted["positions"]["red_cube"][2] > 0.10

    jaw_res = verify_open_jaw_drop(bundle.scene_xml, lifted, "red_cube", meta["adapter"])
    assert jaw_res["passed"], jaw_res
    assert jaw_res["drop_m"] > 0.05

    fric_res = verify_friction_ablation(bundle.scene_xml, lifted, "red_cube")
    assert fric_res["passed"], fric_res
    assert fric_res["drop_z_m"] > 0.01

    # 3. Hardware disturbance stress suite (nominal + transport delay + low friction + mass)
    profiles = (
        HardwareStressConfig(name="nominal"),
        HardwareStressConfig(name="delay_1", transport_delay_steps=1),
        HardwareStressConfig(name="low_fric", friction_scale=0.85),
        HardwareStressConfig(name="heavy_mass", mass_scale=1.10),
    )
    stress = replay_under_stress(
        bundle.scene_xml, controls, meta, task, plan,
        bundle.acceptance.details["spans"], runner.skills, profiles,
        fps=bundle.fps, min_pass_rate=0.75,
    )
    assert stress["passed"], stress
    assert stress["profiles"][0]["accepted"] is True


# ---------------------------------------------------------------------------
# P2: Visual Optical Audit + Pluggable VLM Judge Hook (Pure Offline Tests)
# ---------------------------------------------------------------------------


def test_visual_audit_numeric_gates_and_fake_vlm_judge():
    # Synthesize a crisp, well-exposed moving video (T=6, H=32, W=32, 3)
    rng = np.random.default_rng(7)
    frames = np.full((6, 32, 32, 3), 120, dtype=np.uint8)
    mask = np.full((6, 32, 32), -1, dtype=np.int32)
    for t in range(6):
        x0 = 4 + t * 3
        frames[t, 8:20, x0:x0 + 8] = [210, 60, 50]
        frames[t, 20:28, 12:22] = [50, 80, 210]
        mask[t, 8:20, x0:x0 + 8] = 1
        mask[t, 20:28, 12:22] = 2
    semantics = {
        "1": {"geom_name": "g1", "body_name": "target_a", "asset": "asset_a", "kind": "object", "tags": []},
        "2": {"geom_name": "g2", "body_name": "target_b", "asset": "asset_b", "kind": "object", "tags": []},
    }
    judge = FakeVLMJudge([{"passed": True, "criteria": {"task_complete": True}, "notes": "clean"}])
    rep = audit_rendered_frames(
        frames, segmentation=mask, semantics=semantics,
        required_objects=("target_a", "target_b"),
        instruction="stack target_a on target_b",
        vlm_judge=judge,
    )
    assert rep.passed
    assert rep.checks["exposure_and_tone"]
    assert rep.checks["non_degenerate_sharpness"]
    assert rep.checks["temporal_non_frozen"]
    assert rep.checks["object_visibility"]
    assert rep.checks["vlm_judge"]
    assert len(judge.calls) == 1 and judge.calls[0]["frame_count"] == 4

    # Crushed black frozen video must fail exposure, sharpness, and temporal checks
    black = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    bad = audit_rendered_frames(black)
    assert not bad.passed
    assert not bad.checks["exposure_and_tone"]
    assert not bad.checks["non_degenerate_sharpness"]
    assert not bad.checks["temporal_non_frozen"]

    # Missing object in segmentation must fail visibility
    bad_vis = audit_rendered_frames(frames, segmentation=mask, semantics=semantics,
                                    required_objects=("target_a", "missing_obj"))
    assert not bad_vis.passed and not bad_vis.checks["object_visibility"]

    # Stress config validation rejects negative delay or nonpositive friction
    with pytest.raises(ValidationError):
        HardwareStressConfig(transport_delay_steps=-1)
    with pytest.raises(ValidationError):
        HardwareStressConfig(friction_scale=0.0)


# ---------------------------------------------------------------------------
# P3: RoboSimStudio-Ported Counterfactual Physics Suite & Task Gauntlet
# ---------------------------------------------------------------------------


def test_robosim_model_facts_and_counterfactual_suite_on_live_panda(tmp_path):
    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    plan = task_plan(task)
    runner = EpisodeRunner()
    ep_dir = tmp_path / "ep"
    bundle = runner.run(scene, plan, ep_dir, seed=0, task=task)
    assert bundle.acceptance.accepted

    controls = np.load(ep_dir / "controls.npy")
    _, meta = SceneCompiler().compile(scene, tmp_path / "meta", seed=0)

    # 1. Model facts on clean scene
    facts = audit_model_facts(bundle.scene_xml, meta)
    assert facts["passed"], facts
    assert facts["ties"] == [] and facts["kinematic"] == [] and facts["hidden_colliders"] == []

    # 2. Broken twin: invisible static collider & absurdly tiny mass should be flagged
    broken_xml = ep_dir / "broken.xml"
    tree = ET.parse(bundle.scene_xml)
    wb = tree.find("worldbody")
    phantom = ET.SubElement(wb, "body", name="phantom_prop", pos="0.4 0.0 0.02")
    ET.SubElement(phantom, "geom", name="phantom_col", type="box", size="0.02 0.02 0.02", group="3", rgba="0 0 0 0")
    tree.write(broken_xml)
    broken_facts = audit_model_facts(broken_xml, meta)
    assert any("phantom_prop/phantom_col" in h for h in broken_facts["hidden_colliders"])

    # 3. Full RoboSimStudio counterfactual suite (written, frozen, open, built, heavy, drop)
    suite = run_robosim_physics_suite(
        bundle.scene_xml, controls, meta, task, plan,
        bundle.acceptance.details["spans"], runner.skills,
        fps=bundle.fps,
    )
    assert suite["passed"], suite["report"]
    assert suite["checks"]["written"] is True
    assert suite["checks"]["flight"] is True
    assert suite["checks"]["grip_force"] is True
    assert suite["checks"]["frozen"] is True
    assert suite["checks"]["open"] is True
    assert suite["checks"]["built"] is True
    assert suite["checks"]["drop"] is True

    # 4. RoboSimStudio dynamic task gauntlet (non_trivial_start + do_nothing_floor)
    gauntlet = run_task_gauntlet(bundle.scene_xml, meta, task, plan, runner.skills, fps=bundle.fps)
    assert gauntlet["passed"], gauntlet["report"]
    assert gauntlet["checks"]["non_trivial_start"] is True
    assert gauntlet["checks"]["do_nothing_floor"] is True
