"""V2 plugin bridge for the 4 original tabletop scenes (phone_in_box, phone_on_table, cap_pen, weigh_sample)."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from nexus import ROOT, enable_legacy_imports
from nexus.core.contracts import SceneSpec, SkillPlan

GOALS = ("phone_in_box", "phone_on_table", "cap_pen", "weigh_sample")


def make_plan(scene: SceneSpec, instruction: str = "", **params) -> SkillPlan:
    if scene.goal not in GOALS:
        raise ValueError(f"Unsupported legacy tabletop goal: {scene.goal}")
    return SkillPlan(scene.goal, deepcopy(scene.steps), {**deepcopy(scene.params), **params}, instruction)


def validate_plan(plan: SkillPlan, scene: SceneSpec) -> bool:
    if plan.goal not in GOALS:
        raise ValueError(f"Unsupported legacy tabletop goal: {plan.goal}")
    return True


def build_scene(scene: SceneSpec, output: Path, seed: int, plan: SkillPlan) -> tuple[Path, dict]:
    enable_legacy_imports()
    from mujoco_runner import scene_for

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    xml = scene_for(ROOT / "assets", scene.goal, str(seed % 5) if scene.goal != "weigh_sample" else "0", output)
    meta = {"id": scene.id, "robot": scene.robot, "goal": scene.goal, "seed": seed, "plugin": scene.plugin}
    return xml, meta


def run_episode(scene: SceneSpec, plan: SkillPlan, output: Path, seed: int):
    enable_legacy_imports()
    from mujoco_runner import run_episode as legacy_run
    from nexus.plugins.battery_lab.acceptance import from_legacy_report
    from nexus.plugins.battery_lab.runtime import read_trajectory
    from nexus.core.contracts import EpisodeBundle
    import mujoco

    output = Path(output)
    xml, meta = build_scene(scene, output, seed, plan)
    raw = output / "raw"
    legacy_plan = {"supported": True, "robot_id": scene.robot, "goal": scene.goal, "steps": plan.steps, "count": 1}
    _, report = legacy_run(xml, legacy_plan, seed, raw)
    acceptance = from_legacy_report(report)
    frames, states, actions = read_trajectory(raw, mujoco.MjModel.from_xml_path(str(xml)))
    return EpisodeBundle(
        xml, scene.robot, plan.instruction or scene.description, frames,
        ("workcell", "left_wrist", "right_wrist"), acceptance,
        state_names=states, action_names=actions, action_timing="next_interval",
    )
