"""Check the pure G2 inventories and explicitly loaded capture descriptors."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
import subprocess
import sys


from nexus import ROOT
from nexus.planning.llm import FakeLLM
from nexus.planning.planner import plan_task
from nexus.tasks.task_registry import TaskRegistry
from nexus.assets.asset_registry import AssetRegistry
from nexus.scenes.scene_registry import SceneRegistry
from nexus.core.skill_registry import SkillRegistry
from cell_cycle.trajectory import ACTUATORS, STATE

PYTHON = sys.executable


def test_recording_is_an_inventory_without_stage_skills():
    assets = AssetRegistry()
    scene = SceneRegistry().get("g2_o6_cell_cycle")
    robot = assets.get(scene.robot)
    assert robot.state_names == STATE and robot.action_names == ACTUATORS
    assert robot.cameras == ("workcell", "left_wrist", "right_wrist")
    assert "cell_cycle" not in robot.capabilities
    assert all("cell_cycle" not in skill.capabilities for skill in SkillRegistry().list())
    assert len(scene.objects) == 6 and len(scene.instruments) == 2
    for entry in scene.entities:
        spec = assets.get(entry.asset)
        assert spec.kind == ("object" if entry in scene.objects else "instrument")
        assert "plugin" not in spec.metadata


def test_cell_cycle_cli_discovers_environment_without_replay_steps():
    res = subprocess.run([PYTHON, "-m", "nexus.cli", "scene", "show", "g2_o6_cell_cycle"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    payload = json.loads(res.stdout)
    assert payload["id"] == "g2_o6_cell_cycle"
    assert not {"steps", "goal", "params", "plugin"} & payload.keys()

    skills_res = subprocess.run(
        [PYTHON, "-m", "nexus.cli", "skill", "list", "--robot", "g2_o6"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    listed = {item["name"] for item in json.loads(skills_res.stdout)}
    assert "o6_pick_tweezers" not in listed
    assert "o6_retrieve_cell_to_table" not in listed
    assert "o6_precision_pinch_place" in listed
    assert "o6_finger_twist_and_press" in listed
    assert "o6_bimanual_pipette_dose" in listed


def test_g2_o6_ultrasonic_clean_scene_and_linkerhand_assets():
    assets = AssetRegistry()
    for hand_id in ("linkerhand_o6_left", "linkerhand_o6_right"):
        spec = assets.get(hand_id)
        assert "dexterous_o6" in spec.capabilities
    # Check imported battery-lab-mujoco extra assets are discoverable
    for extra_id in ("blab_tweezers", "blab_parts_tray", "blab_reagent_100ml_clear"):
        assert assets.get(extra_id).id == extra_id

    scene = SceneRegistry().get("g2_o6_ultrasonic_clean")
    template = TaskRegistry().get("o6_ultrasonic_clean")
    task = replace(template, robot=scene.robot, scene=scene.id, steps=[],
                   instruction="请调用 g2_o6_ultrasonic_clean 场景，把清洗练习件放进网篮并拧动定时旋钮2圈",
                   goal=[template.goal[0], "actuated:uc_cap_right:twist_ccw:2"])
    llm = FakeLLM([{"steps": [template.steps[0], dict(template.steps[1], value=2)]}])
    plan = asdict(plan_task(task, scene, assets, SkillRegistry(), llm))
    assert plan["goal"] == ["at:cleaning_part:uc_basket", "actuated:uc_cap_right:twist_ccw:2"]
    assert plan["steps"][0]["skill"] == "o6_precision_pinch_place"
    assert plan["steps"][1]["skill"] == "o6_finger_twist_and_press"
    assert plan["steps"][1]["value"] == 2
