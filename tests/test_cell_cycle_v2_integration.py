"""Check the pure G2 inventories and explicitly loaded capture descriptors."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
import subprocess
import sys

import pytest

from nexus import ROOT
from nexus.planning.llm import FakeLLM
from nexus.planning.planner import plan_task
from nexus.tasks.task_registry import TaskRegistry
from nexus.assets.asset_registry import AssetRegistry
from nexus.scenes.scene_registry import SceneRegistry
from nexus.core.skill_registry import SkillRegistry
from nexus.data.ingest_interface import IngestRequest, get_ingester
from nexus.core.contracts import SkillPlan, TaskSpec
from nexus.plugins.cell_cycle.contracts import REQUIRED_INSTRUMENTS, REQUIRED_OBJECTS, STAGE_SPECS, default_steps

PYTHON = sys.executable


def test_cell_cycle_assets_registered():
    assets = AssetRegistry()
    robot = assets.get("g2_o6")
    assert robot.kind == "robot"
    assert "cell_cycle" in robot.capabilities
    assert "dexterous_o6" in robot.capabilities
    assert robot.cameras == ("workcell", "left_wrist", "right_wrist")
    for obj_id in REQUIRED_OBJECTS:
        spec = assets.get(obj_id)
        assert spec.kind == "object"
        assert spec.metadata.get("plugin") == "cell_cycle"
    for inst_id in REQUIRED_INSTRUMENTS:
        spec = assets.get(inst_id)
        assert spec.kind == "instrument"
        assert spec.metadata.get("plugin") == "cell_cycle"


def test_cell_cycle_15_skills_registered_and_cataloged():
    assets = AssetRegistry()
    skills = SkillRegistry()
    catalog = {entry["name"]: entry for entry in skills.to_llm_catalog(assets.get("g2_o6").capabilities)}
    for name, _, _ in STAGE_SPECS:
        assert name in catalog
        assert "cell_cycle" in catalog[name]["capabilities"]


def test_cell_cycle_scene_and_plan_validation():
    assets = AssetRegistry()
    skills = SkillRegistry()
    scene = SceneRegistry().get("g2_o6_cell_cycle")
    assert scene.robot == "g2_o6"
    assert not {"goal", "params", "steps", "plugin"} & asdict(scene).keys()
    assert {e.asset for e in scene.objects} == REQUIRED_OBJECTS
    assert {e.asset for e in scene.instruments} == REQUIRED_INSTRUMENTS
    task = TaskSpec("capture_order", "Validate the recorded operations", scene.robot,
                    scene.id, goal=["o6_stage_15_done"])
    plan = SkillPlan(task.id, default_steps(), "file", goal=task.goal)
    assert len(plan.steps) == 15
    capabilities = assets.get(scene.robot).capabilities
    assert skills.validate_plan(plan, scene, assets, capabilities, task=task)
    partial = plan.steps[:-1]
    wrong_dose = [{**s, "dose_ul": 50} if "dose_ul" in s else s for s in plan.steps]
    for steps in (partial, wrong_dose, plan.steps[::-1]):
        with pytest.raises(ValueError):
            skills.validate_plan(replace(plan, steps=steps), scene, assets, capabilities, task=task)


def test_cell_cycle_ingester_registered(tmp_path):
    cls = get_ingester("cell_cycle_recording")
    ingester = cls()
    with pytest.raises(FileNotFoundError, match="Missing licensed G2/O6 cell-cycle bundle"):
        ingester.ingest(IngestRequest(source=tmp_path / "missing", robot="g2_o6", instruction="test"))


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
