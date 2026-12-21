"""Integration tests verifying G2/O6 15-stage coin-cell workflow registration in Nexus V2."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from nexus import ROOT
from nexus.core.asset_registry import AssetRegistry
from nexus.core.scene_registry import SceneRegistry
from nexus.core.skill_registry import SkillRegistry
from nexus.data.ingest_interface import IngestRequest, get_ingester
from nexus.planning.nl_compiler import NLCompiler
from nexus.plugins.cell_cycle.contracts import REQUIRED_INSTRUMENTS, REQUIRED_OBJECTS, STAGE_SPECS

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
    scenes = SceneRegistry()
    planner = NLCompiler(assets, skills, scenes)

    scene = scenes.get("g2_o6_cell_cycle")
    assert scene.robot == "g2_o6"
    assert scene.plugin == "cell_cycle"
    assert len(scene.steps) == 15

    plan = planner.compile(scene, "用双臂取镊、叠装扣式电池、移液100微升、合壳并压封")
    assert plan.goal == "g2_o6_cell_cycle"
    assert len(plan.steps) == 15
    assert plan.params["dose_ul"] == 100.0

    # Reject unsupported dose volume
    with pytest.raises(ValueError, match="100 uL"):
        planner.compile(scene, "转移50微升电解液")

    # Reject negated instruction
    with pytest.raises(ValueError, match="negate"):
        planner.compile(scene, "不要压封")

    # Reject import_recording without review=True
    with pytest.raises(ValueError, match="review"):
        planner.compile(scene, mode="import_recording", review=False)

    # Allow import_recording with review=True
    review_plan = planner.compile(scene, mode="import_recording", review=True)
    assert review_plan.params["mode"] == "import_recording"
    assert review_plan.params["review"] is True


def test_cell_cycle_ingester_registered(tmp_path):
    cls = get_ingester("cell_cycle_recording")
    ingester = cls()
    with pytest.raises(FileNotFoundError, match="Missing licensed G2/O6 cell-cycle bundle"):
        ingester.ingest(IngestRequest(source=tmp_path / "missing", robot="g2_o6", instruction="test"))


def test_cell_cycle_cli_plan_only_and_discovery(tmp_path):
    out_dir = tmp_path / "o6_plan"
    res = subprocess.run(
        [
            PYTHON, "-m", "nexus.cli", "run",
            "--scene", "g2_o6_cell_cycle",
            "--instruction", "用双臂完成15步扣式电池装配并移液100微升",
            "--plan-only",
            "--output", str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["goal"] == "g2_o6_cell_cycle"
    assert len(payload["steps"]) == 15
    assert (out_dir / "plan.json").is_file()

    skills_res = subprocess.run(
        [PYTHON, "-m", "nexus.cli", "skill", "list", "--robot", "g2_o6"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    listed = {item["name"] for item in json.loads(skills_res.stdout)}
    assert "o6_pick_tweezers" in listed
    assert "o6_retrieve_cell_to_table" in listed
