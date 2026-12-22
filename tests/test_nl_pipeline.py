"""Route A from natural language through real physics and LeRobot publication."""
from dataclasses import replace
import json
import shutil
import sys

import pytest
import yaml

from nexus import cli
from nexus.assets.asset_registry import AssetRegistry
from nexus.core.errors import PlanningError, ValidationError
from nexus.core.skill_registry import SkillRegistry
from nexus.data.lerobot_exporter import verify_dataset
from nexus.planning.llm import FakeLLM
from nexus.planning.planner import plan_task
from nexus.planning.task_plan import task_plan
from nexus.planning.validator import validate_plan
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


@pytest.mark.parametrize("bad_steps", [
    [{"skill": "place_on", "object": "blue_cube", "target": "red_cube"}],
    [{"skill": "pick", "object": "blue_cube"}],
])
def test_validation_feedback_and_retry_limit(bad_steps):
    task = TaskRegistry().get("stack_blue_on_red")
    scene = SceneRegistry().get(task.scene)
    assets, skills = AssetRegistry(), SkillRegistry()
    bad = {"steps": bad_steps}
    with pytest.raises(ValidationError) as failure:
        validate_plan(replace(task_plan(task), steps=bad_steps), scene, assets, skills,
                      assets.get(task.robot).capabilities, task)
    llm = FakeLLM([bad, {"steps": task.steps}])
    plan = plan_task(task, scene, assets, skills, llm)
    assert plan.attempts == 2 and plan.planner == "llm" and plan.steps == task.steps
    first, second = llm.calls
    assert len(first) == 2 and second[:2] == first
    assert second[2]["role"] == "assistant" and json.loads(second[2]["content"]) == bad
    assert second[3] == {"role": "user", "content": str(failure.value)}

    llm = FakeLLM([bad] * 3)
    with pytest.raises(PlanningError) as exhausted:
        plan_task(task, scene, assets, skills, llm)
    assert len(llm.calls) == 3 and str(failure.value) in str(exhausted.value)


INSTRUCTION = "用franka把蓝色方块放在红色方块上"
TRANSFER = dict(
    id="stack", robot="franka_panda", scene=None,
    entities=[dict(mention="蓝色方块", asset="blue_cube", kind="object"),
              dict(mention="红色方块", asset="red_cube", kind="object")],
    goal=["on:blue_cube:red_cube"], checks=[], params={},
)
STEPS = [
    {"skill": "pick", "object": "blue_cube"},
    {"skill": "place_on", "object": "blue_cube", "target": "red_cube"},
    {"skill": "retreat"},
]


def run_instruction(monkeypatch, output, instruction, *args, library="library"):
    monkeypatch.setattr(sys, "argv", ["nexus", "--library", str(library), "run",
                                     "--instruction", instruction, "--output", str(output),
                                     "--width", "64", "--height", "48", *args])
    cli.main()


def test_reuse_and_publish(monkeypatch, tmp_path, capsys):
    class GateAwareLLM(FakeLLM):
        def complete_json(self, messages):
            if self.calls:
                assert json.loads((tmp_path / "scene_meta.json").read_text())["gates"]["reachable"]
            return super().complete_json(messages)

    llm = GateAwareLLM([TRANSFER, {"steps": STEPS}])
    monkeypatch.setattr(cli, "QwenClient", lambda: llm)
    run_instruction(monkeypatch, tmp_path, INSTRUCTION, "--seed", "42", "--save-scene")
    result = json.loads(capsys.readouterr().out)
    assert result["scene"] == "franka_tabletop_cubes" and result["accepted"]
    assert llm.calls[0][1]["content"] == INSTRUCTION
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["instruction"] == INSTRUCTION and plan["planner"] == "llm"
    assert json.loads((tmp_path / "acceptance.json").read_text())["checks"]["goal:on:blue_cube:red_cube"]
    info = verify_dataset(tmp_path / "dataset")
    assert info["codebase_version"] == "v3.0" and info["total_frames"] == result["frames"] > 0


def test_missing_asset_exits_two(monkeypatch, tmp_path, capsys):
    missing = dict(mention="绿色圆柱", asset=None, kind="object")
    llm = FakeLLM([{**TRANSFER, "entities": [missing, TRANSFER["entities"][1]]}])
    monkeypatch.setattr(cli, "QwenClient", lambda: llm)
    with pytest.raises(SystemExit) as exc:
        run_instruction(monkeypatch, tmp_path, "用franka把绿色圆柱放在红色方块上")
    assert exc.value.code == 2
    assert capsys.readouterr().err.strip() == "缺失资产：绿色圆柱 (object)，请补充到 library/assets/"
    assert not (tmp_path / "scene.xml").exists()


def test_instruction_requires_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        run_instruction(monkeypatch, tmp_path, INSTRUCTION)
    assert exc.value.code != 0 and "DASHSCOPE_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "plan.json").exists()


@pytest.fixture
def extended_library(tmp_path):
    library = tmp_path / "library"
    shutil.copytree("library", library)
    source = library / "assets/objects/blue_cube/asset.yaml"
    cube = yaml.safe_load(source.read_text())
    cube.update(id="green_cube", description="4 cm green cube 绿色方块",
                tags=["cube", "graspable", "stackable", "green"])
    cube["attributes"]["color"] = "green"
    cube["geometry"]["rgba"] = [.1, .8, .1, 1]
    path = library / "assets/objects/green_cube/asset.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cube, allow_unicode=True))
    return library


@pytest.mark.parametrize("save", [False, True], ids=["three_cube_stack", "save_scene"])
def test_new_asset_composes_three_cube_scene(monkeypatch, tmp_path, extended_library, save):
    green = dict(mention="绿色方块", asset="green_cube", kind="object")
    task = {**TRANSFER, "entities": [green, *TRANSFER["entities"]],
            "goal": ["on:green_cube:blue_cube", "on:blue_cube:red_cube"]}
    steps = STEPS[:2] + [
        {"skill": "pick", "object": "green_cube"},
        {"skill": "place_on", "object": "green_cube", "target": "blue_cube"},
        {"skill": "retreat"},
    ]
    llm = FakeLLM([task, {"steps": steps}])
    monkeypatch.setattr(cli, "QwenClient", lambda: llm)
    output = tmp_path / "run"
    before = {s.id for s in SceneRegistry(extended_library / "scenes").list()}
    args = ["--save-scene", "--plan-only"] if save else []
    run_instruction(monkeypatch, output, "用franka把蓝色方块放在红色方块上，再把绿色方块放在蓝色方块上",
                    *args, library=extended_library)
    assert "绿色方块" in llm.calls[0][0]["content"]
    meta = json.loads((output / "scene_meta.json").read_text())
    assert meta["id"] not in before and set(meta["objects"]) == {"red_cube", "blue_cube", "green_cube"}
    assert meta["gates"]["reachable"] and all(meta["gates"].values())
    assert json.loads((output / "plan.json").read_text())["steps"] == steps
    path = extended_library / "scenes" / meta["id"] / "scene.yaml"
    assert path.is_file() == save
    if save:
        saved = SceneRegistry(extended_library / "scenes").get(meta["id"])
        assert saved.layout["mode"] == "random_region" and len(saved.objects) == 3
        assert not {"steps", "goal", "instruction", "checks"} & yaml.safe_load(path.read_text()).keys()
    else:
        report = json.loads((output / "acceptance.json").read_text())
        assert report["accepted"] and all(report["checks"]["goal:" + goal] for goal in task["goal"])
        tail = (output / "physics.jsonl").read_text().splitlines()[-15:]
        for frame in map(json.loads, tail):
            positions = frame["positions"]
            assert positions["green_cube"][2] > positions["blue_cube"][2] + .038
            assert positions["blue_cube"][2] > positions["red_cube"][2] + .038
