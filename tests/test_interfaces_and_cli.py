from dataclasses import asdict
import json
import subprocess
import sys

import pytest
import yaml

from nexus.scenes.scene_registry import SceneRegistry
from nexus.core.skill_registry import BaseSkill
from nexus.core.registry import register_skill
from nexus.tasks.task_registry import TaskRegistry
from nexus.planning.task_plan import task_plan
from nexus.planning.nl_compiler import NLCompiler


def cli(*args, check=True):
    return subprocess.run([sys.executable, "-m", "nexus.cli", *args], check=check,
                          text=True, capture_output=True)


@pytest.mark.parametrize(("library", "expected"), [
    ("asset", "franka_panda"), ("skill", "place_on"), ("scene", "battery_shared_bench"),
    ("task", "stack_blue_on_red"),
])
def test_discovery_cli(library, expected):
    result = cli(library, "list")
    assert expected in result.stdout and json.loads(result.stdout)


def test_scene_submission_and_build(tmp_path):
    scene = asdict(SceneRegistry().get("franka_tabletop_cubes"))
    scene["id"] = "my_stack"
    source = tmp_path / "submission.yaml"
    source.write_text(yaml.safe_dump(scene))
    prefix = ["--library", tmp_path / "library"]
    import shutil
    shutil.copytree("library/assets", tmp_path / "library/assets")
    cli(*prefix, "scene", "save", source)
    out = tmp_path / "example"
    cli(*prefix, "scene", "build", "my_stack", "--seed", "9", "--output", out)
    assert json.loads((out / "scene_meta.json").read_text())["seed"] == 9
    assert cli(*prefix, "scene", "save", source, check=False).returncode != 0


def test_plan_override_checks_task_identity_and_goal(tmp_path):
    task = json.loads(cli("task", "show", "stack_red_on_blue").stdout)
    source = tmp_path / "job.yaml"
    source.write_text(yaml.safe_dump({**task, "steps": []}))
    path = tmp_path / "override.json"
    args = ["run", "--task", source, "--plan", path, "--plan-only", "--output", tmp_path]
    path.write_text(json.dumps({"steps": task["steps"]}))
    result = json.loads(cli(*args).stdout)
    assert result["planner"] == "file" and result["goal"] == ["on:red_cube:blue_cube"]
    for change in ({"task_id": "wrong_task"}, {"goal": []}, {"steps": task["steps"][:1]}):
        path.write_text(json.dumps({**result, **change}))
        bad = cli(*args, check=False)
        assert bad.returncode != 0 and "Traceback" not in bad.stderr
    assert cli("platform", "--help", check=False).returncode != 0


def test_custom_module_loaded_and_abstract_class_rejected(tmp_path):
    with pytest.raises(TypeError):
        register_skill(BaseSkill)
    (tmp_path / "demo_skills.py").write_text("""
from nexus.skills.base import BaseSkill, SkillSpec, register_skill

@register_skill
class Pause(BaseSkill):
    spec = SkillSpec('demo_pause', 'maintain pose')
    def execute(self, ctx, **params):
        ctx.robot.wait(.5)
""")
    second = tmp_path / "other"
    second.mkdir()
    (second / "demo_skills.py").write_text(
        (tmp_path / "demo_skills.py").read_text().replace("demo_pause", "other_pause"))
    catalog = cli("--extensions", tmp_path, "--extensions", second, "skill", "list").stdout
    assert "demo_pause" in catalog and "other_pause" in catalog


def test_qwen_uses_catalog_and_validates_answer():
    scene = SceneRegistry().get("franka_tabletop_cubes")

    task = TaskRegistry().get("stack_red_on_blue")

    class TestAPI:
        def request(self, endpoint, payload):
            prompt = payload["messages"][0]["content"]
            assert all(k in prompt for k in ["red_cube", "franka_tabletop_cubes", "place_on", "preconditions"])
            output = {"goal": task.goal, "steps": task.steps}
            return {"choices":[{"message":{"content":json.dumps(output)}}]}, {}

    assert NLCompiler(api=TestAPI()).compile(scene, "stack red on blue").steps == task.steps

    class UnavailableAPI:
        def request(self, endpoint, payload):
            raise OSError("offline")

    with pytest.raises(OSError, match="offline"):
        NLCompiler(api=UnavailableAPI()).compile(scene, "stack red on blue")


def test_local_recipe_without_qwen_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("GENIE_QWEN_CONFIG", str(tmp_path / "missing.json"))
    result = cli("run", "--task", "stack_red_on_blue", "--plan-only", "--output", tmp_path)
    assert json.loads(result.stdout)["steps"][1]["skill"] == "place_on"


def test_reject_incomplete_stack_before_execution():
    from dataclasses import replace
    from nexus.assets.asset_registry import AssetRegistry
    from nexus.core.skill_registry import SkillRegistry

    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    plan = replace(task_plan(task), steps=task.steps[:1], goal=[])
    with pytest.raises(ValueError, match="goal"):
        SkillRegistry().validate_plan(plan, scene, AssetRegistry(), ["manipulation"], task=task)


@pytest.mark.parametrize("instruction", ["不要启动清洗机", "请用移液枪移液", "start the centrifuge"])
def test_reject_conflicting_battery_instruction(instruction):
    with pytest.raises(ValueError):
        NLCompiler().compile("battery_xs205_weigh", instruction)


def test_guide_example_end_to_end(tmp_path):
    """Run the guide's code blocks with an isolated library and skill provider."""
    import re
    import shutil
    from pathlib import Path

    text = Path("docs/USER_GUIDE.md").read_text()
    cube, block, scene, task, _ = re.findall(r"```yaml\n(.*?)```", text, re.S)
    source = tmp_path / "green_cube"
    source.mkdir()
    (source / "asset.yaml").write_text(cube)
    (tmp_path / "my_skills.py").write_text(re.search(r"```python\n(.*?)```", text, re.S)[1])
    job = tmp_path / "task.yaml"
    job.write_text(task)
    recipe = tmp_path / "my_stack.yaml"
    recipe.write_text(scene)
    library = tmp_path / "library"
    shutil.copytree("library/assets", library / "assets")
    prefix = ["--library", library, "--extensions", tmp_path]
    cli(*prefix, "asset", "register", source)
    cli(*prefix, "scene", "save", recipe)
    result = cli(*prefix, "run", "--task", job, "--seed", "7", "--output", tmp_path / "run",
                 "--width", "80", "--height", "60")
    assert json.loads(result.stdout)["accepted"] is True
    (tmp_path / "asset.yaml").write_text(block)
    (tmp_path / "block.xml").write_text(re.search(r"```xml\n(.*?)```", text, re.S)[1])
    assert json.loads(cli(*prefix, "asset", "validate", tmp_path).stdout)["settled"]


def test_accepted_plan_is_not_overwritten(tmp_path):
    (tmp_path / "dataset").mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text('{"preserve":true}')
    result = cli("run", "--task", "stack_red_on_blue", "--plan-only", "--output", tmp_path, check=False)
    assert result.returncode != 0 and json.loads(plan.read_text()) == {"preserve": True}


def test_validate_scene_without_publishing(tmp_path):
    report = json.loads(cli("scene", "validate", "franka_tabletop_cubes", "--seed", "42").stdout)
    assert all(report["gates"].values())
    source = tmp_path / "partial.yaml"
    partial = asdict(SceneRegistry().get("franka_tabletop_cubes"))
    partial["steps"] = [{"skill": "retreat"}]
    source.write_text(yaml.safe_dump(partial))
    assert cli("scene", "validate", source, check=False).returncode != 0
