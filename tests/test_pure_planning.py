"""Offline tests at the LLM, catalog and symbolic planning boundaries."""
from dataclasses import asdict, replace
from io import BytesIO
import json
from urllib.error import URLError
import urllib.request

import pytest

from nexus.assets.asset_registry import AssetRegistry
from nexus.assets.resolver import resolve_task
from nexus.core.contracts import SceneSpec, SkillPlan, TaskSpec
from nexus.core.errors import MissingAssetError, PlanningError, ValidationError
from nexus.core.skill_registry import SkillRegistry
from nexus.planning.llm import FakeLLM, QwenClient
from nexus.planning.planner import plan_task
from nexus.planning.task_parser import parse_task
from nexus.planning.validator import validate_plan
from nexus.scenes.composer import compose_scene
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


@pytest.fixture(scope="module")
def assets():
    return AssetRegistry()


def test_qwen_request_and_response(monkeypatch):
    messages = [{"role": "user", "content": "测试"}]
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sample-key")
    monkeypatch.setenv("NEXUS_LLM_MODEL", "test-model")
    monkeypatch.setenv("NEXUS_LLM_BASE_URL", "https://example.test/v1/")

    def respond(request, timeout):
        assert request.full_url == "https://example.test/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer sample-key"
        body = json.loads(request.data)
        assert body["model"] == "test-model" and body["messages"] == messages
        assert body["response_format"] == {"type": "json_object"}
        return BytesIO(json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    assert QwenClient().complete_json(messages) == {"ok": True}


@pytest.mark.parametrize("body", [None, b"bad json", b'{"choices": []}',
                                  b'{"choices":[{"message":{"content":"bad"}}]}',
                                  b'{"choices":[{"message":{"content":"[]"}}]}'])
def test_qwen_request_and_json_errors_are_explicit(monkeypatch, body):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sample-key")

    def respond(request, timeout):
        if body is None:
            raise URLError("offline")
        return BytesIO(body)

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    with pytest.raises(PlanningError, match="offline" if body is None else "JSON"):
        QwenClient().complete_json([])


ORDER = dict(id="transfer", robot="franka_panda", scene=None,
             entities=[dict(mention="练习件", asset="cleaning_part", kind="object"),
                       dict(mention="清洗仪", asset="scientz_cleaner", kind="instrument")],
             goal=["in:cleaning_part:uc_basket"], checks=["cleaner_ran_full_timer"],
             params={"timer_minutes": 1, "object": "cleaning_part"})


def test_parse_uses_full_catalog_and_resolves_by_kind(assets):
    llm = FakeLLM([ORDER])
    parsed = parse_task("把练习件放入清洗仪", assets, llm)
    prompt, user = llm.calls[0]
    assert user == {"role": "user", "content": "把练习件放入清洗仪"}
    assert prompt["role"] == "system"
    catalog = json.loads(prompt["content"].splitlines()[-1])
    entries = {a["id"]: a for a in catalog["assets"]}
    for asset in assets.list():
        entry = entries[asset.id]
        assert (entry["description"], entry["kind"], entry["tags"], entry["attributes"]) == (
            asset.description, asset.kind, list(asset.tags), asset.attributes)
    assert {r["id"]: r["capabilities"] for r in catalog["robots"]} == {
        r.id: list(r.capabilities) for r in assets.list("robot")}
    task = resolve_task(parsed, assets)
    assert task.instruction == user["content"] and task.goal == ORDER["goal"]
    assert task.params == ORDER["params"] and task.checks == ORDER["checks"]
    assert task.objects == ["cleaning_part"] and task.instruments == ["scientz_cleaner"]


@pytest.mark.parametrize("reply", [
    {}, [], {**ORDER, "steps": []}, {**ORDER, "scene": 3}, {**ORDER, "params": []},
    {**ORDER, "id": "../unsafe"}, {**ORDER, "goal": "done"}, {**ORDER, "checks": [3]},
    {**ORDER, "entities": {}}, {**ORDER, "entities": [None]},
    {**ORDER, "entities": [dict(mention="a", kind="object")]},
    {**ORDER, "entities": [dict(mention="", asset=None, kind="instrument")]},
    {**ORDER, "entities": [dict(mention="a", asset=2, kind="object")]},
    {**ORDER, "entities": [dict(mention="a", asset=None, kind="robot")]},
])
def test_malformed_task_response_is_a_planning_error(assets, reply):
    with pytest.raises(PlanningError):
        parse_task("transfer", assets, FakeLLM([reply]))


def test_missing_entities_are_reported_together(assets):
    entities = [dict(mention="a", kind="object", asset=None),
                dict(mention="b", kind="instrument", asset="not_registered")]
    parsed = parse_task("transfer", assets, FakeLLM([{**ORDER, "entities": entities}]))
    with pytest.raises(MissingAssetError) as exc:
        resolve_task(parsed, assets)
    assert exc.value.missing == ["a (object)", "b (instrument)"]


def test_resolver_checks_robot_and_entity_kinds(assets):
    parsed = parse_task("transfer", assets, FakeLLM([ORDER]))
    with pytest.raises(MissingAssetError, match="unknown_robot"):
        resolve_task(replace(parsed, robot="unknown_robot"), assets)
    with pytest.raises(ValidationError, match="robot"):
        resolve_task(replace(parsed, robot="red_cube"), assets)
    with pytest.raises(ValidationError, match="instrument"):
        resolve_task(replace(parsed, entities=[replace(parsed.entities[0], kind="instrument")]), assets)


def test_scene_reuse_prefers_fewest_extras_by_asset_id(tmp_path, assets):
    scenes = SceneRegistry(tmp_path)
    desk = scenes.save(SceneSpec("desk", "franka_panda", objects=["red_cube", "blue_cube"]))
    scenes.save(replace(desk, id="larger", instruments=["scientz_cleaner", "msk110_crimper"]))
    named = scenes.save(replace(desk, id="named", instruments=["scientz_cleaner"],
                                objects=[{"asset": "red_cube", "name": "base"}, "blue_cube"]))
    scenes.save(replace(named, id="other", robot="linkerhand_o6_arm"))
    task = TaskSpec("order", "transfer", desk.robot, objects=["red_cube", "blue_cube"],
                    instruments=["scientz_cleaner"])
    assert compose_scene(task, assets, scenes) == (named, True)
    assert compose_scene(replace(task, scene="larger"), assets, scenes) == (scenes.get("larger"), True)
    assert compose_scene(replace(task, instruments=[]), assets, scenes) == (desk, True)
    assert not {"steps", "goal", "params", "plugin"} & asdict(named).keys()


def test_new_scene_intersects_workspace_and_places_instruments(tmp_path):
    for asset in [
        dict(id="arm", kind="robot", workspace={"region_xy": [[.3, 3], [-2, .15]]}),
        dict(id="part", kind="object", footprint={"radius": .025}),
        dict(id="station", kind="instrument", placement={"pos": [.4, -.1, .02]}),
        dict(id="tray", kind="instrument"),
    ]:
        folder = tmp_path / asset["id"]
        folder.mkdir()
        (folder / "asset.yaml").write_text(json.dumps(asset))
    assets = AssetRegistry(tmp_path)
    scenes = SceneRegistry(tmp_path)
    task = TaskSpec("order", "transfer", "arm", objects=["part"], instruments=["station", "tray"])
    scene, reused = compose_scene(task, assets, scenes)
    assert not reused and not scenes.list()
    assert scene.layout["mode"] == "random_region"
    assert scene.layout["region_xy"] == [[.3, 1.], [-.5, .15]]
    assert scene.layout["min_clearance_m"] == .05
    assert scene.layout["positions"]["station"] == [.4, -.1, .02]
    x, y = scene.layout["positions"]["tray"]
    assert x in (.3, 1.) or y in (-.5, .15)
    assert [e.asset for e in scene.instruments] == ["station", "tray"]
    scenes.save(scene)
    assert compose_scene(task, assets, SceneRegistry(tmp_path)) == (scene, True)


@pytest.mark.parametrize(("steps", "detail"), [
    ([dict(skill="unknown")], "unknown"),
    ([dict(skill="pick", object="blue_cube", height=True)], "height"),
    ([dict(skill="pick", object="absent")], "absent"),
    ([dict(skill="retreat", typo=1)], "typo"),
    ([dict(skill="pick")], "object"),
    ([dict(skill="place_on", object="blue_cube", target="red_cube")], "held:blue_cube"),
    ([dict(skill="pick", object="blue_cube")], "on:blue_cube:red_cube"),
    ([dict(skill="o6_finger_twist_and_press")], "dexterous_o6"),
])
def test_validation_explains_invalid_calls_and_checks_task_goal(assets, steps, detail):
    task = TaskRegistry().get("stack_blue_on_red")
    scene = SceneRegistry().get(task.scene)
    plan = SkillPlan(task.id, steps, "llm")
    with pytest.raises(ValidationError, match=detail):
        validate_plan(plan, scene, assets, SkillRegistry(), assets.get(task.robot).capabilities, task)


def test_planner_filters_catalog_and_exposes_addresses(assets):
    task = TaskRegistry().get("franka_ultrasonic_clean")
    scene = SceneRegistry().get(task.scene)
    llm = FakeLLM([{"steps": task.steps}])
    plan = plan_task(task, scene, assets, SkillRegistry(), llm)
    assert plan.goal == task.goal and plan.params == task.params and plan.instruction == task.instruction
    prompt = json.loads(llm.calls[0][0]["content"].splitlines()[-1])
    assert prompt["task"] == asdict(task)
    assert "scientz_cleaner.uc_cap_right" in prompt["addresses"]["control"]
    assert "uc_basket" in prompt["addresses"]["site"]
    assert "table" in prompt["addresses"]["target"]
    allowed = {s["name"] for s in prompt["skills"]}
    assert "place_in" in allowed and "o6_precision_pinch_place" not in allowed


@pytest.mark.parametrize("bad", [{}, {"steps": 42}, {"steps": [{}]}, {"steps": [{"skill": "unknown"}]}])
def test_bad_plan_json_and_unknown_skills_can_be_corrected(assets, bad):
    task = TaskRegistry().get("stack_red_on_blue")
    llm = FakeLLM([bad, {"steps": task.steps}])
    plan = plan_task(task, SceneRegistry().get(task.scene), assets, SkillRegistry(), llm)
    assert plan.attempts == 2 and plan.steps == task.steps


def test_unregistered_robot_and_entities_reported_together(assets):
    missing = dict(mention="未知物体", kind="object", asset=None)
    reply = {**ORDER, "robot": "unknown_robot", "entities": [missing]}
    with pytest.raises(MissingAssetError) as exc:
        resolve_task(parse_task("transfer", assets, FakeLLM([reply])), assets)
    assert exc.value.missing == ["unknown_robot", "未知物体 (object)"]


def test_planning_binds_catalog_goals_and_parameters_to_scene_names(assets):
    template = TaskRegistry().get("franka_ultrasonic_clean")
    task = replace(template, scene=None, objects=["cleaning_block_36mm"], instruments=["scientz_cleaner"],
                   goal=["in:cleaning_block_36mm:uc_basket"], steps=[],
                   params={"object": "cleaning_block_36mm", "timer_minutes": 1})
    scene, reused = compose_scene(task, assets, SceneRegistry())
    assert reused and scene.id == template.scene
    skills = SkillRegistry()
    llm = FakeLLM([{"steps": template.steps}])
    plan = plan_task(task, scene, assets, skills, llm, max_attempts=1)
    assert plan.goal == template.goal and plan.params == template.params
    assert validate_plan(plan, scene, assets, skills, assets.get(task.robot).capabilities, task)


def test_reacquiring_a_placed_object_undoes_the_goal(assets):
    task = TaskRegistry().get("stack_blue_on_red")
    scene = SceneRegistry().get(task.scene)
    llm = FakeLLM([{"steps": task.steps + [task.steps[0]]}, {"steps": task.steps}])
    plan = plan_task(task, scene, assets, SkillRegistry(), llm)
    assert plan.attempts == 2 and "on:blue_cube:red_cube" in llm.calls[1][-1]["content"]


@pytest.mark.parametrize(("target", "steps"), [
    ("red_cube", [dict(skill="pick", object="blue_cube"),
                  dict(skill="place_in", object="blue_cube", target="red_cube")]),
    ("msk110_crimper", [dict(skill="press_cleaner_start", target="msk110_crimper")]),
])
def test_reject_targets_without_required_properties(assets, target, steps):
    scene = SceneSpec("bench", "franka_panda", objects=["red_cube", "blue_cube"],
                      instruments=["msk110_crimper"])
    plan = SkillPlan("order", steps, "llm")
    with pytest.raises(ValidationError, match=target):
        validate_plan(plan, scene, assets, SkillRegistry(), assets.get(scene.robot).capabilities)


def test_missing_check_parameters_fail_before_execution(assets):
    task = replace(TaskRegistry().get("franka_ultrasonic_clean"), params={"timer_minutes": 1})
    scene = SceneRegistry().get(task.scene)
    with pytest.raises(ValidationError, match="cleaner_ran_full_timer.*object"):
        validate_plan(SkillPlan(task.id, task.steps, "llm"), scene, assets, SkillRegistry(),
                      assets.get(task.robot).capabilities, task)


@pytest.mark.parametrize("instruments", [
    pytest.param(["blab_tweezers"], marks=pytest.mark.assets("battery-lab-full")),
    pytest.param(["scientz_cleaner", "msk110_crimper"], marks=pytest.mark.assets("battery-lab")),
])
def test_synthesized_instruments_pass_admission(tmp_path, assets, instruments):
    from nexus.scenes.compiler import SceneCompiler

    task = TaskSpec("bench", "prepare the instruments", "franka_panda", instruments=instruments)
    scene, reused = compose_scene(task, assets, SceneRegistry(tmp_path))
    assert not reused
    _, meta = SceneCompiler(assets).compile(scene, tmp_path)
    assert all(meta["gates"].values())
