"""Library and execution boundaries for third-party tasks and named assets."""
from dataclasses import fields, replace
import json

import pytest

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import AssetSpec, SceneEntity, SceneSpec, SkillPlan, SkillSpec, TaskSpec
from nexus.core.errors import MissingAssetError, RegistryError, ValidationError
from nexus.core.registry import Registry, register_check, register_skill
from nexus.core.skill_registry import BaseSkill, SkillRegistry
from nexus.planning.task_plan import task_plan
from nexus.runtime.acceptance import verify_episode
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry


def test_named_assets_and_pure_stage_round_trip(tmp_path):
    scene = SceneSpec("sample", "franka_panda", objects=["red_cube", {"asset": "red_cube", "name": "twin"}])
    assert scene.objects == [SceneEntity("red_cube", "red_cube"), SceneEntity("red_cube", "twin")]
    assert {f.name for f in fields(SceneSpec)} == {
        "id", "robot", "description", "table", "objects", "instruments", "layout", "cameras"}
    SceneRegistry(tmp_path).save(scene)
    assert SceneRegistry(tmp_path).get(scene.id) == scene
    with pytest.raises(ValidationError, match="Duplicate"):
        replace(scene, instruments=[{"asset": "an_instrument", "name": "twin"}])
    with pytest.raises(MissingAssetError) as error:
        AssetRegistry(tmp_path).get("missing")
    assert error.value.missing == ["missing"]


@pytest.mark.parametrize("key", ["goal", "steps", "plugin", "params", "placement"])
def test_recipe_fields_are_rejected_even_when_empty(key):
    with pytest.raises(ValidationError, match=key):
        SceneRegistry.create_from_spec({"id": "bench", "robot": "bot", key: {}})


@pytest.mark.parametrize("override", [
    {"controls": []}, {"tags": "block"}, {"state_names": ["a", "a"]},
    {"sites": {"point": 12}}, {"sites": {"point": {"offset": [0, 1]}}},
    {"sites": {"point": {"body": ""}}}, {"sites": {"point": {"xyz_typo": [0, 0, 0]}}},
    {"controls": {"dial": {"site": "knob", "joints": "joint"}}}, {"device": "a/b"}, {"workspace": "all"},
])
def test_asset_schema_checked_at_construction(override):
    with pytest.raises(ValidationError):
        AssetSpec("sample", "object", **override)


def test_registry_rejects_duplicates_and_unknown_keys():
    registry = Registry[int]("sample")
    assert registry.register("one")(1) == 1
    with pytest.raises(RegistryError, match="one"):
        registry.register("one")(2)
    assert registry.get("one") == 1
    with pytest.raises(RegistryError, match="missing"):
        registry.get("missing")


def test_ambiguous_controls_require_an_instance():
    stage = SceneRegistry().get("o6_cleaner_stage")
    instruments = [dict(asset="scientz_cleaner", name=n) for n in ("first", "second")]
    stage = replace(stage, instruments=instruments)
    assets = AssetRegistry()
    skills = SkillRegistry()
    args = (stage, assets, assets.get(stage.robot).capabilities)
    call = dict(skill="o6_finger_twist_and_press", target="uc_cap_right",
                hand="right", action="press_confirm")
    with pytest.raises(ValidationError, match="uc_cap_right"):
        skills.validate_plan(SkillPlan("sample", [call], "task"), *args)
    assert skills.validate_plan(SkillPlan("sample", [dict(call, target="second.uc_cap_right")], "task"), *args)


def test_other_task_cannot_override_goal_or_robot(tmp_path):
    task = TaskRegistry().get("stack_blue_on_red")
    scene = SceneRegistry().get(task.scene)
    assets = AssetRegistry()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"steps": TaskRegistry().get("stack_red_on_blue").steps}))
    plan = task_plan(task, path)
    for wrong in (task, replace(task, robot="different"), replace(task, scene="different")):
        with pytest.raises(ValidationError):
            SkillRegistry().validate_plan(plan, scene, assets, ["manipulation"], task=wrong)


def test_extra_checks_and_goal_reverification_are_independent():
    @register_skill
    class Measure(BaseSkill):
        spec = SkillSpec("test_measure", "Read the meter.", {"id": {}}, effects=("read:{id}",))

        def execute(self, ctx, **params):
            ctx.robot.wait(.1)

        def verify(self, evidence, *, id):
            return all(f[id] for f in evidence.frames + evidence.settled)

    @register_check("test_meter_limit")
    def below_limit(evidence, task):
        return max(f["value"] for f in evidence.frames) < task.params["limit"]

    task = TaskSpec("read_meter", "Read the second meter", "bot", goal=["read:b"],
                    checks=["test_meter_limit"], params={"limit": 3},
                    steps=[{"skill": "test_measure", "id": name} for name in ("a", "b")])
    frames = [dict(time=i/50, a=i < 5, b=i >= 5, value=2) for i in range(25)]

    def verify():
        return verify_episode(task, task_plan(task), frames, {}, [(0, 5), (5, 10)], SkillRegistry())

    assert verify().accepted
    frames[17]["b"] = False
    report = verify()
    assert not report.accepted and report.checks["2_test_measure"] and not report.checks["goal:read:b"]
    frames[17]["b"] = True
    frames[5]["value"] = 3
    report = verify()
    assert not report.accepted and not report.checks["test_meter_limit"] and report.checks["goal:read:b"]
    frames[5]["value"] = 1
    frames[22]["time"] = frames[21]["time"]
    assert not verify().checks["sync"]


@pytest.mark.parametrize(("name", "index", "change"), [
    ("o6_ultrasonic_clean", 1, {"value": .25}),
    ("o6_ultrasonic_clean", 1, {"value": 0}),
    ("o6_ultrasonic_clean", 1, {"value": -1}),
    ("o6_ultrasonic_clean", 0, {"hand": "left"}),
    ("o6_ultrasonic_clean", 0, {"target": "cleaning_part.grip_point"}),
    ("franka_ultrasonic_clean", 1, {"target": "uc_loading_site"}),
    ("franka_ultrasonic_clean", 1, {"target": "cleaning_part.grip_point"}),
])
def test_external_plan_cannot_substitute_unavailable_actions(tmp_path, name, index, change):
    assets = AssetRegistry()
    task = TaskRegistry().get(name)
    scene = SceneRegistry().get(task.scene)
    steps = [dict(call) for call in task.steps]
    steps[index].update(change)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"steps": steps}))
    if "target" in change:
        task = replace(task, goal=[])
    with pytest.raises(ValidationError):
        SkillRegistry().validate_plan(task_plan(task, path), scene, assets,
                                      assets.get(task.robot).capabilities, task=task)


def test_noop_skill_cannot_establish_physical_goal_by_default():
    @register_skill
    class NoOp(BaseSkill):
        spec = SkillSpec("test_noop", "Wait without measuring.", effects=("complete",))

        def execute(self, ctx):
            ctx.robot.wait(.5)

    plan = SkillPlan("demo", [{"skill": "test_noop"}], "task", goal=["complete"])
    frames = [{"time": i / 50} for i in range(25)]
    with pytest.raises(ValidationError, match="test_noop.*verify"):
        verify_episode(None, plan, frames, {}, [(0, 10)], SkillRegistry())


def test_runner_steps_each_attached_device_once_per_physics_tick(tmp_path):
    import shutil

    import numpy as np

    from nexus.core.registry import register_device
    from nexus.runtime.runner import EpisodeRunner
    from nexus.scenes.compiler import SceneCompiler

    ticks = {}

    @register_device("test_counter")
    class Counter:
        def __init__(self, model, data, name, info, params):
            self.times = ticks[name] = []

        def step(self, model, data, t):
            assert t == data.time
            self.times.append(t)

        def observe(self):
            return {"count": len(self.times)}

    library = tmp_path / "assets"
    robot = AssetRegistry().get("franka_panda")
    shutil.copytree(robot.source_dir, library / robot.id)
    instrument = library / "meter"
    instrument.mkdir()
    (instrument / "asset.yaml").write_text("""
id: meter
kind: instrument
device: test_counter
geometry: {type: primitive, size: [0.01, 0.01, 0.01], mass: 0.01}
""")
    scene = SceneSpec("counters", robot.id, instruments=[dict(asset="meter", name=x) for x in ("a", "b")],
                      layout={"positions": {"a": [.4, .32, .01], "b": [.4, -.32, .01]}})
    plan = SkillPlan("motion", [{"skill": "retreat"}], "task")
    output = tmp_path / "episode"
    result = EpisodeRunner(SceneCompiler(AssetRegistry(library))).run(scene, plan, output)
    assert result.acceptance.accepted
    assert set(ticks) == {"a", "b"}
    count = len(np.load(output / "controls.npy"))
    for name, times in ticks.items():
        np.testing.assert_allclose(times, np.arange(1, count + 1) * .002, rtol=0, atol=1e-12)
        for i, frame in enumerate(result.frames, 1):
            assert frame["devices"][name]["count"] == i * 10
