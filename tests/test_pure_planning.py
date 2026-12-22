"""Offline planning on physical stages, independent of saved recipes."""
from dataclasses import asdict, replace
import json

import pytest
import yaml

from nexus.core.contracts import SceneSpec
from nexus.scenes.scene_registry import SceneRegistry
from nexus.planning.nl_compiler import NLCompiler


@pytest.fixture(scope="module")
def planner():
    return NLCompiler()


def test_physical_stage_round_trip_and_unambiguous_discovery(tmp_path):
    scenes = SceneRegistry(tmp_path)
    scenes.save(dict(id="desk", robot="franka_panda", objects=["blue_cube", "red_cube"]))
    scenes.save(dict(id="desk_big", robot="franka_panda", objects=["blue_cube", "red_cube"],
                     cameras=["workcell"]))
    doc = yaml.safe_load((tmp_path / "desk_big/scene.yaml").read_text())
    assert not doc.keys() & {"goal", "plugin", "steps"}
    planner = NLCompiler(scenes=SceneRegistry(tmp_path))
    scene = planner.resolve_scene("请调用desk_big场景，把蓝块叠到红块上")
    assert scene.id == "desk_big" and scene.cameras == ["workcell"]
    with pytest.raises(ValueError):
        planner.resolve_scene("stack blue on red using desk_big or desk")


@pytest.mark.parametrize(("text", "obj", "target", "skill"), [
    ("把蓝色方块叠在红色方块上", "blue_cube", "red_cube", "place_on"),
    ("stack red on blue", "red_cube", "blue_cube", "place_on"),
    ("in desk, stack blue on red", "blue_cube", "red_cube", "place_on"),
    ("put the phone into the phone box", "phone", "phone_box", "place_in"),
    ("place the blue_cube on the phone_box", "blue_cube", "phone_box", "place_on"),
])
def test_panda_roles_and_relation_are_read_from_instruction(planner, text, obj, target, skill):
    scene = SceneSpec("desk", "franka_panda", objects=["phone_box", "phone", "red_cube", "blue_cube"])
    plan = planner.compile(scene, text)
    assert plan.goal == [f"{skill.removeprefix('place_')}:{obj}:{target}"]
    assert plan.steps == [
        {"skill": "grasp", "object": obj},
        {"skill": "lift", "object": obj},
        {"skill": skill, "object": obj, "target": target},
        {"skill": "retreat"},
    ]
    assert not {"steps", "goal", "params", "plugin"} & asdict(scene).keys()


@pytest.mark.parametrize(("text", "obj"), [
    ("请调用 workbench 场景，用灵巧手 O6 把第一片隔膜夹起来放进电池外壳里面", "separator"),
    ("place white_disc inside the coin-cell case", "separator"),
    ("pick the graphite layer and put it in case_shell", "graphite_layer"),
    ("把锌片放入底壳", "zinc_sheet"),
])
def test_wafer_names_resolve_against_available_parts(planner, text, obj):
    scene = SceneSpec("workbench", "g2_o6", objects=["case_shell", "zinc_sheet", "separator", "graphite_layer"])
    plan = planner.compile(scene, text)
    assert plan.steps == [dict(skill="o6_precision_pinch_place", object=obj,
                               target="case_shell", hand="right")]


def test_same_objects_different_capabilities(planner):
    stage = SceneSpec("bench", "g2crsb_o6_v2", objects=["red_cube", "blue_cube"])
    plan = planner.compile(stage, "use the left hand to stack the red cube on the blue cube")
    assert plan.steps == [dict(skill="o6_precision_pinch_place", object="red_cube",
                               target="blue_cube", hand="left")]
    with pytest.raises(ValueError):
        planner.compile(replace(stage, robot="franka_panda"), "用 O6 把红色方块叠在蓝色方块上")
    with pytest.raises(ValueError):
        planner.compile(replace(stage, robot="linkerhand_o6_right"), "stack red on blue")


CLEANER = SceneSpec("lab", "g2_o6", objects=["cleaning_part"], instruments=["scientz_cleaner"])
LOAD = dict(skill="o6_precision_pinch_place", object="cleaning_part", target="uc_basket", hand="right")
TWIST = dict(skill="o6_finger_twist_and_press", target="uc_cap_right", hand="right", action="twist_ccw", value=1)


@pytest.mark.parametrize(("text", "steps"), [
    ("把清洗练习件放进超声清洗仪网篮并拧动定时旋钮", [LOAD, TWIST]),
    ("load cleaning_part into scientz_cleaner", [LOAD]),
    ("load the cleaning part into the ultrasonic cleaner basket and turn the timer knob", [LOAD, TWIST]),
    ("把清洗练习件放进清洗仪网篮，然后拧旋钮", [LOAD, TWIST]),
    ("put cleaning_part in uc_basket and turn uc_cap_right", [LOAD, TWIST]),
    ("twist the timer dial clockwise twice", [{**TWIST, "action": "twist_cw", "value": 2}]),
    ("turn the dial 2 minutes clockwise, then turn it 1 minute counterclockwise",
     [{**TWIST, "action": "twist_cw", "value": 2}, TWIST]),
    ("拧动定时旋钮，按下确认并按下启动", [
        TWIST,
        dict(skill="o6_finger_twist_and_press", target="uc_cap_right", hand="right", action="press_confirm"),
        dict(skill="o6_finger_twist_and_press", target="uc_cap_right", hand="right", action="press_start"),
    ]),
    ("先按下定时旋钮确认，再将清洗练习件放入网篮", [
        dict(skill="o6_finger_twist_and_press", target="uc_cap_right", hand="right", action="press_confirm"),
        LOAD,
    ]),
])
def test_only_requested_actions_in_requested_order(planner, text, steps):
    assert planner.compile(CLEANER, text).steps == steps


@pytest.mark.parametrize("text", [
    "", "不要把清洗练习件放入网篮", "do not turn the dial", "don't press the dial",
    "把清洗练习件放进网篮但不要拧旋钮", "把隔膜放到网篮里", "把清洗练习件放进电池壳",
    "put cleaning_part in cleaning_part", "turn the centrifuge", "turn dial 0 turns",
    "把清洗练习件放入网篮并离心", "load cleaning_part into the basket and turn the valve",
    "put cleaning_part next to the basket", "把练习件放到网篮旁边",
])
def test_refuses_negation_missing_assets_and_unsupported_tasks(planner, text):
    with pytest.raises(ValueError):
        planner.compile(CLEANER, text)


def test_rejects_missing_instrument_and_incompatible_gripper(planner):
    for scene in (replace(CLEANER, instruments=[]), replace(CLEANER, robot="franka_panda")):
        with pytest.raises(ValueError):
            planner.compile(scene, "turn the cleaner dial")
        with pytest.raises(ValueError):
            planner.compile(scene, "put cleaning_part in the cleaner basket")


def test_pure_prompt_does_not_invent_default_recipe(planner):
    catalog = json.loads(planner.prompt(CLEANER).split("\n", 1)[1])
    assert "default_plan" not in catalog
    assert "o6_precision_pinch_place" in {item["name"] for item in catalog["skills"]}


def test_dynamic_stack_still_needs_placement(planner):
    scene = SceneSpec("desk", "franka_panda", objects=["red_cube", "blue_cube"])
    plan = planner.compile(scene, "stack blue on red")
    with pytest.raises(ValueError):
        planner.skills.validate_plan(replace(plan, steps=plan.steps[:2]), scene, planner.assets, ["manipulation"])


def test_control_targets_follow_the_instrument(planner):
    press = replace(CLEANER, instruments=["msk110_crimper"])
    assert planner.compile(press, "turn the release valve").steps == [{**TWIST, "target": "press_valve", "action": "twist_cw"}]
    custom = replace(CLEANER, instruments=[], layout={"targets": {"test_knob": {}}})
    with pytest.raises(ValueError):
        planner.compile(custom, "turn test_knob")
    dial = planner.compile(CLEANER, "turn the dial")
    with pytest.raises(ValueError):
        planner.skills.validate_plan(dial, press, planner.assets, ("dexterous_o6", "manipulation"))


def test_rejects_extra_unsupported_operations(planner):
    with pytest.raises(ValueError):
        planner.compile(CLEANER, "把清洗练习件放进网篮然后再把它放进电池壳")
    with pytest.raises(ValueError):
        planner.compile(replace(CLEANER, instruments=["msk110_crimper"]), "press the release valve")


@pytest.mark.parametrize(("request_text", "obj"), [
    ("用灵巧手 O6 拿镊子把第一片隔膜夹起来放进电池外壳里面，然后把镊子放回支架", "separator"),
    ("place the separator inside the case", "separator"),
    ("use tweezers to place the graphite layer into case_shell and put the tweezers back", "graphite_layer"),
    ("把锌片放入底壳", "zinc_sheet"),
    ("insert spring_washer into the shell", "spring_washer"),
    ("use the tweezer to transfer the separator into the case", "separator"),
])
def test_tweezer_transfer_on_equipped_stage(planner, request_text, obj):
    scene = SceneSpec("bench", "linkerhand_o6_arm", objects=["case_shell", "separator", "zinc_sheet",
                      "spring_washer", "graphite_layer"], instruments=["blab_tweezers"])
    assert planner.compile(scene, request_text).steps == [
        dict(skill="o6_tweezer_grasp_park", hand="right", mode="pickup"),
        dict(skill="o6_tweezer_micro_manipulate", object=obj, target="case_shell",
             hand="right", operation="place"),
        dict(skill="o6_tweezer_grasp_park", hand="right", mode="park"),
    ]


def test_tweezers_require_available_tool_and_one_transfer(planner):
    scene = SceneSpec("bench", "linkerhand_o6_arm", objects=["case_shell", "separator"])
    with pytest.raises(ValueError):
        planner.compile(scene, "use tweezers to put the separator in the shell")
    equipped = replace(scene, instruments=["blab_tweezers"])
    with pytest.raises(ValueError):
        planner.compile(equipped, "用镊子把隔膜放进底壳，再把底壳放在桌上")


@pytest.mark.parametrize("request_text", [
    "用镊子把隔膜放进底壳，然后放回支架",
    "use tweezers to place separator in case_shell, then put them back on the stand",
    "place separator in the case and put the tweezers on the stand",
])
def test_tool_return_is_not_a_second_placement(planner, request_text):
    scene = planner.scenes.get("o6_coin_cell_stage")
    assert planner.compile(scene, request_text).steps == planner.compile(scene, "place separator in case_shell").steps


def test_explicit_tweezers_require_resolvable_tool_and_destination(planner):
    scene = planner.scenes.get("o6_coin_cell_stage")
    with pytest.raises(ValueError):
        planner.compile(replace(scene, instruments=[]), "用tweezer把隔膜放进底壳")
    with pytest.raises(ValueError):
        planner.compile(scene, "use tweezers to place separator on the table")
