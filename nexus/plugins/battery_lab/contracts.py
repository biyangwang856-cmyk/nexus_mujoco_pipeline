"""Translate flat V2 skill plans to the calibrated G2 station work orders."""
from __future__ import annotations

from copy import deepcopy
import re

from nexus import enable_legacy_imports
from nexus.core.contracts import SceneSpec, SkillPlan

enable_legacy_imports()
from lab_contracts import (DEFAULT_PARTS, LAB_STEPS, PART_TERMS, PIPETTE_REST,
                           check_lab_instruction, crimp_steps)
from task_plan import ROBOT, SKILLS, require, validate


# Ordering is significant: the shared controller travels between these docks.
STATIONS = {
    "ultrasonic_clean": ("scientz_cleaner", ("cleaning_part",), ("timer_minutes",)),
    "xs205_weigh": ("xs205_balance", ("weighing_part",), ()),
    "pipette_transfer": ("crystalgen_pipette", ("pipette_tip",), ("volume_ul",)),
    "centrifuge_tube": ("hermle_z32hk", ("sample_tube",), ("tube_slot", "cycle_program")),
    "assemble_crimp_cell": ("msk110_crimper", DEFAULT_PARTS, ("parts_order",)),
}
SHARED = "shared_bench"
_STATION_TERMS = {
    "ultrasonic_clean": r"清洗|超声|ultrasonic|cleaner|scientz",
    "xs205_weigh": r"天平|称重|称量|xs205|balance|weigh",
    "pipette_transfer": r"移液|吸头|枪头|pipett|crystalgen",
    "centrifuge_tube": r"离心|转子|centrifug|hermle|z\s*32\s*hk",
    "assemble_crimp_cell": r"封口|压合|crimp|msk[- ]?110",
}
_PARK = re.compile(r"放回移液枪|移液枪放回|(?:park|return) (?:the )?pipette", re.I)
_NUMBER = r"(?<![.\d])([-+]?\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
_DIGITS = {value: index for index, value in enumerate("零一二三四五六七八九")} | {"两": 2}


def _number(token: str):
    if token in _DIGITS:
        return _DIGITS[token]
    if token == "一百":
        return 100
    if "十" in token:
        tens, _, units = token.partition("十")
        if (not tens or tens in _DIGITS) and (not units or units in _DIGITS):
            return _DIGITS.get(tens, 1) * 10 + _DIGITS.get(units, 0)
        raise ValueError(f"Invalid quantity: {token}")
    return float(token) if "." in token else int(token)


def _requested(instruction: str) -> dict:
    values = {}
    for field, pattern in (
        ("timer_minutes", _NUMBER + r"\s*(?:分钟|min(?:ute)?s?(?![a-z]))"),
        ("volume_ul", _NUMBER + r"\s*(?:微升|[μµu]l(?![a-z])|microlit(?:er|re)s?)"),
        ("tube_slot", rf"{_NUMBER}\s*(?:号|个)?\s*(?:管位|孔位|槽位)|(?:管位|孔位|槽位|slot)\s*[:：#]?\s*{_NUMBER}"),
    ):
        found = {_number(next(x for x in m.groups() if x)) for m in re.finditer(pattern, instruction, re.I)}
        if len(found) > 1:
            raise ValueError(f"Conflicting requests for {field}")
        if found:
            values[field] = found.pop()
    programs = set(re.findall(r"DEMO-\d+", instruction.upper()))
    if len(programs) > 1:
        raise ValueError("Conflicting centrifuge programs")
    if programs:
        values["cycle_program"] = programs.pop()
    if re.search(r"工单|依次|顺序|in order|parts_order", instruction, re.I):
        text = instruction.lower()
        hits = {part: min((text.index(alias) for alias in aliases if alias in text), default=-1)
                for part, aliases in PART_TERMS.items()}
        if all(index >= 0 for index in hits.values()):
            values["parts_order"] = sorted(hits, key=hits.get)
    return values


def _goals(scene: SceneSpec) -> tuple[str, ...]:
    require(scene.robot in (ROBOT, "g2crsb_o6", "g2crsb_o6_v2"), f"Battery workcells require {ROBOT} or g2crsb_o6_v2")
    require(scene.goal == SHARED or scene.goal in STATIONS, "Unknown battery work order")
    require(scene.placement.get("mode", "fixed") == "fixed", "G2 stations use calibrated fixed placement")
    goals = tuple(STATIONS) if scene.goal == SHARED else (scene.goal,)
    require(set(scene.instruments) == {STATIONS[g][0] for g in goals}, "Incorrect station instruments")
    require(set(scene.objects) == {obj for g in goals for obj in STATIONS[g][1]}, "Incorrect station objects")
    return goals


def _step(label: str) -> dict:
    skill, *args = label.split()
    fields = SKILLS[skill]
    roles = [key for key in fields if key != "arm"]
    step = {"skill": skill, **dict(zip(roles, args, strict=True))}
    if "arm" in fields:
        step["arm"] = "right"
    return step


def make_plan(scene: SceneSpec, instruction: str = "", **params) -> SkillPlan:
    """Resolve quantities from a local instruction and use the legacy skill ordering."""
    values = {**deepcopy(scene.params), **_requested(instruction), **params}
    steps = []
    for goal in _goals(scene):
        labels = LAB_STEPS[goal]
        if goal == "assemble_crimp_cell" and isinstance(values.get("parts_order"), list):
            labels = crimp_steps(values["parts_order"])
        if goal == "pipette_transfer" and (scene.goal == SHARED or _PARK.search(instruction)):
            labels = [*labels, *PIPETTE_REST]
        steps.extend(_step(label) for label in labels)
    plan = SkillPlan(scene.goal, deepcopy(scene.steps) or steps, values, instruction)
    validate_plan(plan, scene)
    return plan


def legacy_plans(plan: SkillPlan, scene: SceneSpec) -> list[dict]:
    """Validate each physical stage, preserving the full legacy plan schema."""
    goals = _goals(scene)
    require(not re.search(r"不要|禁止|不得|别把|\bnot\b|don't", plan.instruction, re.I),
            "Station recipes cannot omit or negate calibrated operations")
    for goal, pattern in _STATION_TERMS.items():
        if goal not in goals and re.search(pattern, plan.instruction, re.I):
            raise ValueError(f"Instruction refers to a different station: {goal}")
    require(plan.goal == scene.goal, "Plan and station goals differ")
    allowed = {key for goal in goals for key in STATIONS[goal][2]}
    require(isinstance(plan.params, dict) and set(plan.params) <= allowed, "Unexpected battery parameters")
    requested = _requested(plan.instruction)
    require(requested.keys() <= allowed, "Requested parameters do not belong to this station")
    if "cycle_program" in plan.params:
        require(plan.params["cycle_program"] == "DEMO-01", "Only DEMO-01 is registered")
    if "tube_slot" in plan.params:
        require(type(plan.params["tube_slot"]) is int, "Expected an integer tube_slot")

    stages, offset = [], 0
    for goal in goals:
        fields = {k: plan.params[k] for k in STATIONS[goal][2] if k in plan.params}
        count = len(LAB_STEPS[goal]) if scene.goal == SHARED else len(plan.steps)
        if scene.goal == SHARED and goal == "pipette_transfer":
            count += len(PIPETTE_REST)
        steps = plan.steps[offset:offset + count]
        require(len(steps) == count, "Incomplete stage in shared workflow")
        stage = validate(dict(supported=True, robot_id=scene.robot, count=1, repeat=False,
                              distinct_scenes=False, goal=goal, steps=steps, **fields), [goal])
        check_lab_instruction(stage, plan.instruction, require)
        for key in STATIONS[goal][2]:
            if key in requested:
                require(stage[key] == requested[key], f"Plan changed requested {key}")
        stages.append(stage)
        offset += count
    require(offset == len(plan.steps), "Unexpected extra workflow steps")
    return stages


def validate_plan(plan: SkillPlan, scene: SceneSpec) -> bool:
    legacy_plans(plan, scene)
    return True
