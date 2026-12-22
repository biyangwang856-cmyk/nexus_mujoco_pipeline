"""Plan contracts and parameter validation for the 15-stage G2/O6 coin-cell workflow."""
from __future__ import annotations

from copy import deepcopy
import re

from nexus.core.contracts import SceneSpec, SkillPlan

ROBOT = "g2_o6"
GOAL = "g2_o6_cell_cycle"
CLEANER_GOAL = "g2_o6_ultrasonic_clean"
REQUIRED_OBJECTS = frozenset({
    "o6_tweezers",
    "o6_coin_case",
    "o6_separator",
    "o6_metal_spacer",
    "o6_cell_cap",
    "o6_four_slot_jig",
})
REQUIRED_INSTRUMENTS = frozenset({"o6_msk110_press", "o6_pipette_r3"})
ALLOWED_PARAMS = frozenset({"dose_ul", "mode", "review", "source", "stop_after_stage"})
ALLOWED_MODES = frozenset({"replay", "import_recording"})

STAGE_SPECS = (
    ("o6_pick_tweezers", "阶段 1：右手取镊，左手初始持枪", {}),
    ("o6_align_wrist_slot", "阶段 2：旋腕对槽", {}),
    ("o6_seat_case", "阶段 3：底壳落座", {}),
    ("o6_place_separator", "阶段 4：隔膜入壳", {}),
    ("o6_adjust_separator", "阶段 5：镊尖微调隔膜", {}),
    ("o6_stack_spacer", "阶段 6：叠金属垫片", {}),
    ("o6_aspirate_electrolyte", "阶段 7：双手吸液（模拟计量 100 uL）", {"dose_ul": 100}),
    ("o6_dispense_electrolyte", "阶段 8：移液滴加（模拟计量 100 uL）", {"dose_ul": 100}),
    ("o6_place_cap", "阶段 9：取盖合壳", {}),
    ("o6_level_cap", "阶段 10：轻压调平", {}),
    ("o6_load_cell_into_die", "阶段 11：整件入模", {}),
    ("o6_park_tweezers", "阶段 12：镊子归盒", {}),
    ("o6_manual_crimp", "阶段 13：手动压封", {}),
    ("o6_release_valve", "阶段 14：转阀卸压", {}),
    ("o6_retrieve_cell_to_table", "阶段 15：取件落桌", {}),
)


def default_steps() -> list[dict]:
    return [{"skill": name, **defaults} for name, _, defaults in STAGE_SPECS]


def _check_scene(scene: SceneSpec) -> None:
    if scene.robot != ROBOT:
        raise ValueError(f"G2/O6 workflow requires robot {ROBOT}")
    if scene.goal == CLEANER_GOAL:
        if scene.placement.get("mode", "fixed") != "fixed":
            raise ValueError("G2/O6 ultrasonic cleaner uses fixed station placement")
        if "cleaning_part" not in scene.objects or "scientz_cleaner" not in scene.instruments:
            raise ValueError("G2/O6 ultrasonic cleaner requires cleaning_part and scientz_cleaner")
        return
    if scene.goal != GOAL:
        raise ValueError(f"Expected goal {GOAL}, got {scene.goal}")
    if scene.placement.get("mode", "fixed") != "fixed":
        raise ValueError("G2/O6 cell-cycle uses fixed calibrated station placement")
    if set(scene.objects) != REQUIRED_OBJECTS:
        raise ValueError("G2/O6 cell-cycle scene objects do not match registered kit")
    if set(scene.instruments) != REQUIRED_INSTRUMENTS:
        raise ValueError("G2/O6 cell-cycle scene instruments do not match registered kit")


def _parse_dose_ul(instruction: str) -> float | None:
    matches = re.findall(r"(?<![.\d])(\d+(?:\.\d+)?)\s*(?:微升|[μµu]l(?![a-z]))", instruction, re.I)
    if not matches:
        return None
    values = {float(m) for m in matches}
    if len(values) > 1:
        raise ValueError("Conflicting electrolyte volumes in instruction")
    return values.pop()


def make_plan(scene: SceneSpec, instruction: str = "", **params) -> SkillPlan:
    """Build and validate the locked 15-stage G2/O6 coin-cell or G2/O6 ultrasonic cleaner skill plan."""
    _check_scene(scene)
    values = {**deepcopy(scene.params), **params}
    if scene.goal == CLEANER_GOAL:
        m = re.search(r"(?<![.\d])(\d+)\s*(?:分钟|min(?:ute)?s?)", instruction, re.I)
        if m:
            values["timer_minutes"] = int(m.group(1))
        steps = deepcopy(scene.steps)
        for step in steps:
            if step.get("skill") == "o6_finger_twist_and_press" and step.get("action") == "twist_ccw":
                step["value"] = values.get("timer_minutes", 1)
        plan = SkillPlan(CLEANER_GOAL, steps, values, instruction)
        validate_plan(plan, scene)
        return plan
    requested_dose = _parse_dose_ul(instruction)
    if requested_dose is not None:
        values["dose_ul"] = requested_dose
    stop_stage = values.get("stop_after_stage")
    if stop_stage is None and instruction:
        m_stage = re.search(r"前\s*(\d+)\s*步|到第\s*(\d+)\s*步|stages?\s*1\s*[-–]\s*(\d+)", instruction, re.I)
        if m_stage:
            stop_stage = int(next(g for g in m_stage.groups() if g))
        elif re.search(r"第一个片|第一片|隔膜.{0,8}(?:放入|放进|入壳|外壳)", instruction) and not re.search(r"压封|卸压|全部|15\s*步", instruction):
            stop_stage = 4  # Stages 1–4: pick tweezers -> align -> seat case -> place first wafer (separator) into case
    if stop_stage is not None:
        values["stop_after_stage"] = int(stop_stage)
    full_steps = deepcopy(scene.steps) or default_steps()
    steps = full_steps[: int(values["stop_after_stage"])] if "stop_after_stage" in values else full_steps
    plan = SkillPlan(GOAL, steps, values, instruction)
    validate_plan(plan, scene)
    return plan


def validate_plan(plan: SkillPlan, scene: SceneSpec) -> bool:
    """Enforce the 15-stage sequence or G2/O6 dexterous ultrasonic cleaner contract."""
    _check_scene(scene)
    if scene.goal == CLEANER_GOAL:
        if plan.goal != CLEANER_GOAL:
            raise ValueError(f"Plan goal {plan.goal} does not match {CLEANER_GOAL}")
        if re.search(r"不要|禁止|不得|别把|\bnot\b|don't", plan.instruction, re.I):
            raise ValueError("G2/O6 ultrasonic cleaner cannot omit or negate steps")
        minutes = plan.params.get("timer_minutes", 1)
        if not isinstance(minutes, int) or isinstance(minutes, bool) or not 1 <= minutes <= 5:
            raise ValueError("timer_minutes must be an integer between 1 and 5")
        if not plan.steps:
            raise ValueError("G2/O6 ultrasonic cleaner requires dexterous O6 skill steps")
        return True
    if plan.goal != GOAL:
        raise ValueError(f"Plan goal {plan.goal} does not match {GOAL}")
    if re.search(r"不要|禁止|不得|别把|\bnot\b|don't", plan.instruction, re.I):
        raise ValueError("Pinned G2/O6 capture cannot omit or negate calibrated stages")
    if not isinstance(plan.params, dict) or not set(plan.params) <= ALLOWED_PARAMS:
        raise ValueError(f"Unsupported parameters for {GOAL}: {sorted(set(plan.params) - ALLOWED_PARAMS)}")
    dose = plan.params.get("dose_ul", 100)
    if not isinstance(dose, (int, float)) or isinstance(dose, bool) or float(dose) != 100.0:
        raise ValueError("Pinned G2/O6 cell-cycle capture only supports 100 uL electrolyte dosing")
    mode = plan.params.get("mode", "replay")
    if mode not in ALLOWED_MODES:
        raise ValueError(f"mode must be one of {sorted(ALLOWED_MODES)}")
    review = plan.params.get("review", False)
    if not isinstance(review, bool):
        raise ValueError("review must be a boolean")
    if mode == "import_recording" and not review:
        raise ValueError("import_recording is for review only (set review=True)")
    expected = default_steps()
    stop_stage = plan.params.get("stop_after_stage", len(expected))
    if not isinstance(stop_stage, int) or isinstance(stop_stage, bool) or not 1 <= stop_stage <= len(expected):
        raise ValueError(f"stop_after_stage must be an integer between 1 and {len(expected)}")
    expected_prefix = expected[:stop_stage]
    if len(plan.steps) != len(expected_prefix):
        raise ValueError(f"Expected {len(expected_prefix)} stages for {GOAL}, got {len(plan.steps)}")
    for actual, target in zip(plan.steps, expected_prefix, strict=True):
        if actual.get("skill") != target["skill"]:
            raise ValueError(f"Expected stage skill {target['skill']}, got {actual.get('skill')}")
        if "dose_ul" in target and float(actual.get("dose_ul", 100)) != 100.0:
            raise ValueError(f"{target['skill']} only supports dose_ul=100 in the pinned capture")
    return True
