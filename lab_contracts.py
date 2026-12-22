"""Plan contracts for the battery lab fixtures, independent of the simulator."""

import re

LAB_ASSETS = {
    "cleaner": "SCIENTZ SB-5200DTD ultrasonic bath with physical dial and basket 超声清洗仪",
    "cleaning_part": "25 g inert orange cleaning practice block 清洗练习件",
    "xs205": "XS205 analytical balance with sliding right glass door 分析天平",
    "weighing_part": "inert 25 g test sample in the XS205 workcell 称重样品",
    "pipette": "Crystalgen R3 10–100 microliter manual pipette 移液枪",
    "pipette_tip": "detached matching press-fit pipette tip 吸头 枪头",
    "water_source": "container with inert simulated water 源容器",
    "transfer_target": "empty receiving vial 目标容器",
    "centrifuge": "HERMLE Z 32 HK centrifuge with two indexed simulation wells 离心机",
    "sample_tube": "capped 50 ml Falcon inert test tube 离心管",
    "tube_rack": "Opentrons 50 ml tube rack 离心管架",
    "crimper": "MSK-110 coin-cell crimper 封口机 压合机",
    "case_shell": "coin-cell bottom case 壳体 电池壳",
    "graphite_layer": "graphite-layer geometry 石墨片 石墨层",
    "separator": "separator geometry 隔膜",
    "zinc_sheet": "zinc-sheet geometry 锌片",
    "spring_washer": "spring washer 弹簧垫片 垫圈",
}
DEFAULT_PARTS = ("case_shell", "graphite_layer", "separator", "zinc_sheet", "spring_washer")
PART_TERMS = {
    "case_shell": ("壳体", "电池壳", "case_shell"), "graphite_layer": ("石墨片", "石墨层", "graphite_layer"),
    "separator": ("隔膜", "separator"), "zinc_sheet": ("锌片", "zinc_sheet"),
    "spring_washer": ("弹簧垫片", "垫圈", "spring_washer"),
}


def crimp_steps(parts):
    return [label for part in parts for label in (f"grasp {part}", f"lift {part}",
            f"place_held {part} assembly_nest", "retreat")] + ["transfer_cell", "pump_press", "retreat"]


LAB_GOALS = {
    "ultrasonic_clean": ["cleaner", "cleaning_part"],
    "xs205_weigh": ["xs205", "weighing_part"],
    "pipette_transfer": ["pipette", "pipette_tip", "water_source", "transfer_target"],
    "centrifuge_tube": ["centrifuge", "sample_tube", "tube_rack"],
    "assemble_crimp_cell": ["crimper", *DEFAULT_PARTS],
}
LAB_SKILLS = {
    "set_timer": ("arm",), "confirm_timer": ("arm",), "start_cleaner": ("arm",),
    "wait_cleaner": (), "read_balance": (), "install_tip": ("arm",),
    "aspirate": ("arm",), "dispense": ("arm",),
    "open_lid": ("arm",), "close_lid": ("arm",), "start_centrifuge": ("arm",), "wait_centrifuge": (),
    "transfer_cell": ("arm",), "pump_press": ("arm",),
}
LAB_STEPS = {
    "ultrasonic_clean": ["grasp cleaning_part", "lift cleaning_part", "place_held cleaning_part basket",
                         "retreat", "set_timer", "confirm_timer", "start_cleaner", "wait_cleaner",
                         "grasp cleaning_part", "lift cleaning_part", "place_held cleaning_part handoff", "retreat"],
    "xs205_weigh": ["slide_door open", "grasp weighing_part", "lift weighing_part", "place_held weighing_part pan",
                   "retreat", "slide_door closed", "read_balance"],
    "pipette_transfer": ["grasp pipette", "lift pipette", "install_tip", "aspirate", "dispense"],
    "centrifuge_tube": ["open_lid", "grasp sample_tube", "lift sample_tube", "place_held sample_tube rotor_well",
                        "retreat", "close_lid", "start_centrifuge", "wait_centrifuge", "open_lid",
                        "grasp sample_tube", "lift sample_tube", "place_held sample_tube tube_rack", "retreat"],
    "assemble_crimp_cell": crimp_steps(DEFAULT_PARTS),
}
PIPETTE_REST = ["place_held pipette pipette_rest", "retreat"]
CENTRIFUGE_CLOSE_END = ["close_lid", "retreat"]
O6_BIMANUAL_CENTRIFUGE_SKILLS = {"open_lid", "close_lid", "start_centrifuge", "retreat"}
WORK_WITH_ARM = {"grasp", "lift", "place_held", "retreat", "slide_door", "set_timer", "confirm_timer",
                 "start_cleaner", "install_tip", "aspirate", "dispense", "open_lid", "close_lid",
                 "start_centrifuge", "transfer_cell", "pump_press"}
LAB_PLAN_FIELDS = ("timer_minutes", "volume_ul", "tube_slot", "cycle_program", "parts_order")


def validate_lab(candidate, result, steps, fields, require):
    goal = result["goal"]
    expected = LAB_STEPS[goal]
    if goal == "pipette_transfer" and len(steps) == len(expected) + len(PIPETTE_REST):
        expected = [*expected, *PIPETTE_REST]
    if goal == "centrifuge_tube":
        if len(steps) == len(expected) + len(CENTRIFUGE_CLOSE_END):
            expected = [*expected, *CENTRIFUGE_CLOSE_END]
            result["close_lid_at_end"] = True
        slot = candidate.get("tube_slot")
        if slot is None:
            slots = [re.fullmatch(r"(?:z32_)?(?:rotor_)?well_([12])",str(step.get("target","")))
                     for step in steps if isinstance(step,dict)]
            slot = next((int(match[1]) for match in slots if match),1)
        require(type(slot) is int and slot in (1, 2), "Registered rotor supports position 1 or 2")
        program = candidate.get("cycle_program", "DEMO-01")
        require(isinstance(program, str) and program.upper() in {"DEMO-01", "01"},
                "Only the DEMO-01 simulated instrument program is registered")
        result.update(tube_slot=slot, cycle_program="DEMO-01")
    if goal == "assemble_crimp_cell":
        order = candidate.get("parts_order", list(DEFAULT_PARTS))
        require(isinstance(order, list) and len(order) == len(DEFAULT_PARTS) and all(isinstance(x, str) for x in order)
                and order[0] == "case_shell" and set(order) == set(DEFAULT_PARTS),
                "The work order must place the shell and each of the four registered parts once")
        expected = crimp_steps(order)
        result["parts_order"] = order
    require(len(steps) == len(expected), "The task must include each physical operation")
    for step, label in zip(steps, expected, strict=True):
        require(isinstance(step, dict), "Invalid skill call")
        if set(step) == {"skill", "fields"} and isinstance(step["fields"], dict) and "skill" not in step["fields"]:
            step = {"skill": step["skill"], **step["fields"]}
        skill, *roles = label.split()
        if skill in {"wait_cleaner", "wait_centrifuge"} and step == {"skill": skill, "arm": "right"}:
            step = {"skill": skill}
        require(step.get("skill") == skill and set(step) == {"skill", *fields[skill]}, f"Expected {label}")
        if skill in WORK_WITH_ARM:
            if (goal == "centrifuge_tube"
                    and result.get("robot_id") in {"g2crsb_o6", "g2crsb_o6_v2"}
                    and skill in O6_BIMANUAL_CENTRIFUGE_SKILLS):
                require(step["arm"] in ("left", "right"), "Invalid arm for G2 O6 centrifuge skill")
            else:
                require(step["arm"] == "right", "This lab fixture is calibrated for the G2 right arm")
        if "object" in step:
            require(step["object"] == roles.pop(0), f"Invalid object role for {skill}")
        if "target" in step:
            if goal == "centrifuge_tube" and roles[0] == "rotor_well" and isinstance(step["target"],str):
                target = re.fullmatch(r"(?:z32_)?(?:rotor_)?well_([12])",step["target"])
                if target:
                    require(int(target[1]) == result["tube_slot"], "The well name disagrees with tube_slot")
                    step = {**step,"target":"rotor_well"}
            require(step["target"] == roles[0], f"Invalid target role for {skill}")
        result["steps"].append(step)
    if goal == "ultrasonic_clean":
        value = candidate.get("timer_minutes", 1)
        require(type(value) is int and 1 <= value <= 5, "Cleaner demonstration supports 1–5 simulated minutes")
        result["timer_minutes"] = value
    if goal == "pipette_transfer":
        value = candidate.get("volume_ul", 50)
        require(type(value) in (float, int) and 10 <= value <= 100, "Pipette capacity is 10–100 μL")
        result["volume_ul"] = float(value)
    return result


def check_lab_instruction(plan, instruction, require):
    if plan["goal"] == "pipette_transfer":
        volume = re.findall(r"(?<![.\d])(\d+(?:\.\d+)?)\s*(?:微升|[μµu]l\b)", instruction, re.I)
        if volume:
            require(float(volume[0]) == plan["volume_ul"], "Plan changed the requested transfer volume")
        if re.search(r"放回移液枪|移液枪放回|return the pipette|park the pipette", instruction, re.I):
            require(len(plan["steps"]) == len(LAB_STEPS["pipette_transfer"]) + len(PIPETTE_REST),
                    "Plan omitted the requested return of the pipette")
    if plan["goal"] == "ultrasonic_clean":
        duration = re.search(r"(?<![.\d])(\d+(?:\.\d+)?)\s*(?:分钟|min\b)", instruction, re.I)
        if duration:
            require(float(duration[1]) == plan["timer_minutes"], "Plan changed the requested wash duration")
    if plan["goal"] == "centrifuge_tube":
        slot = re.search(r"(?:第?\s*([0-9一二两三四]+)\s*(?:号|个)?\s*(?:管位|孔位|槽位)|"
                         r"(?:管位|孔位|槽位|slot)\s*[:：]?\s*([0-9一二两三四]+))", instruction, re.I)
        if slot:
            label = next(part for part in slot.groups() if part is not None)
            number = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4}.get(label)
            if number is None and label.isascii():
                number = int(label)
            require(number == plan["tube_slot"], "Plan changed the specified tube position")
        program = re.search(r"\bDEMO-\d+\b", instruction, re.I)
        if program:
            require(program[0].upper() == plan["cycle_program"], "The requested program is unavailable")
    if plan["goal"] == "assemble_crimp_cell":
        named_parts = []
        for part, names in PART_TERMS.items():
            indexes = [instruction.lower().find(alias) for alias in names]
            hits = [index for index in indexes if index >= 0]
            if hits:
                named_parts.append((min(hits), part))
        if len(named_parts) == len(DEFAULT_PARTS) and re.search(r"工单|依次|顺序|in order", instruction, re.I):
            require([part for _, part in sorted(named_parts)] == plan["parts_order"], "Plan changed the work order")


LAB_PROMPT = """
The battery lab fixture uses a right G2 arm (the pipette handler uses the left arm internally to actuate the plunger).
For ultrasonic_clean include timer_minutes (default 1, supported 1–5). Use the inert 25 g practice part, not the loaded beaker variant.
For xs205_weigh use the XS205 right door and a separate 25 g inert sample. Report the measured stable reading; do not prescribe it in the plan.
For pipette_transfer include volume_ul (default 50, range 10–100), inert simulated water and no other reagent.
Only when the user requests returning the pipette, add place_held (pipette, right, pipette_rest) and retreat (right) after dispense.
For centrifuge_tube use the capped inert tube. Set tube_slot to the user's rotor slot, 1 or 2 (default 1), and cycle_program to DEMO-01, the only simulated profile. Keep each placement target exactly rotor_well or tube_rack; the slot number is only in tube_slot.
For assemble_crimp_cell set parts_order to the explicit work order, or use the listed demonstration order. Shell is first. Use the four consecutive grasp/lift/place_held/retreat calls for each part in that order, then transfer_cell, pump_press, and retreat.
Use the ordered lab_skills in context for the selected goal. Each label is a skill, followed by object and target when applicable.
Passive wait_cleaner and wait_centrifuge steps contain only the skill field. They do not move either arm.
slide_door labels carry only the target open or closed. Render lab entries as normal step objects with required fields.
If a request refers to a different instrument, sample, chemical or unsupported handling variant, report the missing asset or skill.
"""
