"""Offline grammar for placement, tweezer transfers and controls on pure stages."""
from itertools import groupby
import re

from nexus.core.contracts import SceneSpec, SkillPlan
from nexus.core.errors import PlanningError
from nexus.core.registry import SKILLS


# Match the scene's identifiers (including names with spaces) and common spoken
# names. An alias is only active if its referent is present on this stage.
_ALIASES = {
    "red_cube": ("red", "红色方块", "红方块", "红块", "红色", "红"),
    "blue_cube": ("blue", "蓝色方块", "蓝方块", "蓝块", "蓝色", "蓝"),
    "phone": ("手机",),
    "phone_box": ("手机盒",),
    "separator": ("white_disc", "white_disk", "first_wafer", "第一片隔膜", "隔膜", "白色圆片", "第一片"),
    "case_shell": ("coin_cell_case", "bottom_case", "battery_case", "case", "shell", "电池外壳", "电池壳", "外壳", "底壳", "壳体"),
    "graphite_layer": ("graphite_sheet", "石墨片", "石墨层"),
    "zinc_sheet": ("锌片",),
    "spring_washer": ("弹簧垫片", "垫圈"),
    "cleaning_part": ("practice_part", "practice_block", "cleaning_practice_part", "清洗练习件", "清洗件", "练习件"),
    "uc_basket": ("scientz_cleaner", "ultrasonic_cleaner", "cleaner_basket", "basket", "超声清洗仪网篮",
                  "超声波清洗仪网篮", "清洗仪", "清洗机", "网篮", "清洗篮"),
    "uc_cap_right": ("scientz_cleaner_dial", "dial", "knob", "旋钮"),
    "press_valve": ("release_valve", "relief_valve", "valve", "卸压阀", "泄压阀"),
    "table": ("tabletop", "桌面", "桌上"),
}
_NEGATED = re.compile(r"不要|不得|禁止|别|勿|不许|不准|不能|无需|不用|不[拧转按放]|"
                      r"\b(?:not|no|never|without|don['’]?t|cannot|skip)\b")
_UNSUPPORTED = re.compile(r"离心|移液|压封|称重|焊接|丢弃|旁边|下方|下面|"
                          r"\b(?:centrifuge|pipette|crimp|weigh|weld|discard|next to|beside|below|under)\b")
_PLACE = re.compile(r"放|叠|堆|摞|装入|移[到至入]|\b(?:put|place|stack|load|insert|move|transfer|drop)\b")
_TWEEZERS = re.compile(r"镊子|\b(?:blab_)?tweezers?\b", re.ASCII)
_TOOL_RETURN = re.compile(
    r"镊子\s*放回|放回\s*(?:镊子|支架|原位)|"
    r"\b(?:put|place)\s+(?:(?:the\s+)?tweezers?|them|it)\s+"
    r"(?:back\b|(?:on|in|into)\s+(?:the\s+)?(?:stand|cradle|holder)\b)"
)
_INSIDE = re.compile(r"放[进入]|装入|移入|里面|内部|\b(?:in|into|inside|insert|load)\b")
_CONTROL = re.compile(r"(?P<twist>(?:[顺逆]时针\s*)?(?:拧|旋转|转动|拨动)|\b(?:turn|twist|rotate)\b)"
                      r"|(?P<press>按[下压动]?|摁|\b(?:press|push)\b)")


def identifier(name: str) -> str:
    """Use ASCII identifier boundaries so adjacent Chinese words still match."""
    return rf"(?<![a-z0-9_-]){re.escape(name)}(?![a-z0-9_-])"


def stage_instruction(scene: SceneSpec, instruction: str) -> str:
    text = re.sub(identifier(scene.id), " ", instruction, flags=re.I).casefold()
    if not text.strip() or _NEGATED.search(text):
        raise PlanningError("A pure stage requires a non-empty, non-negated instruction")
    if _UNSUPPORTED.search(text):
        raise PlanningError("Unsupported action on this stage")
    return re.sub(r"(?<=[一-鿿])(?=[0-9])", " ", text)


def _mentions(text: str, names: set[str]) -> list[str]:
    # Longest match first: 'phone box' is a single target, even with 'phone' present.
    aliases = {alias: name for name in names for alias in _ALIASES.get(name, ())}
    aliases.update({name.casefold().replace("-", "_"): name for name in names})
    if not aliases:
        return []
    alternatives = "|".join(re.escape(alias).replace("_", r"[\s_-]+")
                            for alias in sorted(aliases, key=len, reverse=True))
    pattern = rf"(?<![a-z0-9_])(?:{alternatives})(?![a-z0-9_])"
    return [aliases[re.sub(r"[\s_-]+", "_", m[0])] for m in re.finditer(pattern, text)]


def _place_steps(objects, instruments, text, verb, hand, dexterous):
    names = set(objects)
    if dexterous:
        names.add("table")
        for asset in instruments:
            names.update(asset.sites)
    # Adjacent synonyms ("ultrasonic cleaner basket") denote a single part.
    roles = [name for name, _ in groupby(_mentions(text, names))]
    if len(roles) != 2 or roles[0] not in objects:
        raise PlanningError("Specify one available object and a distinct placement target")
    obj, target = roles
    wafer_transfer = ("wafer" in objects[obj].tags and target in objects and "case" in objects[target].tags)
    if dexterous and any("tweezers" in a.tags for a in instruments) and (wafer_transfer or _TWEEZERS.search(text)):
        if target not in objects:
            raise PlanningError("Tweezer placement requires a physical target object")
        return [
            dict(skill="o6_tweezer_grasp_park", hand=hand, mode="pickup"),
            dict(skill="o6_tweezer_micro_manipulate", object=obj, target=target,
                 hand=hand, operation="place"),
            dict(skill="o6_tweezer_grasp_park", hand=hand, mode="park"),
        ]
    if dexterous:
        return [dict(skill="o6_precision_pinch_place", object=obj, target=target, hand=hand)]
    relation = "place_in" if _INSIDE.search(text, verb) else "place_on"
    return [dict(skill="grasp", object=obj), dict(skill="lift", object=obj),
            dict(skill=relation, object=obj, target=target), dict(skill="retreat")]


def _twist(text: str, values: dict) -> dict:
    cw = re.search(r"顺时针|\b(?:cw|clockwise)\b", text) and not re.search(r"counter[ -]?clockwise", text)
    quantity = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:圈|次|分钟|turns?|min(?:ute)?s?)", text)
    value = float(quantity[1]) if quantity else (2 if "twice" in text else values.get("timer_minutes", 1))
    if type(value) not in (int, float) or value <= 0:
        raise PlanningError("Twist value must be positive")
    return dict(action="twist_cw" if cw else "twist_ccw", value=value)


def plan_stage(scene: SceneSpec, instruction: str, params: dict, capabilities, assets) -> SkillPlan:
    text = stage_instruction(scene, instruction)
    values = params
    objects = {e.name: assets.get(e.asset) for e in scene.objects}
    instruments = [assets.get(e.asset) for e in scene.instruments]
    dexterous = "dexterous_o6" in capabilities
    hand = "left" if re.search(r"左手|\bleft\b", text) else values.get("hand", "right")
    if ("manipulation" not in capabilities or (hand == "left" and "dual_arm" not in capabilities)
            or (not dexterous and re.search(r"灵巧手|o6|linker", text))):
        raise PlanningError("Robot lacks the requested manipulation capabilities")

    # Keep action order independent of the order in which assets are listed.
    actions = []
    placement_text = text
    if _TWEEZERS.search(text):
        if not dexterous or not any("tweezers" in a.tags for a in instruments):
            raise PlanningError("Tweezer manipulation requires an O6 hand and blab_tweezers")
        # Mask only the return verb, preserving offsets for any later dial commands.
        placement_text = _TOOL_RETURN.sub(lambda m: " " * len(m[0]), text)
    placements = list(_PLACE.finditer(placement_text))
    if len(placements) > 1:
        raise PlanningError("Specify one placement per instruction")
    if placements:
        match = placements[0]
        actions.append((match.start(), _place_steps(objects, instruments, text, match.start(), hand, dexterous)))
    controls_requested = list(_CONTROL.finditer(text))
    if controls_requested:
        controls = {name for asset in instruments for name in asset.controls}
        targets = set(_mentions(text, controls))
        if not dexterous or len(targets) != 1:
            raise PlanningError("Specify an available dial or valve on a dexterous stage")
        control = dict(skill="o6_finger_twist_and_press", target=targets.pop(), hand=hand)
        for i, match in enumerate(controls_requested):
            end = controls_requested[i + 1].start() if i + 1 < len(controls_requested) else len(text)
            clause = text[match.start():end]
            if match.lastgroup == "twist":
                args = _twist(clause, values)
                # The MSK-110 starts at the lower stop and only turns clockwise from rest.
                if control["target"] == "press_valve" and not re.search(
                        r"逆时针|ccw|counter[ -]?clockwise", clause):
                    args["action"] = "twist_cw"
            else:
                if control["target"] == "press_valve":
                    raise PlanningError("The release valve has no axial slide")
                args = dict(action="press_start" if re.search(r"启动|\bstart\b", clause) else "press_confirm")
            actions.append((match.start(), [{**control, **args}]))
    if not actions:
        raise PlanningError("Specify a supported placement, twist or press on this stage")
    steps = [call for _, group in sorted(actions) for call in group]
    goals = []
    for call in steps:
        for fact in SKILLS.get(call["skill"]).spec.instantiate_effects(call):
            if fact.startswith(("on:", "in:", "at:", "micro_placed:", "actuated:", "tweezer_state:park")):
                goals.append(fact)
    return SkillPlan(scene.id, steps, "task", params=values, instruction=instruction,
                     goal=list(dict.fromkeys(goals)))
