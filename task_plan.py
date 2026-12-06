"""Qwen emits goals and skill calls. The platform validates both before starting physics."""

import json
import re
import urllib.parse

from lab_contracts import LAB_ASSETS, LAB_GOALS, LAB_PROMPT, LAB_SKILLS, LAB_STEPS, check_lab_instruction, validate_lab

ROBOT = "g2crsb90d"
SUPPORTED_ROBOTS = ("g2crsb90d", "g2crsb_o6", "g2crsb_o6_v2")
ASSETS = {
    **LAB_ASSETS,
    "phone": "benchmark_phone_000 手机 smartphone",
    "phone_box": "benchmark_packaging_box_001 开口手机盒 open phone box",
    "pen": "benchmark_pen_021 笔 pen",
    "cap": "benchmark_cap_w002 笔帽 hollow fitted pen cap",
    "balance": "XPR204E 分析天平 analytical balance",
    "dish": "培养皿 petri dish",
    "vial": "给倒样称重用的样品瓶 sample vial with inert grains",
}
GOALS = {
    **LAB_GOALS,
    "phone_in_box": ["phone", "phone_box"],
    "phone_on_table": ["phone", "phone_box"],
    "cap_pen": ["pen", "cap"],
    "weigh_sample": ["balance", "dish", "vial"],
}
# Target names are scene roles. They are resolved against actual assets and poses by MuJoCo.
SKILLS = {
    "grasp": ("object", "arm"), "lift": ("object", "arm"),
    "move_held": ("object", "arm", "target"), "place_held": ("object", "arm", "target"),
    "retreat": ("arm",), "align_axis": ("object", "arm", "target"),
    "insert_axial": ("object", "arm", "target"), "release": ("object", "arm"),
    "tare": (), "slide_door": ("arm", "target"), "grasp_vial": ("arm",),
    "pour_and_return": ("arm",), "retreat_arms": (), "reverse_base": (),
}
WEIGH_CONDITIONS = {
    "tare": ((), "tared"), "slide_door:open": (("tared",), "opened"),
    "grasp_vial": (("opened",), "vial_held"),
    "pour_and_return": (("opened", "vial_held"), "returned"),
    "slide_door:closed": (("returned",), "closed"),
    "retreat_arms": (("closed",), "retreated"), "reverse_base": (("retreated",), "reversed"),
}
BASE_SKILLS = set(SKILLS) - {name.partition(":")[0] for name in WEIGH_CONDITIONS}
SKILLS.update(LAB_SKILLS)


class Unsupported(ValueError):
    def __init__(self, code, missing):
        super().__init__(", ".join(missing))
        self.code, self.missing = code, missing


def require(condition, message):
    if not condition:
        raise Unsupported("PLAN_INVALID", [message])


def validate(plan, allowed_goals):
    require(isinstance(plan, dict), "Expected a structured plan")
    if plan.get("supported") is False:
        code = plan.get("code")
        if code not in {"ASSET_NOT_FOUND", "SKILL_NOT_REGISTERED", "ROBOT_UNSUPPORTED", "GOAL_UNVERIFIABLE"}:
            code = "GOAL_UNVERIFIABLE"
        missing = plan.get("missing")
        require(isinstance(missing, list) and missing and all(isinstance(x, str) and x for x in missing),
                "Provide concrete missing objects or capabilities")
        raise Unsupported(code, missing)
    require(plan.get("supported") is True and plan.get("robot_id") in SUPPORTED_ROBOTS, "Only registered G2 adapters are supported")
    goal = plan.get("goal")
    require(isinstance(goal, str) and goal in allowed_goals, "Goal is unavailable in this job")
    steps = plan.get("steps")
    require(isinstance(steps, list) and 0 < len(steps) <= 24, "Invalid skill count")
    require(type(plan.get("count")) is int and 1 <= plan["count"] <= 5, "Supported quota is 1–5 episodes")
    require(type(plan.get("distinct_scenes")) is bool and type(plan.get("repeat")) is bool,
            "Scene diversity and exact repetition must be explicit booleans")
    require(not (plan["repeat"] and plan["distinct_scenes"]), "Exact repeat conflicts with distinct scenes")
    candidate = plan
    plan = {key: plan[key] for key in ("supported", "robot_id", "goal", "count", "distinct_scenes", "repeat")}
    plan["steps"] = []
    if goal in LAB_GOALS:
        return validate_lab(candidate, plan, steps, SKILLS, require)
    allowed = {name.partition(":")[0] for name in WEIGH_CONDITIONS} if goal == "weigh_sample" else BASE_SKILLS
    held, lifted, facts = {}, set(), set()
    used_arms, retracted = set(), set()
    for step in steps:
        require(isinstance(step, dict), "Invalid skill call")
        if set(step) == {"skill", "fields"} and isinstance(step["fields"], dict) and "skill" not in step["fields"]:
            step = {"skill": step["skill"], **step["fields"]}
        name = step.get("skill")
        if not isinstance(name, str) or name not in allowed:
            raise Unsupported("SKILL_NOT_REGISTERED", [str(name)])
        require(set(step) == {"skill", *SKILLS[name]}, f"Incorrect fields for {name}")
        if name == "move_held" and step.get("object") == "phone" and step.get("target") == "phone_box":
            # Transport to a container ends at its clear approach pose.
            step = {**step, "target": "above_box"}
        plan["steps"].append(step)
        arm, obj, target = (step.get(k) for k in ("arm", "object", "target"))
        require("arm" not in step or arm in ("left", "right"), "Invalid arm")
        require("object" not in step or obj in GOALS[goal], "Asset role is unavailable for this goal")
        require("target" not in step or isinstance(target, str), "Invalid target")
        if goal == "weigh_sample":
            key = f"{name}:{target}" if name == "slide_door" else name
            require(key in WEIGH_CONDITIONS and arm in (None, "right"), "Weighing requires the G2 right arm and right door")
            needs, result = WEIGH_CONDITIONS[key]
            require(set(needs) <= facts and result not in facts, f"Physical preconditions fail for {key}")
            facts.add(result)
        elif name == "grasp":
            require(arm not in held and obj not in held.values() and obj != "phone_box", "Grasp requires a free arm and graspable object")
            held[arm] = obj
            used_arms.add(arm)
            retracted.discard(arm)
        elif name == "retreat":
            require(arm not in held, "Release the object before retreating")
            retracted.add(arm)
        else:
            require(held.get(arm) == obj, f"{name} requires the selected arm to hold {obj}")
            if name == "lift":
                lifted.add(obj)
                continue
            require(obj in lifted, f"{name} requires a measured lift")
            if name == "move_held":
                require((obj, target) in {("phone", "above_box"), ("pen", "presentation")}, "No transport target adapter")
                if target == "presentation":
                    require(arm == "right" and held.get("left") == "cap" and "cap" in lifted,
                            "Paired presentation requires the left arm to hold the lifted cap")
                facts.add(target)
            elif name in {"align_axis", "insert_axial"}:
                require(obj == "cap" and target == "pen" and arm == "left" and held.get("right") == "pen"
                        and "presentation" in facts and "pen" in lifted, "Insertion requires two lifted objects and a presented pen")
                if name == "insert_axial":
                    require("aligned" in facts, "Insertion requires measured alignment")
                facts.add("aligned" if name == "align_axis" else "inserted")
            elif name == "release":
                require(obj == "cap" and "inserted" in facts, "Release requires a seated cap")
                del held[arm]
                facts.add("cap_released")
            elif name == "place_held":
                valid = ((goal == "phone_in_box" and obj == "phone" and target == "phone_box" and "above_box" in facts)
                         or (goal == "phone_on_table" and obj == "phone" and target == "table")
                         or (goal == "cap_pen" and obj == "pen" and target == "table" and "cap_released" in facts))
                require(valid, "Place target does not match the verified goal or has unmet preconditions")
                del held[arm]
                facts.add("placed")
    if goal == "weigh_sample":
        require("reversed" in facts, "Weighing plan must finish the requested physical sequence")
    else:
        require(not held and "placed" in facts and used_arms <= retracted,
                "Plan must leave the object placed and each operating arm retracted")
    return plan


def model_plan(api, instruction, allowed_goals, evidence, repair=None, *, robot_id=ROBOT):
    base = urllib.parse.urlsplit(api.config["base_url"])
    if base.scheme != "https" or not base.hostname or base.username or base.password or base.query or base.fragment:
        raise ValueError("Qwen endpoint must be an HTTPS API base URL")
    goals = {g: GOALS[g] for g in allowed_goals}
    candidates = {role: text for role, text in ASSETS.items() if any(role in roles for roles in goals.values())}
    retrieval = {}
    if repair is None:
        try:
            vectors, receipt = api.embed([instruction, *candidates])
            from numpy import asarray
            from numpy.linalg import norm

            x = asarray(vectors, dtype=float)
            scores = (x[1:] @ x[0]) / (norm(x[1:], axis=1) * norm(x[0])).clip(1e-12)
            retrieval = {"model": receipt["model"], "ranking": sorted(zip(candidates, scores.tolist()), key=lambda r: -r[1])}
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            retrieval = {"fallback": "qualified_asset_catalog", "reason": type(exc).__name__}
        (evidence / "asset-search.json").write_text(json.dumps(retrieval, ensure_ascii=False), encoding="utf-8")
    else:
        retrieval = json.loads((evidence / "asset-search.json").read_text(encoding="utf-8"))
    context = dict(goals=goals, assets=candidates, retrieval=retrieval, skill_fields=SKILLS, failure=repair,
                   lab_skills={goal: LAB_STEPS[goal] for goal in goals if goal in LAB_STEPS})
    prompt = ("""Translate this user request into a JSON plan for physical MuJoCo manipulation.
Use supported, robot_id=__ROBOT_ID__, goal, count (1 unless specified), distinct_scenes, repeat, and steps.
Each step contains skill and exactly its listed fields at the same level, e.g. {"skill":"grasp","object":"phone","arm":"right"}. Arms are left or right. Use only listed assets and goals.
For a gap return supported=false, code (ASSET_NOT_FOUND, SKILL_NOT_REGISTERED, ROBOT_UNSUPPORTED or GOAL_UNVERIFIABLE), missing (specific names).
Select steps for the requested goal, never joint controls or coordinates. Preserve all explicit intent. The only modeled weighing sample is inert 1.25 g.
phone_in_box: grasp phone, lift, move_held above_box, place_held into phone_box, retreat.
phone_on_table: grasp phone, lift, place_held on table, retreat; right arm as default for phone. If the user asks to first move the phone over the box, insert move_held above_box before putting it back on the table.
cap_pen: grasp and lift pen with right and cap with left; move_held pen to presentation; align_axis and insert_axial cap relative to pen; release cap, retreat left, place_held pen on table, retreat right.
Either arm's grasp/lift may come first. The pen must be physically presented before insertion.
weigh_sample: tare; slide_door (right,open); grasp_vial (right); pour_and_return (right, includes opening entry, pouring, withdrawal and return); slide_door (right,closed); retreat_arms; reverse_base.
Repeated trajectories need explicit user request; distinct_scenes must be true if the user requires different scenes.
""".replace("__ROBOT_ID__", str(robot_id))) + (LAB_PROMPT if context["lab_skills"] else "") + "\nContext: " + json.dumps(context, ensure_ascii=False)
    response, receipt = api.request("chat/completions", {"model": "qwen-plus", "response_format": {"type": "json_object"},
        "enable_thinking": False, "temperature": 0, "messages": [{"role": "system", "content": prompt},
        {"role": "user", "content": instruction}]})
    content = response["choices"][0]["message"]["content"]
    candidate = json.loads(content)
    status = "initial" if repair is None else ("repair" if "plan_error" in repair else "replan")
    (evidence / f"qwen-{status}.json").write_text(json.dumps({"output": candidate, "receipt": receipt},
                                                              ensure_ascii=False, indent=2), encoding="utf-8")
    if isinstance(candidate, dict) and candidate.get("supported") is True:
        candidate.setdefault("count", 1)
        if type(candidate["count"]) is int and candidate["count"] == 1:
            # Diversity and repetition only affect requests for multiple episodes.
            candidate.update(distinct_scenes=False, repeat=False)
        else:
            for key in ("distinct_scenes", "repeat"):
                value = candidate.get(key)
                if value is None:
                    candidate[key] = False
                elif isinstance(value, str) and value.lower() in {"true", "false"}:
                    candidate[key] = value.lower() == "true"
            if re.search(r"不同.{0,6}场景|different\s+(?:tabletop\s+)?scenes", instruction, re.IGNORECASE):
                candidate["distinct_scenes"] = True
    result = validate(candidate, allowed_goals)
    # An explicitly named quota in the common Chinese collection form must survive paraphrasing.
    match = re.search(r"([0-9]+)\s*条", instruction)
    if match:
        require(result["count"] == int(match[1]), "Model changed the requested episode quota")
    if result["goal"] == "phone_on_table" and re.search(r"盒.{0,4}上方", instruction):
        require(any(step.get("target") == "above_box" for step in result["steps"]),
                "Plan omitted the requested motion above the box")
    if result["goal"] == "weigh_sample":
        weights = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:克|g\b)", instruction, re.IGNORECASE)
        if any(float(weight) != 1.25 for weight in weights):
            raise Unsupported("ASSET_NOT_FOUND", ["A calibrated sample matching the requested mass"])
    check_lab_instruction(result, instruction, require)
    return result
