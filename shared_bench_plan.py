"""Compile a single Qwen workflow for the shared battery laboratory."""

import argparse
import json
from pathlib import Path

from lab_contracts import LAB_ASSETS, LAB_GOALS, LAB_PROMPT, LAB_STEPS, PIPETTE_REST, check_lab_instruction
from qwen_backend import QwenAPI
from task_plan import ROBOT, SKILLS, require, validate


GOALS = ("ultrasonic_clean", "xs205_weigh", "pipette_transfer",
         "centrifuge_tube", "assemble_crimp_cell")
INSTRUCTION = (
    "在同一张实验台上，由 G2 连续完成以下步骤。先将清洗件放入网篮，设置并确认 "
    "1 分钟，启动超声，等待结束并放到交接位。打开 XS205 天平门，将样品放到秤盘"
    "并撤手，关门记录稳定读数。安装移液枪头，将 50 微升模拟水从源容器转移到"
    "目标容器，随后放回移液枪。将离心管装入 1 号管位，关盖执行 DEMO-01 程序，开盖取管放回管架。"
    "按壳体、石墨片、隔膜、锌片、垫圈的顺序放置电池零件，将组件送入封口机压合。"
)


def compile_workflow(api, instruction, output):
    output.mkdir(parents=True, exist_ok=True)
    api.receipts = output / "api-receipts.jsonl"
    ordered_steps = {goal: list(LAB_STEPS[goal]) for goal in GOALS}
    ordered_steps["pipette_transfer"].extend(PIPETTE_REST)
    allowed = {label.split()[0] for labels in ordered_steps.values() for label in labels}
    context = {
        "robot_id": ROBOT,
        "stage_order": list(GOALS),
        "asset_roles": LAB_GOALS,
        "assets": LAB_ASSETS,
        "ordered_skills": ordered_steps,
        "skill_fields": {name: SKILLS[name] for name in sorted(allowed)},
    }
    prompt = (
        "Build ONE complete workflow in ONE shared MuJoCo scene for one G2 and one recording. "
        "Return a JSON object with supported, robot_id and stages. Include all five stages in order. "
        "Each stage contains goal and steps, with optional numeric timer_minutes, volume_ul or tube_slot, "
        "cycle_program or parts_order as appropriate. Each step is a flat JSON object with skill and its "
        "exact fields, e.g. {\"skill\":\"grasp\",\"object\":\"cleaning_part\",\"arm\":\"right\"}. "
        "Use the listed ordered skills for each goal. Include the two planned pipette parking steps "
        "before departing for the centrifuge. The executor handles travel between stations using the scene "
        "geometry. Do not add travel skills, coordinates, timestamps or independent episode settings. "
        "For an unavailable requirement return supported=false and concrete missing requirements. "
        "Preserve user quantities, slot, work order and device names.\n" + LAB_PROMPT +
        "\nShared workflow context: " + json.dumps(context, ensure_ascii=False)
    )
    response, receipt = api.request("chat/completions", {
        "model": "qwen-plus", "response_format": {"type": "json_object"},
        "enable_thinking": False, "temperature": 0,
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": instruction}],
    })
    content = json.loads(response["choices"][0]["message"]["content"])
    (output / "workflow-qwen.json").write_text(
        json.dumps({"instruction": instruction, "output": content, "receipt": receipt},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    require(isinstance(content, dict) and content.get("robot_id") == ROBOT and content.get("supported") is True,
            f"Qwen rejected the workflow or selected a different robot: {content.get('missing') if isinstance(content, dict) else None}")
    stages = content.get("stages")
    require(isinstance(stages, list) and all(isinstance(stage, dict) for stage in stages)
            and tuple(stage.get("goal") for stage in stages) == GOALS,
            "The workflow must preserve all five requested stages and their order")
    plans = []
    for stage in stages:
        plan = validate({**stage, "supported": True, "robot_id": ROBOT, "count": 1,
                         "distinct_scenes": False, "repeat": False}, [stage["goal"]])
        check_lab_instruction(plan, instruction, require)
        if plan["goal"] == "pipette_transfer":
            require(len(plan["steps"]) == len(ordered_steps["pipette_transfer"]),
                    "Shared workflow requires parking the pipette before moving")
        plans.append(plan)
    (output / "validated-plans.json").write_text(
        json.dumps(plans, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", default=INSTRUCTION)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plans = compile_workflow(QwenAPI(), args.instruction, args.output)
    print(json.dumps({"validated_goals": [p["goal"] for p in plans],
                      "skill_calls": sum(len(p["steps"]) for p in plans), "workflow_count": 1}))


if __name__ == "__main__":
    main()
