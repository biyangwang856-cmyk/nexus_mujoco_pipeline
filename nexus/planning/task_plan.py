"""Resolve deterministic tasks and validate plan files against their task."""
import json
from pathlib import Path

from nexus.core.contracts import SkillPlan, TaskSpec, parse_spec
from nexus.core.errors import PlanningError


def task_plan(task: TaskSpec, path: Path | None = None) -> SkillPlan:
    if path is None:
        if not task.steps:
            raise PlanningError(f"{task.id} has no deterministic steps. Supply --plan <plan.json>.")
        return SkillPlan(task.id, task.steps, "task", params=task.params, instruction=task.instruction,
                         goal=task.goal)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "steps" not in doc:
        raise PlanningError(f"{path}: expected a JSON object with steps")
    if doc.get("task_id", task.id) != task.id or doc.get("goal", task.goal) != task.goal:
        raise PlanningError(f"{path}: plan must match task {task.id} and its goals")
    params = doc.get("params", {})
    if not isinstance(params, dict):
        raise PlanningError(f"{path}: expected a parameter mapping")
    return parse_spec(SkillPlan, {**doc, "task_id": task.id, "planner": "file",
                                  "params": {**task.params, **params}, "instruction": task.instruction,
                                  "goal": task.goal})
