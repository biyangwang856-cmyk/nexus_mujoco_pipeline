"""Plan from the admitted scene and give symbolic failures back to the model."""
from dataclasses import asdict
import json

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import SceneSpec, SkillPlan, TaskSpec
from nexus.core.errors import PlanningError, ValidationError
from nexus.core.skill_registry import SkillRegistry
from .llm import LLMClient
from .validator import bind_task, scene_addresses, validate_plan


def plan_task(task: TaskSpec, scene: SceneSpec, assets: AssetRegistry, skills: SkillRegistry,
              llm: LLMClient, max_attempts: int = 3) -> SkillPlan:
    if max_attempts < 1:
        raise PlanningError("max_attempts must be positive")
    task = bind_task(task, scene)
    capabilities = assets.get(scene.robot).capabilities
    context = {
        "task": asdict(task),
        "scene": {"id": scene.id, "robot": scene.robot, "entities": [asdict(e) for e in scene.entities]},
        "addresses": {role: sorted(values) for role, values in scene_addresses(scene, assets).items()},
        "skills": skills.to_llm_catalog(capabilities),
    }
    prompt = (
        'Return JSON {"steps":[{"skill":"name","parameter":"value"}]}. Use flat calls to the listed '
        'skills, with instance names and addresses matching each parameter role. Only "empty" holds '
        'initially. Meet every precondition in order. Effects beginning with "-" remove matching '
        'facts (* is a wildcard). Establish all task goals in the final state. If given a validation '
        'error, return a complete corrected plan.\n' + json.dumps(context, ensure_ascii=False)
    )
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": task.instruction}]
    for attempt in range(1, max_attempts + 1):
        reply = llm.complete_json(messages)
        try:
            if not isinstance(reply, dict) or "steps" not in reply:
                raise ValidationError("Expected a JSON object with a steps list")
            plan = SkillPlan(task.id, reply["steps"], planner="llm", attempts=attempt,
                             params=task.params, instruction=task.instruction, goal=task.goal)
            validate_plan(plan, scene, assets, skills, capabilities, task)
            return plan
        except ValidationError as exc:
            if attempt == max_attempts:
                raise PlanningError(f"Planning failed after {attempt} attempts: {exc}") from exc
            messages.extend([{"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)},
                             {"role": "user", "content": str(exc)}])
