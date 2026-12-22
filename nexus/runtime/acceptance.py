"""Evaluate measured step evidence, final goal facts and task-selected checks."""
import numpy as np

from nexus.core.contracts import AcceptanceReport, SkillPlan, TaskSpec
from nexus.core.registry import CHECKS
from nexus.core.skill_registry import EpisodeEvidence, SkillRegistry


def verify_episode(task: TaskSpec | None, plan: SkillPlan, frames: list[dict], meta: dict,
                   spans: list[tuple[int, int]], skills: SkillRegistry, *, fps: int = 50) -> AcceptanceReport:
    times = [f["time"] for f in frames]
    checks = {"sync": bool(len(times) > 1 and np.allclose(np.diff(times), 1 / fps, rtol=0, atol=1e-8))}
    goals = set(task.goal if task else plan.goal)
    tail = frames[-15:]
    verified = set()
    for i, (step, (start, end)) in enumerate(zip(plan.steps, spans, strict=True), 1):
        skill = skills.get(step["skill"])()
        params = {k: v for k, v in step.items() if k != "skill"}
        segment = frames[start:end]
        checks[f"{i}_{skill.spec.name}"] = bool(skill.verify(EpisodeEvidence(segment, meta), **params))
        produced = goals.intersection(skill.spec.instantiate_effects(params))
        verified.update(produced)
        if produced:
            outcome = bool(skill.verify(EpisodeEvidence(segment, meta, tail), **params))
            for fact in sorted(produced):
                key = f"goal:{fact}"
                checks[key] = checks.get(key, True) and len(tail) == 15 and outcome
    for fact in sorted(goals - verified):
        checks[f"goal:{fact}"] = False
    if task:
        evidence = EpisodeEvidence(frames, meta, tail)
        for name in task.checks:
            result = bool(CHECKS.get(name)(evidence, task))
            checks[name] = checks.get(name, True) and result
    return AcceptanceReport(all(checks.values()), checks, {"frames": len(frames), "spans": spans})
