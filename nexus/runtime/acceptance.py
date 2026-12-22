"""Check recorded measurements independently of the motion controller."""
import numpy as np

from nexus.core.contracts import AcceptanceReport, SceneSpec, SkillPlan
from nexus.core.skill_registry import EpisodeEvidence, SkillRegistry


def verify_stack(frames: list[dict], top: str, base: str) -> dict[str, bool]:
    """Require measured finger forces during lift and 300 ms of final loaded support."""
    def loaded(frame, body):
        return {b if a == body else a for a, b, force in frame["contacts"]
                if body in (a, b) and force > .001}

    def pinched(frame):
        fingers = set(frame["finger_bodies"])
        return len(fingers) == 2 and fingers <= loaded(frame, top)

    tail = frames[-15:]
    initial_z = frames[0]["positions"][top][2]
    pos = np.array([[row["positions"][name] for name in (top, base)] for row in tail])
    offset = pos[:, 0] - pos[:, 1]
    return {
        "bilateral_grasp": any(pinched(f) for f in frames),
        "lifted": any(pinched(f) and f["positions"][top][2] > initial_z + .05 for f in frames),
        "above": bool(np.all(offset[:, 2] > 0) and np.all(np.linalg.norm(offset[:, :2], axis=1) < .01)),
        "stack_contact": all(base in loaded(f, top) and "table" in loaded(f, base) for f in tail),
        "released": all(not loaded(f, top).intersection(f["finger_bodies"])
                        and min(f["finger_opening"]) > .035 for f in tail),
        "stable": bool(len(tail) == 15 and np.max(np.ptp(pos, axis=0)) < .0005),
    }


def verify_episode(scene: SceneSpec, plan: SkillPlan, frames: list[dict], meta: dict,
                   spans: list[tuple[int, int]], skills: SkillRegistry) -> AcceptanceReport:
    checks = {"sync": bool(len(frames) > 1 and np.allclose(np.diff([f["time"] for f in frames]), .02))}
    details = {"frames": len(frames), "spans": spans}
    for i, (step, span) in enumerate(zip(plan.steps, spans, strict=True)):
        start, end = span
        skill = skills.get(step["skill"])()
        params = {k: v for k, v in step.items() if k != "skill"}
        # A later call on the same object can supersede this placement.
        superseded = "object" in params and any(other.get("object") == params["object"]
                                                for other in plan.steps[i+1:])
        evidence = EpisodeEvidence(frames[start:end], meta, [] if superseded else frames[-15:])
        checks[f"{i + 1}_{step['skill']}"] = bool(skill.verify(evidence, **params))
    if plan.goal == "stack":
        checks.update(verify_stack(frames, *scene.stack_target(plan.steps if scene.is_pure else None)))
    return AcceptanceReport(all(checks.values()), checks, details)
