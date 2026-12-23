"""Evaluate universal physical/kinematic integrity, step evidence, final goal facts and task checks."""
import numpy as np

from nexus.core.contracts import AcceptanceReport, SkillPlan, TaskSpec
from nexus.core.registry import CHECKS
from nexus.core.skill_registry import EpisodeEvidence, SkillRegistry


_DEFAULT_PHYSICS_LIMITS = {
    "max_penetration_m": 0.008,
    "max_external_force": 1e-9,
    "max_joint_limit_excess": 0.025,
    "max_joint_step": 0.35,
    "max_ee_step_m": None,
    "max_tail_object_shift_m": 0.015,
}


def _trajectory_physics_checks(frames: list[dict], meta: dict, tail: list[dict],
                               fps: int, limits: dict) -> tuple[dict[str, bool], dict, list[dict]]:
    """Run domain-agnostic physics & kinematic integrity checks when telemetry is present."""
    checks: dict[str, bool] = {}
    physics_metrics: dict = {}
    kin_metrics: dict = {}
    failed_gates: list[dict] = []
    if not frames:
        return checks, {"physics": physics_metrics, "kinematics": kin_metrics, "failed_gates": failed_gates}, failed_gates

    if any("warnings" in f for f in frames):
        total_warnings = int(sum(int(f.get("warnings", 0)) for f in frames))
        ok = total_warnings == 0
        checks["no_warnings"] = ok
        physics_metrics["warnings"] = total_warnings
        if not ok:
            failed_gates.append({
                "name": "no_warnings", "stage": "trajectory_physics",
                "message": f"Solver recorded {total_warnings} numerical warnings",
                "hint": "Check timestep, contact stiffness, and initial clearances.",
            })

    if any("external_force_max" in f for f in frames):
        max_ext = float(max(float(f.get("external_force_max", 0.0)) for f in frames))
        ok = max_ext <= limits["max_external_force"]
        checks["no_external_force"] = ok
        physics_metrics["max_external_force"] = max_ext
        if not ok:
            failed_gates.append({
                "name": "no_external_force", "stage": "trajectory_physics",
                "message": f"Nonzero injected external force detected ({max_ext:.4g})",
                "hint": "Drive motion purely through native actuators without external wrenches.",
            })

    if any("max_penetration_m" in f for f in frames):
        worst_idx = max(range(len(frames)), key=lambda i: float(frames[i].get("max_penetration_m", 0.0)))
        peak_pen = float(frames[worst_idx].get("max_penetration_m", 0.0))
        worst_pair = frames[worst_idx].get("worst_penetration_pair")
        ok = peak_pen <= limits["max_penetration_m"]
        checks["no_deep_penetration"] = ok
        physics_metrics["peak_penetration_mm"] = round(peak_pen * 1000.0, 4)
        physics_metrics["worst_penetration_pair"] = worst_pair
        if not ok:
            failed_gates.append({
                "name": "no_deep_penetration", "stage": "trajectory_physics",
                "message": f"Peak contact penetration {peak_pen*1000:.2f} mm exceeds {limits['max_penetration_m']*1000:.1f} mm on {worst_pair}",
                "hint": "Reduce approach depth or adjust collision clearances along the path.",
            })

    if any("joint_limit_excess" in f for f in frames):
        max_excess = float(max(float(f.get("joint_limit_excess", 0.0)) for f in frames))
        ok = max_excess <= limits["max_joint_limit_excess"]
        checks["joint_limits"] = ok
        kin_metrics["max_joint_limit_excess"] = round(max_excess, 5)
        if not ok:
            failed_gates.append({
                "name": "joint_limits", "stage": "trajectory_kinematics",
                "message": f"Joint limit exceeded by {max_excess:.4f} rad/m",
                "hint": "Clamp servo targets inside joint ranges with positive margin.",
            })

    if len(frames) >= 2 and all("state" in f for f in frames):
        states = np.asarray([f["state"] for f in frames], dtype=float)
        if states.ndim == 2 and states.shape[1] > 0:
            diffs = np.abs(np.diff(states, axis=0))
            max_step = float(np.max(diffs))
            max_vel = max_step * fps
            max_acc = float(np.max(np.abs(np.diff(states, n=2, axis=0))) * (fps ** 2)) if len(frames) >= 3 else 0.0
            kin_metrics["max_joint_step"] = round(max_step, 5)
            kin_metrics["max_joint_vel"] = round(max_vel, 3)
            kin_metrics["max_joint_acc"] = round(max_acc, 2)
            ee_ok = True
            if all("ee_pos" in f for f in frames):
                ee = np.asarray([f["ee_pos"] for f in frames], dtype=float)
                max_ee_step = float(np.max(np.linalg.norm(np.diff(ee, axis=0), axis=1)))
                kin_metrics["max_ee_step_mm"] = round(max_ee_step * 1000.0, 3)
                ee_limit = limits.get("max_ee_step_m")
                if ee_limit is not None:
                    ee_ok = (max_ee_step <= ee_limit) and bool(np.isfinite(ee).all())
            ok = (max_step <= limits["max_joint_step"]) and ee_ok and bool(np.isfinite(states).all())
            checks["smooth_kinematics"] = ok
            if not ok:
                failed_gates.append({
                    "name": "smooth_kinematics", "stage": "trajectory_kinematics",
                    "message": f"Abrupt motion jump detected (max_joint_step={max_step:.4f}, max_ee_step_mm={kin_metrics.get('max_ee_step_mm')})",
                    "hint": "Limit per-step joint displacement and eliminate discontinuous branch switches.",
                })

    object_names = list((meta or {}).get("objects", {}).keys())
    if object_names and len(tail) >= 2 and all("positions" in f for f in tail):
        shifts = {}
        for obj in object_names:
            if all(obj in f["positions"] for f in tail):
                pts = np.asarray([f["positions"][obj] for f in tail], dtype=float)
                shifts[obj] = round(float(np.max(np.linalg.norm(pts - pts[0], axis=1))) * 1000.0, 4)
        if shifts:
            max_shift_m = max(shifts.values()) / 1000.0
            ok = max_shift_m <= limits["max_tail_object_shift_m"]
            checks["terminal_stability"] = ok
            physics_metrics["tail_shift_mm"] = shifts
            if not ok:
                failed_gates.append({
                    "name": "terminal_stability", "stage": "trajectory_physics",
                    "message": f"Objects still moving at episode tail (max shift {max_shift_m*1000:.2f} mm): {shifts}",
                    "hint": "Ensure objects settle stably after completion with damped contact.",
                })

    return checks, {"physics": physics_metrics, "kinematics": kin_metrics, "failed_gates": failed_gates}, failed_gates


def verify_episode(task: TaskSpec | None, plan: SkillPlan, frames: list[dict], meta: dict,
                   spans: list[tuple[int, int]], skills: SkillRegistry, *, fps: int = 50,
                   strict_physics: bool = True, physics_limits: dict | None = None) -> AcceptanceReport:
    times = [f["time"] for f in frames]
    checks = {"sync": bool(len(times) > 1 and np.allclose(np.diff(times), 1 / fps, rtol=0, atol=1e-8))}
    goals = set(task.goal if task else plan.goal)
    tail = frames[-15:]
    extra_details: dict = {}
    if strict_physics:
        limits = {**_DEFAULT_PHYSICS_LIMITS, **(physics_limits or {})}
        phys_checks, extra_details, _ = _trajectory_physics_checks(frames, meta, tail, fps, limits)
        checks.update(phys_checks)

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
    return AcceptanceReport(
        all(checks.values()),
        checks,
        {"frames": len(frames), "spans": spans, **extra_details},
    )
