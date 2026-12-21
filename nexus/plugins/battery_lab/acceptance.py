"""Preserve the physical verifier and every check from the G2 execution archives."""

from nexus.core.contracts import AcceptanceReport, SkillPlan
from nexus.core.scene_registry import SceneRegistry
from .contracts import STATIONS, legacy_plans


def verify_station(rows: list[dict], plan: SkillPlan, trace: list[dict]) -> AcceptanceReport:
    """Recheck a single station's contact, force and device records."""
    from lab_acceptance import verify_lab

    scene = SceneRegistry().get("battery_" + plan.goal)
    stage, = legacy_plans(plan, scene)
    complete = (bool(rows) and [item["step"] for item in trace] == stage["steps"]
                and all(item.get("completed") and 0 <= item["start_tick"] < item["end_tick"] <= len(rows)
                        for item in trace))
    if not complete:
        return AcceptanceReport(False, {"plan_executed": False})
    checks, measurements = verify_lab(rows, stage, trace)
    checks = {key: bool(value) for key, value in checks.items()}
    return AcceptanceReport(all(checks.values()), {"plan_executed": True, **checks}, measurements)


def from_legacy_report(report: dict) -> AcceptanceReport:
    """Never turn a rejected episode or a failed subtask into an accepted bundle."""
    checks = dict(report["checks"])
    if "stages" in report or "five_verified_stages" in checks:
        checks["station_order"] = [s["goal"] for s in report.get("stages", [])] == list(STATIONS)
    for stage in report.get("stages", []):
        goal = stage["goal"]
        checks[f"{goal}.success"] = stage["success"] and bool(stage["checks"])
        checks.update({f"{goal}.{key}": value for key, value in stage["checks"].items()})
    passed = bool(checks) and report["success"] is True and not report.get("error") and all(checks.values())
    return AcceptanceReport(passed, checks, report)
