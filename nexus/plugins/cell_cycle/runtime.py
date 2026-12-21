"""Runtime bridge connecting the V2 EpisodeRunner to the cell_cycle MuJoCo replay/audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nexus import enable_legacy_imports
from nexus.core.contracts import AcceptanceReport, EpisodeBundle, SceneSpec, SkillPlan
from .assets_bridge import resolve_source, validate_bundle
from .contracts import validate_plan


def build_scene(scene: SceneSpec, output: Path, seed: int, plan: SkillPlan) -> tuple[Path, dict]:
    validate_plan(plan, scene)
    source = resolve_source(plan.params.get("source"))
    checks = validate_bundle(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    xml = source / "scene.xml"
    meta = {
        "id": scene.id,
        "robot": scene.robot,
        "goal": scene.goal,
        "plugin": scene.plugin,
        "seed": seed,
        "source": str(source),
        "objects": list(scene.objects),
        "instruments": list(scene.instruments),
        "params": dict(plan.params),
        "cameras": ["workcell", "left_wrist", "right_wrist"],
        "scene_sha256": checks["scene_sha256"],
        "timeline_sha256": checks["files"].get("timeline.npz"),
        "verified_files": len(checks["files"]),
    }
    (output / "scene_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return xml, meta


def load_raw_frames(raw: Path) -> tuple[list[dict], tuple[str, ...], tuple[str, ...]]:
    """Read synchronized 50 Hz observations and actions written by cell_cycle.trajectory.write_raw."""
    spec = json.loads((raw / "control-spec.json").read_text(encoding="utf-8"))
    with np.load(raw / "trajectory.npz", allow_pickle=False) as archive:
        times = archive["time_s"]
        qpos = archive["qpos"]
        ctrl = archive["applied_ctrl"]
        states = archive["state"]
        action_chunks = archive["action_chunk"]
        stages = archive["stage"]
    n = len(action_chunks)
    frames = [
        {
            "time": float(times[i]),
            "stage": int(stages[i]),
            "qpos": qpos[i].tolist(),
            "ctrl": ctrl[i].tolist(),
            "state": states[i].tolist(),
            "action": action_chunks[i, 0].tolist(),
            "phase": f"stage_{int(stages[i])}",
        }
        for i in range(n)
    ]
    return frames, tuple(spec["observation_fields"]), tuple(spec["action_fields"])


def run_episode(scene: SceneSpec, plan: SkillPlan, output: Path, seed: int) -> EpisodeBundle:
    """Execute or audit the 15-stage G2/O6 capture using cell_cycle's exact integrator and verdict."""
    enable_legacy_imports()
    from cell_cycle import replay, trajectory
    from cell_cycle.acceptance import evaluate

    output = Path(output)
    xml, meta = build_scene(scene, output, seed, plan)
    source = Path(meta["source"])
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    trajectory.write_raw(source, raw)
    verdict = evaluate(source)

    mode = plan.params.get("mode", "replay")
    if mode == "import_recording":
        matched = None
        (raw / "replay.json").write_text(json.dumps({"mode": "recording_only", "passed": None}, indent=2) + "\n")
    else:
        report = replay.run(source, raw)
        matched = (
            report.get("passed") is True
            and report.get("timeline_sha256") == meta["timeline_sha256"]
            and report.get("scene_sha256") == meta["scene_sha256"]
        )

    strict_pass = bool(matched is True and verdict["passed"] and verdict["completed"] and not verdict["errors"])
    checks = {
        "bundle_verified": True,
        "all_15_stages_completed": bool(verdict["completed"]),
        "no_audit_errors": not bool(verdict["errors"]),
        "replay_matches": bool(matched is True),
        "strict_physical_acceptance": bool(verdict["passed"]),
    }
    accepted = strict_pass
    acceptance = AcceptanceReport(
        accepted=accepted,
        checks=checks,
        details={
            "mode": mode,
            "review": bool(plan.params.get("review", False)),
            "replay_matches": matched,
            "completed": verdict["completed"],
            "strict_passed": verdict["passed"],
            "errors": verdict["errors"],
        },
    )
    frames, state_names, action_names = load_raw_frames(raw)
    return EpisodeBundle(
        scene_xml=xml,
        robot=scene.robot,
        instruction=plan.instruction or trajectory.INSTRUCTION,
        frames=frames,
        cameras=tuple(meta["cameras"]),
        acceptance=acceptance,
        fps=trajectory.FPS,
        state_names=state_names,
        action_names=action_names,
        action_timing="next_interval",
    )
