"""TrajectoryIngester implementation for verified G2/O6 cell-cycle recordings."""
from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp

from nexus import enable_legacy_imports
from nexus.core.contracts import AcceptanceReport, EpisodeBundle
from nexus.data.ingest_interface import IngestRequest, IngestResult, TrajectoryIngester, register_ingester
from .assets_bridge import validate_bundle
from .runtime import load_raw_frames


@register_ingester("cell_cycle_recording")
class CellCycleRecordingIngester(TrajectoryIngester):
    """Ingest a verified G2/O6 cell-cycle capture bundle into a standard V2 IngestResult."""

    def ingest(self, request: IngestRequest) -> IngestResult:
        enable_legacy_imports()
        from cell_cycle import trajectory
        from cell_cycle.acceptance import evaluate
        from cell_cycle.render import CAMERAS, render_videos

        source = Path(request.source).resolve()
        validate_bundle(source)
        work = Path(mkdtemp(prefix="nexus_cell_cycle_ingest_"))
        raw = work / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        frame_count = trajectory.write_raw(source, raw)
        verdict = evaluate(source)
        videos = {}
        existing = {cam: source / f"{cam}.mp4" for cam in CAMERAS if (source / f"{cam}.mp4").is_file()}
        if len(existing) == len(CAMERAS):
            videos = existing
        else:
            render_videos(source, raw, frames=frame_count, width=640, height=480)
            videos = {cam: raw / f"{cam}.mp4" for cam in CAMERAS}

        frames, state_names, action_names = load_raw_frames(raw)
        acceptance = AcceptanceReport(
            accepted=bool(verdict["completed"] and verdict["passed"] and not verdict["errors"]),
            checks={
                "bundle_verified": True,
                "all_15_stages_completed": bool(verdict["completed"]),
                "no_audit_errors": not bool(verdict["errors"]),
                "strict_physical_acceptance": bool(verdict["passed"]),
            },
            details={"mode": "recording_only", "replay_matches": None, "errors": verdict["errors"]},
        )
        episode = EpisodeBundle(
            scene_xml=source / "scene.xml",
            robot=request.robot or "g2_o6",
            instruction=request.instruction or trajectory.INSTRUCTION,
            frames=frames,
            cameras=CAMERAS,
            acceptance=acceptance,
            fps=request.fps,
            state_names=state_names,
            action_names=action_names,
            action_timing="next_interval",
        )
        return IngestResult(episode=episode, videos=videos)
