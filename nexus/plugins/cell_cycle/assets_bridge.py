"""Admission bridge for the pinned 167-file G2/O6 cell-cycle capture bundle."""
from __future__ import annotations

from pathlib import Path

from nexus import ROOT, enable_legacy_imports
from nexus.core.contracts import AssetSpec

DEFAULT_SOURCE = (ROOT / "assets/cell-cycle").resolve()
MANIFEST = (ROOT / "cell_cycle/source.sha256").resolve()


def resolve_source(source: Path | str | None = None) -> Path:
    return Path(source).resolve() if source else DEFAULT_SOURCE


def validate_bundle(source: Path | str | None = None) -> dict:
    """Verify all 167 pinned scene, mesh, texture, timeline, and meter files."""
    enable_legacy_imports()
    from cell_cycle.source import verify

    target = resolve_source(source)
    if not target.is_dir():
        raise FileNotFoundError(
            f"Missing licensed G2/O6 cell-cycle bundle at {target}. "
            f"Place the 167 files listed in {MANIFEST} there (see docs/cell-cycle.md)."
        )
    return verify(target)


def validate_asset(spec: AssetSpec, source: Path | str | None = None) -> dict:
    """Validate a cell-cycle asset against the pinned SHA-256 manifest."""
    metadata = spec.metadata
    if not spec.mjcf or "sha256" not in metadata:
        raise ValueError(f"{spec.id}: expected an MJCF path and pinned scene sha256")
    checks = validate_bundle(source)
    if checks["scene_sha256"] != metadata["sha256"]:
        raise ValueError(f"{spec.id}: scene.xml SHA-256 mismatch")
    return {
        "id": spec.id,
        "sha256": checks["scene_sha256"],
        "timeline_sha256": checks["files"].get("timeline.npz"),
        "verified_files": len(checks["files"]),
        "manifest": str(MANIFEST),
    }
