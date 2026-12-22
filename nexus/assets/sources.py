"""Admission for the externally supplied battery-lab and G2 bundles."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from nexus.core.errors import ValidationError
from nexus import ROOT
from nexus.core.contracts import AssetSpec


LAB = (ROOT / "assets/battery-lab").resolve()
G2 = (ROOT / "assets/scene-v2/scene.xml").resolve()


def _read_checked(path: Path, expected: str) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Missing licensed scene asset {path}. See README.md for bundle setup.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValidationError(f"SHA-256 mismatch for {path}")
    return data


def _files(path: Path, source: bytes) -> dict[str, bytes]:
    """Build a MuJoCo VFS including nested .inc files and their own dependencies."""
    advanced = LAB / "advanced"
    checks = json.loads((advanced / "source-assets.json").read_text()) if path.is_relative_to(advanced) else {}
    assets = {}

    def add(xml: bytes, folder: Path):
        for node in ET.fromstring(xml).iter():
            if "file" not in node.attrib:
                continue
            child = (folder / node.attrib["file"]).resolve()
            key = child.relative_to(path.parent).as_posix()
            if key not in assets:
                if checks:
                    assets[key] = _read_checked(child, checks[child.relative_to(advanced).as_posix()])
                else:
                    assets[key] = child.read_bytes()
                if node.tag == "include":
                    add(assets[key], child.parent)

    add(source, path.parent)
    return assets


def _compile(filename: str, checksum: str) -> tuple[mujoco.MjModel, bytes, dict]:
    path = (ROOT / filename).resolve()
    if not path.is_relative_to(LAB):
        raise ValidationError("Expected a file under assets/battery-lab")
    source = _read_checked(path, checksum)
    files = _files(path, source)
    model = mujoco.MjModel.from_xml_string(source.decode("utf-8"), assets=files)
    return model, source, files


def _check_part(spec: AssetSpec, source: bytes, files: dict) -> dict:
    """Use the station's own detachable body as the free-fall specimen."""
    from .asset_registry import drop_test

    asset = ET.fromstring(source)
    if spec.id == "pipette_tip":
        from lab_scene import detached_tip
        detached_tip(asset.find(".//body[@name='pipette']"), asset.find("worldbody"))
    body = asset.find(f".//body[@name='{spec.metadata['body']}']")
    body.set("name", spec.id)
    isolated = ET.Element("mujoco")
    for tag in ("compiler", "asset", "default"):
        isolated.extend(asset.findall(tag))
    ET.SubElement(isolated, "worldbody").append(body)
    model = mujoco.MjSpec.from_string(ET.tostring(isolated, encoding="unicode"), assets=files)
    return drop_test(model, spec.id)


def validate_lab_asset(spec: AssetSpec) -> dict:
    """Check pinned source XML, named model body and any auxiliary fixture files."""
    metadata = spec.metadata
    if not spec.mjcf or not all(k in metadata for k in ("body", "sha256")):
        raise ValidationError(f"{spec.id}: expected an MJCF, body and SHA-256")
    details = {}
    if spec.kind == "robot":
        if spec.id != "g2crsb90d" or (ROOT / spec.mjcf).resolve() != G2:
            raise ValidationError("Expected the registered G2 scene-v2 bundle")
        source = _read_checked(G2, metadata["sha256"])
        model = mujoco.MjModel.from_xml_path(str(G2))
    else:
        model, source, files = _compile(spec.mjcf, metadata["sha256"])
        details["dependencies"] = len(files)
        for filename, checksum in metadata.get("related_mjcf", {}).items():
            _compile(filename, checksum)
        if spec.kind == "object":
            details.update(_check_part(spec, source, files))
    model.body(metadata["body"])
    return {"id": spec.id, "sha256": sha256(source).hexdigest(), "nbody": model.nbody,
            "ngeom": model.ngeom, "nq": model.nq, **details}


DEFAULT_SOURCE = (ROOT / "assets/cell-cycle").resolve()
MANIFEST = (ROOT / "cell_cycle/source.sha256").resolve()


def resolve_source(source: Path | str | None = None) -> Path:
    return Path(source).resolve() if source else DEFAULT_SOURCE


def validate_bundle(source: Path | str | None = None) -> dict:
    """Verify all 167 pinned scene, mesh, texture, timeline, and meter files."""
    from cell_cycle.source import verify

    target = resolve_source(source)
    if not target.is_dir():
        raise FileNotFoundError(
            f"Missing licensed G2/O6 cell-cycle bundle at {target}. "
            f"Place the 167 files listed in {MANIFEST} there (see docs/cell-cycle.md)."
        )
    return verify(target)


def validate_capture_asset(spec: AssetSpec, source: Path | str | None = None) -> dict:
    """Validate a cell-cycle asset against the pinned SHA-256 manifest."""
    metadata = spec.metadata
    if not spec.mjcf or "sha256" not in metadata:
        raise ValidationError(f"{spec.id}: expected an MJCF path and pinned scene sha256")
    checks = validate_bundle(source)
    if checks["scene_sha256"] != metadata["sha256"]:
        raise ValidationError(f"{spec.id}: scene.xml SHA-256 mismatch")
    return {
        "id": spec.id,
        "sha256": checks["scene_sha256"],
        "timeline_sha256": checks["files"].get("timeline.npz"),
        "verified_files": len(checks["files"]),
        "manifest": str(MANIFEST),
    }
