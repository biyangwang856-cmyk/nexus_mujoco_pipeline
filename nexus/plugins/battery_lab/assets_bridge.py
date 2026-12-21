"""Admission for the externally supplied battery-lab and G2 bundles."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from nexus import ROOT
from nexus.core.asset_registry import AssetRegistry, drop_test
from nexus.core.contracts import AssetSpec


LAB = (ROOT / "assets/battery-lab").resolve()
G2 = (ROOT / "assets/scene-v2/scene.xml").resolve()


def _read_checked(path: Path, expected: str) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Missing licensed scene asset {path}. See README.md for bundle setup.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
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
        raise ValueError("Expected a file under assets/battery-lab")
    source = _read_checked(path, checksum)
    files = _files(path, source)
    model = mujoco.MjModel.from_xml_string(source.decode("utf-8"), assets=files)
    return model, source, files


def _check_part(spec: AssetSpec, source: bytes, files: dict) -> dict:
    """Use the station's own detachable body as the free-fall specimen."""
    from lab_scene import detached_tip

    asset = ET.fromstring(source)
    if spec.id == "pipette_tip":
        detached_tip(asset.find(".//body[@name='pipette']"), asset.find("worldbody"))
    body = asset.find(f".//body[@name='{spec.metadata['body']}']")
    body.set("name", spec.id)
    isolated = ET.Element("mujoco")
    for tag in ("compiler", "asset", "default"):
        isolated.extend(asset.findall(tag))
    ET.SubElement(isolated, "worldbody").append(body)
    model = mujoco.MjSpec.from_string(ET.tostring(isolated, encoding="unicode"), assets=files)
    return drop_test(model, spec.id)


def validate_asset(spec: AssetSpec) -> dict:
    """Check pinned source XML, named model body and any auxiliary fixture files."""
    metadata = spec.metadata
    if not spec.mjcf or not all(k in metadata for k in ("body", "sha256")):
        raise ValueError(f"{spec.id}: expected an MJCF, body and SHA-256")
    details = {}
    if spec.kind == "robot":
        if spec.id != "g2crsb90d" or (ROOT / spec.mjcf).resolve() != G2:
            raise ValueError("Expected the registered G2 scene-v2 bundle")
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


def validate_all_assets(registry: AssetRegistry | None = None) -> dict[str, dict]:
    """Compile every registered lab instrument and part without requiring the G2 bundle."""
    registry = registry or AssetRegistry()
    return {spec.id: validate_asset(spec) for spec in registry.list()
            if spec.kind != "robot" and spec.metadata.get("plugin") == "battery_lab"}
