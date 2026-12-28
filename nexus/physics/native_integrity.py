"""L1 Native Asset Integrity: SHA256 Source Freeze & Post-Compile MjModel Geometry Fingerprint.

Guards against BOTH on-disk tampering AND silent in-memory geometry mutation after SHA256
verification (e.g., injecting invisible helper collision boxes, adding pad shoes, or scaling an
instrument by 30% during Python scene compilation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class NativeIntegrityReport:
    passed: bool
    asset_name: str
    native_geom_count: int
    compiled_geom_count: int
    mismatches: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def format_text(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        head = (
            f"Native Integrity [{self.asset_name}]: {status} "
            f"(native={self.native_geom_count} geoms, compiled={self.compiled_geom_count} geoms)"
        )
        if not self.mismatches:
            return head
        return "\n".join([head] + [f"  - {m}" for m in self.mismatches])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_source_asset(xml_path: Path | str) -> dict[str, Any]:
    """Compute SHA256 manifest of a native MJCF XML and all locally referenced mesh/include files."""
    xml_file = Path(xml_path).resolve()
    root_dir = xml_file.parent
    tree = ET.parse(xml_file)
    root = tree.getroot()

    meshdir = ""
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        meshdir = compiler.get("meshdir", "")

    files: dict[str, str] = {xml_file.name: _sha256_file(xml_file)}
    missing: list[str] = []

    for elem in root.iter():
        if elem.tag == "include" and elem.get("file"):
            ref = (root_dir / elem.get("file", "")).resolve()
            if ref.is_file():
                files[str(ref.relative_to(root_dir)).replace("\\", "/")] = _sha256_file(ref)
            else:
                missing.append(elem.get("file", ""))
        elif elem.tag == "mesh" and elem.get("file"):
            rel_f = elem.get("file", "")
            cand = (root_dir / meshdir / rel_f).resolve() if meshdir else (root_dir / rel_f).resolve()
            if cand.is_file():
                try:
                    key = str(cand.relative_to(root_dir)).replace("\\", "/")
                except ValueError:
                    key = cand.name
                files[key] = _sha256_file(cand)
            else:
                missing.append(rel_f)

    combined = hashlib.sha256()
    for k in sorted(files):
        combined.update(f"{k}:{files[k]}\n".encode("utf-8"))

    return {
        "xml": str(xml_file),
        "manifest_sha256": combined.hexdigest(),
        "file_count": len(files),
        "files": files,
        "missing": missing,
    }


def _subtree_body_ids(model: mj.MjModel, root_body: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for b in range(model.nbody):
        p = int(model.body_parentid[b])
        if p != b:
            children.setdefault(p, []).append(b)
    out = {root_body}
    stack = [root_body]
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            if ch not in out:
                out.add(ch)
                stack.append(ch)
    return out


def fingerprint_compiled_geoms(
    model: mj.MjModel,
    *,
    root_body_name: str | None = None,
) -> list[dict[str, Any]]:
    """Extract deterministic geometry signatures (type, size, local pos, mesh bounds) from a compiled MjModel."""
    if root_body_name is not None:
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, root_body_name)
        if bid < 0:
            return []
        target_bodies = _subtree_body_ids(model, int(bid))
    else:
        target_bodies = set(range(1, model.nbody))

    records: list[dict[str, Any]] = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b not in target_bodies:
            continue
        gtype = int(model.geom_type[g])
        half_aabb = [round(float(x), 5) for x in model.geom_aabb[g, 3:]]
        size = [round(float(x), 5) for x in model.geom_size[g]]
        pos = [round(float(x), 5) for x in model.geom_pos[g]]
        records.append({
            "name": model.geom(g).name or f"geom_{g}",
            "body": model.body(b).name or f"body_{b}",
            "type": gtype,
            "size": size,
            "half_aabb": half_aabb,
            "pos": pos,
            "colliding": bool(int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0),
        })
    return records


def verify_native_geometry_integrity(
    compiled_model: mj.MjModel,
    native_xml: Path | str,
    compiled_root_body: str,
    *,
    native_root_body: str | None = None,
    size_tol_m: float = 1e-4,
    pos_tol_m: float = 5e-4,
) -> NativeIntegrityReport:
    """Compare compiled subtree geometry against untouched native XML to catch in-memory geom mutations."""
    native_model = mj.MjModel.from_xml_path(str(native_xml))
    native_geoms = fingerprint_compiled_geoms(native_model, root_body_name=native_root_body)
    comp_geoms = fingerprint_compiled_geoms(compiled_model, root_body_name=compiled_root_body)

    mismatches: list[str] = []
    if len(comp_geoms) != len(native_geoms):
        mismatches.append(
            f"geom count changed: native has {len(native_geoms)} geoms, compiled has {len(comp_geoms)} geoms"
        )

    # Pairwise match by sorted structural signature (type + half_aabb + size) to stay invariant to name prefixes.
    def _sig_key(rec: dict[str, Any]) -> tuple:
        return (rec["type"], tuple(rec["half_aabb"]), tuple(rec["size"]))

    nat_sorted = sorted(native_geoms, key=_sig_key)
    cmp_sorted = sorted(comp_geoms, key=_sig_key)
    for idx, (ng, cg) in enumerate(zip(nat_sorted, cmp_sorted)):
        if ng["type"] != cg["type"]:
            mismatches.append(f"geom[{idx}] type changed: native={ng['type']} vs compiled={cg['type']}")
            continue
        aabb_diff = float(np.max(np.abs(np.asarray(ng["half_aabb"]) - np.asarray(cg["half_aabb"]))))
        size_diff = float(np.max(np.abs(np.asarray(ng["size"]) - np.asarray(cg["size"]))))
        if max(aabb_diff, size_diff) > size_tol_m:
            mismatches.append(
                f"geom[{idx}] ({cg['name']}) geometry/scale tampered: "
                f"aabb_diff={aabb_diff*1000:.2f} mm, size_diff={size_diff*1000:.2f} mm"
            )
        if ng["colliding"] != cg["colliding"]:
            mismatches.append(
                f"geom[{idx}] ({cg['name']}) collision flag altered: native={ng['colliding']} vs compiled={cg['colliding']}"
            )
        # Skip root-body placement offset comparison if native_root_body is None and single root moved on table
        if native_root_body is not None:
            pos_diff = float(np.max(np.abs(np.asarray(ng["pos"]) - np.asarray(cg["pos"]))))
            if pos_diff > pos_tol_m:
                mismatches.append(
                    f"geom[{idx}] ({cg['name']}) local position shifted by {pos_diff*1000:.2f} mm"
                )

    return NativeIntegrityReport(
        passed=not mismatches,
        asset_name=compiled_root_body,
        native_geom_count=len(native_geoms),
        compiled_geom_count=len(comp_geoms),
        mismatches=mismatches,
        details={"native_xml": str(native_xml)},
    )
