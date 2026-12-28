"""L1 Unified XML Physics Standardizer (applies engine, rigid-bench, and thin-body contracts).

Strictly preserves every native geometry shape, size, and position while upgrading solver
precision (``ccd_tolerance=1e-10``, ``multiccd=enable``, ``cone=elliptic``, ``timestep=0.0005``),
eliminating 20 ms default bench soft-contact dilution, and protecting sub-millimeter thin bodies
from tunneling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .contact_audit import _geom_min_thickness, _is_colliding
from .registry import PhysicsLibrary


def _fmt(vals: list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{float(v):g}" for v in vals)


def apply_l1_physics_xml(
    src_xml: Path | str,
    dst_xml: Path | str | None = None,
    *,
    library: PhysicsLibrary | None = None,
    override_timestep: bool = True,
    fix_static_supports: bool = True,
    fix_thin_bodies: bool = True,
    enable_self_collision: bool = False,
    cap_unrealistic_friction: bool = False,
) -> dict[str, Any]:
    """Apply L1 physics contracts from ``library/physics/`` to a compiled scene XML.

    Returns a summary dict of every modification applied (never alters geom shapes or sizes).
    """
    lib = library or PhysicsLibrary()
    eng = lib.engine()
    opt_cfg = eng["option"]
    flags_cfg = eng.get("flags", {})
    bench_mat = lib.material("lab_bench")
    thin_cfg = lib.thin_body_policy()
    max_mu = float(eng.get("audit_thresholds", {}).get("max_realistic_friction", 1.2))

    src_path = Path(src_xml)
    out_path = Path(dst_xml) if dst_xml is not None else src_path

    # Compile once read-only to measure true physical thicknesses of all geoms (including meshes).
    probe_model = mj.MjModel.from_xml_path(str(src_path))
    thin_thresh = float(thin_cfg["thickness_threshold_m"])
    thin_names: dict[str, float] = {}
    thin_indices: dict[int, float] = {}
    static_support_names: set[str] = set()
    max_existing_prio = int(probe_model.geom_priority.max()) if probe_model.ngeom > 0 else 0
    thin_priority = max(max_existing_prio + 1, int(thin_cfg["min_priority"]))

    for g in range(probe_model.ngeom):
        if not _is_colliding(probe_model, g):
            continue
        gname = probe_model.geom(g).name
        if gname and int(probe_model.body_rootid[probe_model.geom_bodyid[g]]) == 0:
            if int(probe_model.geom_type[g]) != mj.mjtGeom.mjGEOM_PLANE:
                static_support_names.add(gname)
        thick = _geom_min_thickness(probe_model, g)
        if thick is not None and thick <= thin_thresh:
            thin_indices[g] = thick
            if gname:
                thin_names[gname] = thick

    tree = ET.parse(src_path)
    root = tree.getroot()

    # 1. Inject standardized <option> & <flag multiccd="enable"/>
    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(0, option)
    if override_timestep:
        option.set("timestep", str(opt_cfg["timestep"]))
    option.set("gravity", _fmt(opt_cfg["gravity"]))
    option.set("integrator", str(opt_cfg["integrator"]))
    option.set("cone", str(opt_cfg["cone"]))
    option.set("solver", str(opt_cfg["solver"]))
    option.set("iterations", str(opt_cfg["iterations"]))
    option.set("tolerance", str(opt_cfg["tolerance"]))
    option.set("ccd_tolerance", str(opt_cfg["ccd_tolerance"]))
    option.set("noslip_iterations", str(opt_cfg["noslip_iterations"]))
    option.set("impratio", str(opt_cfg["impratio"]))

    flag = option.find("flag")
    if flag is None:
        flag = ET.SubElement(option, "flag")
    for k, v in flags_cfg.items():
        flag.set(str(k), str(v))

    # 2. Enforce realistic rigid root <default><geom .../></default> so NO named or unnamed geom
    # silently inherits MuJoCo's spongy 20 ms / 1.0 mm default contact impedance.
    if fix_static_supports:
        default_el = root.find("default")
        if default_el is None:
            default_el = ET.Element("default")
            root.insert(1, default_el)
        def_geom = default_el.find("geom")
        if def_geom is None:
            def_geom = ET.SubElement(default_el, "geom")
        if not def_geom.get("condim"):
            def_geom.set("condim", str(bench_mat["condim"]))
        def_geom.set("solref", _fmt(bench_mat["solref"]))
        def_geom.set("solimp", _fmt(bench_mat["solimp"]))

    # 3. Apply explicit rigid benchtop solref/solimp & thin-body stabilization on XML <geom> tags
    supports_updated: list[str] = []
    thin_updated: list[str] = []
    friction_capped: list[str] = []
    self_col_fixed: list[str] = []

    if enable_self_collision:
        for elem in root.iter("geom"):
            ct_str, ca_str = elem.get("contype"), elem.get("conaffinity")
            if ct_str is not None or ca_str is not None:
                ct = int(ct_str) if ct_str is not None else 1
                ca = int(ca_str) if ca_str is not None else 1
                if ct != 0 and ca != 0 and (ct & ca) == 0:
                    elem.set("conaffinity", str(ca | ct))
                    self_col_fixed.append(elem.get("name") or "<default/unnamed>")

    worldbody = root.find("worldbody")
    wb_geoms = list(worldbody.iter("geom")) if worldbody is not None else []
    use_index_match = len(wb_geoms) == probe_model.ngeom

    for idx, elem in enumerate(wb_geoms):
        gname = elem.get("name", "")
        if fix_static_supports and gname in static_support_names:
            elem.set("condim", str(bench_mat["condim"]))
            elem.set("solref", _fmt(bench_mat["solref"]))
            elem.set("solimp", _fmt(bench_mat["solimp"]))
            supports_updated.append(gname)

        h = thin_names.get(gname) if gname else None
        if h is None and use_index_match and idx in thin_indices:
            h = thin_indices[idx]
        if fix_thin_bodies and h is not None:
            width = min(h * float(thin_cfg["solimp_width_fraction"]), float(thin_cfg["solimp_width_max_m"]))
            solimp = [
                float(thin_cfg["solimp_dmin"]),
                float(thin_cfg["solimp_dmax"]),
                width,
                float(thin_cfg["solimp_midpoint"]),
                float(thin_cfg["solimp_power"]),
            ]
            elem.set("condim", str(thin_cfg["condim"]))
            elem.set("solref", _fmt(thin_cfg["solref"]))
            elem.set("solimp", _fmt(solimp))
            cur_prio = int(elem.get("priority", "0"))
            elem.set("priority", str(max(cur_prio, thin_priority)))
            thin_updated.append(gname or f"geom_{idx}")

        if cap_unrealistic_friction and elem.get("friction"):
            parts = [float(x) for x in elem.get("friction", "").split()]
            if parts and parts[0] > max_mu:
                parts[0] = max_mu
                elem.set("friction", _fmt(parts))
                friction_capped.append(gname or f"geom_{idx}")

    tree.write(out_path, encoding="utf-8")
    return {
        "output_xml": str(out_path),
        "timestep": opt_cfg["timestep"] if override_timestep else probe_model.opt.timestep,
        "ccd_tolerance": opt_cfg["ccd_tolerance"],
        "multiccd": flags_cfg.get("multiccd"),
        "supports_updated": supports_updated,
        "thin_updated": thin_updated,
        "self_col_fixed": self_col_fixed,
        "friction_capped": friction_capped,
    }
