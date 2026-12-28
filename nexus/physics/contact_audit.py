"""Compile-time MuJoCo contact-mixing, bitmask, and engine-precision auditor (L1).

Replicates MuJoCo's exact ``mj_contactParam`` mixing rules statically on any compiled
``MjModel`` so silent physical defects are caught *before* simulation starts:
- Un-tightened ``ccd_tolerance`` (e.g., default 1e-6 causing 9 mm convex false penetrations)
- Disabled ``multiccd`` (single-point tipping on flat faces and sub-millimeter discs)
- Silent soft-contact dilution (e.g., 4 ms object hitting default 20 ms bench -> 12 ms)
- Numerically unstable ``solref[0] < 2.5 * timestep`` ringing
- Sub-millimeter thin-body tunneling (effective ``solimp.width`` exceeding body thickness)
- Bitwise collision mask blind spots (e.g., ``contype=2, conaffinity=5`` where ``2 & 5 == 0``)
- Artificial super-sticky friction exceeding realistic physical ceilings
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from .registry import PhysicsLibrary


@dataclass(frozen=True)
class ContactMixResult:
    geom1: str
    geom2: str
    can_collide: bool
    condim: int
    friction: tuple[float, float, float]
    solref: tuple[float, float]
    solimp: tuple[float, float, float, float, float]
    winner: str  # "geom1", "geom2", or "mixed"


@dataclass(frozen=True)
class PhysicsAuditReport:
    passed: bool
    engine: dict[str, Any]
    blockers: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    thin_geoms: list[dict[str, Any]] = field(default_factory=list)
    contact_samples: list[dict[str, Any]] = field(default_factory=list)

    def format_text(self) -> str:
        lines = [
            f"L1 Physics Audit: {'PASS' if self.passed else 'FAIL'} "
            f"(blockers={len(self.blockers)}, warnings={len(self.warnings)})",
            f"  engine: mj={self.engine.get('mujoco_version')} dt={self.engine.get('timestep_s')}s "
            f"ccd_tol={self.engine.get('ccd_tolerance')} multiccd={self.engine.get('multiccd')} "
            f"cone={self.engine.get('cone')}",
        ]
        for b in self.blockers:
            lines.append(f"  BLOCKER [{b['code']}] {b['message']}")
        for w in self.warnings:
            lines.append(f"  WARN    [{w['code']}] {w['message']}")
        return "\n".join(lines)


def _geom_name(model: mj.MjModel, gid: int) -> str:
    return model.geom(gid).name or f"geom_{gid}"


def _body_name(model: mj.MjModel, bid: int) -> str:
    return model.body(bid).name or f"body_{bid}"


def _is_colliding(model: mj.MjModel, gid: int) -> bool:
    return bool(int(model.geom_contype[gid]) != 0 or int(model.geom_conaffinity[gid]) != 0)


def _geom_min_thickness(model: mj.MjModel, gid: int) -> float | None:
    """Estimate full minimum physical thickness [m] of a colliding geom (None for infinite planes)."""
    gtype = int(model.geom_type[gid])
    if gtype == mj.mjtGeom.mjGEOM_PLANE:
        return None
    sz = model.geom_size[gid]
    if gtype == mj.mjtGeom.mjGEOM_BOX:
        return float(2.0 * np.min(sz))
    if gtype == mj.mjtGeom.mjGEOM_CYLINDER:
        return float(2.0 * min(sz[0], sz[1]))
    if gtype == mj.mjtGeom.mjGEOM_SPHERE:
        return float(2.0 * sz[0])
    if gtype == mj.mjtGeom.mjGEOM_CAPSULE:
        return float(2.0 * sz[0])
    if gtype == mj.mjtGeom.mjGEOM_ELLIPSOID:
        return float(2.0 * np.min(sz))
    if gtype == mj.mjtGeom.mjGEOM_MESH:
        half = model.geom_aabb[gid, 3:]
        if np.all(half > 0):
            return float(2.0 * np.min(half))
    return None


def _is_free_body(model: mj.MjModel, bid: int) -> bool:
    root = int(model.body_rootid[bid])
    jnum = int(model.body_jntnum[root])
    if jnum <= 0:
        return False
    jadr = int(model.body_jntadr[root])
    return int(model.jnt_type[jadr]) == mj.mjtJoint.mjJNT_FREE


def mix_contact_params(model: mj.MjModel, geom_a: int, geom_b: int) -> ContactMixResult:
    """Compute exact MuJoCo ``mj_contactParam`` effective contact parameters for geom pair (geom_a, geom_b)."""
    c1, a1 = int(model.geom_contype[geom_a]), int(model.geom_conaffinity[geom_a])
    c2, a2 = int(model.geom_contype[geom_b]), int(model.geom_conaffinity[geom_b])
    can_collide = bool(((c1 & a2) != 0) or ((c2 & a1) != 0))

    p1, p2 = int(model.geom_priority[geom_a]), int(model.geom_priority[geom_b])
    if p1 > p2:
        winner = "geom1"
        condim = int(model.geom_condim[geom_a])
        fric = tuple(float(x) for x in model.geom_friction[geom_a])
        solref = tuple(float(x) for x in model.geom_solref[geom_a])
        solimp = tuple(float(x) for x in model.geom_solimp[geom_a])
    elif p2 > p1:
        winner = "geom2"
        condim = int(model.geom_condim[geom_b])
        fric = tuple(float(x) for x in model.geom_friction[geom_b])
        solref = tuple(float(x) for x in model.geom_solref[geom_b])
        solimp = tuple(float(x) for x in model.geom_solimp[geom_b])
    else:
        winner = "mixed"
        condim = max(int(model.geom_condim[geom_a]), int(model.geom_condim[geom_b]))
        fric = tuple(float(max(model.geom_friction[geom_a, i], model.geom_friction[geom_b, i])) for i in range(3))
        solmix = getattr(model, "geom_solmix", None)
        if solmix is not None:
            m1, m2 = float(solmix[geom_a]), float(solmix[geom_b])
            w1 = m1 / (m1 + m2) if (m1 + m2 > 1e-12) else 0.5
        else:
            w1 = 0.5
        w2 = 1.0 - w1
        solref = tuple(float(w1 * model.geom_solref[geom_a, i] + w2 * model.geom_solref[geom_b, i]) for i in range(2))
        solimp = tuple(float(w1 * model.geom_solimp[geom_a, i] + w2 * model.geom_solimp[geom_b, i]) for i in range(5))

    return ContactMixResult(
        geom1=_geom_name(model, geom_a),
        geom2=_geom_name(model, geom_b),
        can_collide=can_collide,
        condim=condim,
        friction=(round(fric[0], 5), round(fric[1], 5), round(fric[2], 5)),
        solref=(round(solref[0], 6), round(solref[1], 4)),
        solimp=tuple(round(x, 6) for x in solimp),  # type: ignore[arg-type]
        winner=winner,
    )


def _multiccd_enabled(model: mj.MjModel) -> bool:
    enbl_bit = getattr(mj.mjtEnableBit, "mjENBL_MULTICCD", None)
    if enbl_bit is not None:
        return bool(int(model.opt.enableflags) & int(enbl_bit))
    dsbl_bit = getattr(mj.mjtDisableBit, "mjDSBL_MULTICCD", None)
    if dsbl_bit is not None:
        return not bool(int(model.opt.disableflags) & int(dsbl_bit))
    return True


def audit_compiled_physics(
    model_or_xml: mj.MjModel | Path | str,
    *,
    library: PhysicsLibrary | None = None,
    thresholds: dict[str, Any] | None = None,
) -> PhysicsAuditReport:
    """Run full compile-time L1 physics audit on a compiled MuJoCo model or XML file."""
    model = (
        model_or_xml
        if isinstance(model_or_xml, mj.MjModel)
        else mj.MjModel.from_xml_path(str(model_or_xml))
    )
    lib = library or PhysicsLibrary()
    cfg = dict(lib.engine().get("audit_thresholds", {}))
    if thresholds:
        cfg.update(thresholds)

    max_dt = float(cfg.get("max_timestep_s", 0.0005))
    max_ccd = float(cfg.get("max_ccd_tolerance", 1e-9))
    req_multiccd = bool(cfg.get("require_multiccd", True))
    min_solref_factor = float(cfg.get("min_solref_timeconst_factor", 2.5))
    max_eff_solref = float(cfg.get("max_effective_solref_s", 0.006))
    thin_thresh = float(cfg.get("thin_geom_threshold_m", 0.001))
    max_thin_ratio = float(cfg.get("max_thin_width_ratio", 0.35))
    max_mu = float(cfg.get("max_realistic_friction", 1.2))

    dt = float(model.opt.timestep)
    ccd_tol = float(getattr(model.opt, "ccd_tolerance", 1e-6))
    multiccd = _multiccd_enabled(model)
    cone_name = "elliptic" if int(model.opt.cone) == int(mj.mjtCone.mjCONE_ELLIPTIC) else "pyramidal"
    gravity = [round(float(x), 4) for x in model.opt.gravity]

    engine_info = {
        "mujoco_version": mj.__version__,
        "timestep_s": dt,
        "ccd_tolerance": ccd_tol,
        "multiccd": multiccd,
        "cone": cone_name,
        "gravity": gravity,
        "noslip_iterations": int(model.opt.noslip_iterations),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
    }

    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # 1. Engine precision checks
    if abs(float(np.linalg.norm(model.opt.gravity)) - 9.81) > 0.2:
        blockers.append({"code": "gravity", "message": f"Non-Earth gravity {gravity}"})
    if dt > max_dt + 1e-12:
        warnings.append({
            "code": "timestep",
            "message": f"Timestep {dt*1000:.2f} ms exceeds L1 target {max_dt*1000:.2f} ms",
        })
    if ccd_tol > max_ccd:
        blockers.append({
            "code": "ccd_tolerance",
            "message": f"ccd_tolerance={ccd_tol:.2e} > {max_ccd:.2e} (risk of false convex-mesh penetration)",
        })
    if req_multiccd and not multiccd:
        blockers.append({
            "code": "multiccd_disabled",
            "message": "multiccd flag is disabled (flat faces and thin discs fall back to single-point contact)",
        })
    if cone_name != "elliptic":
        warnings.append({
            "code": "pyramidal_cone",
            "message": "Friction cone is pyramidal instead of isotropic elliptic",
        })

    # 2. Classify colliding geoms
    col_geoms = [g for g in range(model.ngeom) if _is_colliding(model, g)]
    static_support_geoms = [
        g for g in col_geoms
        if int(model.body_rootid[model.geom_bodyid[g]]) == 0
        and int(model.geom_type[g]) != mj.mjtGeom.mjGEOM_PLANE
    ]
    free_geoms = [g for g in col_geoms if _is_free_body(model, int(model.geom_bodyid[g]))]
    articulated_geoms = [
        g for g in col_geoms
        if int(model.body_rootid[model.geom_bodyid[g]]) != 0
        and not _is_free_body(model, int(model.geom_bodyid[g]))
    ]

    # 3. Single-geom bitmask self-collision blind spots on articulated kinematic trees (e.g., 2 & 5 == 0)
    self_blind_spots = []
    for g in articulated_geoms:
        c, a = int(model.geom_contype[g]), int(model.geom_conaffinity[g])
        if (c & a) == 0:
            self_blind_spots.append({
                "geom": _geom_name(model, g),
                "body": _body_name(model, int(model.geom_bodyid[g])),
                "contype": c,
                "conaffinity": a,
            })
    if self_blind_spots:
        blockers.append({
            "code": "self_collision_bitmask_zero",
            "message": f"{len(self_blind_spots)} articulated geom(s) have (contype & conaffinity)==0 "
                       f"(self-collision disabled): {[x['geom'] for x in self_blind_spots[:6]]}",
            "items": self_blind_spots,
        })

    # 4. Unstable stiff solref & unrealistic friction per colliding geom
    ringing_geoms = []
    glue_geoms = []
    thin_geoms_info = []
    for g in col_geoms:
        sr0 = float(model.geom_solref[g, 0])
        if sr0 > 0 and sr0 < min_solref_factor * dt:
            ringing_geoms.append({"geom": _geom_name(model, g), "solref_ms": round(sr0 * 1000.0, 3)})
        mu0 = float(model.geom_friction[g, 0])
        if mu0 > max_mu:
            glue_geoms.append({"geom": _geom_name(model, g), "mu": round(mu0, 3)})
        thick = _geom_min_thickness(model, g)
        if thick is not None and thick <= thin_thresh:
            thin_geoms_info.append({
                "geom": _geom_name(model, g),
                "body": _body_name(model, int(model.geom_bodyid[g])),
                "thickness_mm": round(thick * 1000.0, 4),
                "solimp_width_mm": round(float(model.geom_solimp[g, 2]) * 1000.0, 4),
                "solref_ms": round(sr0 * 1000.0, 3),
                "priority": int(model.geom_priority[g]),
            })

    if ringing_geoms:
        warnings.append({
            "code": "unstable_solref",
            "message": f"{len(ringing_geoms)} geom(s) have solref[0] < {min_solref_factor}*dt "
                       f"({min_solref_factor*dt*1000:.2f} ms): {ringing_geoms[:6]}",
            "items": ringing_geoms,
        })
    if glue_geoms:
        warnings.append({
            "code": "high_friction",
            "message": f"{len(glue_geoms)} geom(s) exceed realistic friction ceiling mu={max_mu}: {glue_geoms[:6]}",
            "items": glue_geoms,
        })

    # 5. Pairwise contact-mixing audit: (free_geoms x static_support_geoms) & (thin_geoms x partner geoms)
    dilutions = []
    thin_tunneling = []
    contact_samples = []
    # Sample representative partners (static supports + up to 16 articulated contact geoms)
    partners = static_support_geoms + articulated_geoms[:16]
    seen_pairs: set[tuple[int, int]] = set()
    for geom_a in free_geoms:
        thick1 = _geom_min_thickness(model, geom_a)
        for geom_b in partners:
            key = (min(geom_a, geom_b), max(geom_a, geom_b))
            if key in seen_pairs or geom_a == geom_b:
                continue
            seen_pairs.add(key)
            mix = mix_contact_params(model, geom_a, geom_b)
            if not mix.can_collide:
                continue
            if len(contact_samples) < 25:
                contact_samples.append({
                    "pair": [mix.geom1, mix.geom2],
                    "winner": mix.winner,
                    "condim": mix.condim,
                    "mu": mix.friction[0],
                    "solref_ms": round(mix.solref[0] * 1000.0, 3),
                    "solimp_width_mm": round(mix.solimp[2] * 1000.0, 4),
                })
            if mix.solref[0] > max_eff_solref:
                dilutions.append({
                    "pair": [mix.geom1, mix.geom2],
                    "geom1_solref_ms": round(float(model.geom_solref[geom_a, 0]) * 1000.0, 2),
                    "geom2_solref_ms": round(float(model.geom_solref[geom_b, 0]) * 1000.0, 2),
                    "effective_solref_ms": round(mix.solref[0] * 1000.0, 2),
                    "winner": mix.winner,
                })
            if thick1 is not None and thick1 <= thin_thresh:
                eff_w = mix.solimp[2]
                if eff_w > max_thin_ratio * thick1:
                    thin_tunneling.append({
                        "pair": [mix.geom1, mix.geom2],
                        "thickness_mm": round(thick1 * 1000.0, 4),
                        "effective_width_mm": round(eff_w * 1000.0, 4),
                        "ratio": round(eff_w / thick1, 2),
                        "winner": mix.winner,
                    })

    if dilutions:
        blockers.append({
            "code": "soft_contact_dilution",
            "message": f"{len(dilutions)} contact pair(s) diluted to soft solref > {max_eff_solref*1000:.1f} ms "
                       f"(worst: {dilutions[0]['pair']} -> {dilutions[0]['effective_solref_ms']} ms)",
            "items": dilutions[:10],
        })
    if thin_tunneling:
        blockers.append({
            "code": "thin_body_tunneling",
            "message": f"{len(thin_tunneling)} thin-body pair(s) have effective solimp.width > "
                       f"{max_thin_ratio:.2f}*thickness (worst: {thin_tunneling[0]['pair']} "
                       f"width={thin_tunneling[0]['effective_width_mm']} mm vs h={thin_tunneling[0]['thickness_mm']} mm)",
            "items": thin_tunneling[:10],
        })

    return PhysicsAuditReport(
        passed=not blockers,
        engine=engine_info,
        blockers=blockers,
        warnings=warnings,
        thin_geoms=thin_geoms_info,
        contact_samples=contact_samples,
    )
