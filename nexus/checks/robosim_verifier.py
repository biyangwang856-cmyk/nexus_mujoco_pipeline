"""RoboSimStudio-style counterfactual physics verifier & task gauntlet ported to MuJoCo V3.

Faithfully ports the core Apache-2.0 verification mechanisms from
``robosimstudio_real2sim_agent/physics.py`` and ``robosimstudio_bench/goals/gauntlet.py``
directly onto pure MuJoCo V3 scenes and episodes:

1. ``audit_model_facts`` — static physics & geometry sanity audit:
   - Earth gravity check (within 2% of 9.81 m/s^2)
   - Handled object physical density bounds ([30, 12000] kg/m^3)
   - Hidden static colliders (invisible non-ground props holding objects)
   - Drawn-only visual-vs-collider protrusion (3 mm note / 10 mm fail)
   - Active ties, welds, and kinematic flags on handled objects

2. ``run_robosim_physics_suite`` — counterfactual replay modes:
   - ``written``: baseline control replay with free-flight cheating detection
     (contact-free & not falling at g for >= 10 steps) and finger squeeze force (p50/p95 N)
   - ``frozen``: hold all robot actuators at t=0; nothing free may move (>2 mm note, >5 mm fail)
   - ``open``: arms as written with gripper actuators held open; flags if task still completes
   - ``built``: cap contact sliding friction <= REAL_MU (1.0) and optional arm torque caps
   - ``heavy``: 2.0x mass/inertia stress test on handled objects for grasp margin
   - ``drop``: open gripper at 90% peak carry apex and verify carried objects fall under gravity

3. ``run_task_gauntlet`` — dynamic start & do-nothing floor gates:
   - ``non_trivial_start``: goal must not already be satisfied after initial settling
   - ``do_nothing_floor``: an idle robot held still for 300 steps must not pass acceptance
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from nexus.core.contracts import SkillPlan, TaskSpec
from nexus.core.registry import DEVICES, ROBOTS
from nexus.core.skill_registry import SkillRegistry
from nexus.runtime.acceptance import verify_episode
from nexus.runtime.runner import _observe, _state_channels

GRAVITY = 9.81
REAL_MU = 1.0
HEAVY_SCALE = 2.0
SETTLE_MM = 2.0
PUSHED_MM = 5.0
DRAWN_ONLY_MM = (3.0, 10.0)
DENSITY_BOUNDS = (30.0, 12000.0)
END_MM = 50.0
CARRIED_MM = 20.0
FLIGHT_MM = 5.0
FLIGHT_STEPS = 10
FLOOR_STEPS = 300
HAND_FORCE_MARGIN = 1.25

DEFAULT_MODES: tuple[str, ...] = ("written", "frozen", "open", "built", "heavy", "drop")

# Datasheet-derived optional reference caps (keyed by robot adapter ID when not explicitly overridden).
KNOWN_ARM_TORQUE_NM: dict[str, tuple[float, ...]] = {
    "franka_panda": (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
}
KNOWN_HAND_FORCE_N: dict[str, float] = {
    "franka_panda": 140.0,
}


@dataclass(frozen=True)
class VerifierLine:
    name: str
    ok: bool | None  # True = PASS, False = FAIL, None = NOTE / SKIP
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def format_line(self) -> str:
        word = {True: "PASS", False: "FAIL", None: "NOTE"}[self.ok]
        return f"{word}  {self.name:<18} {self.detail}"


def _body_tree_ids(model: mj.MjModel, root_id: int) -> set[int]:
    """All body IDs in the kinematic subtree rooted at ``root_id``."""
    children: dict[int, list[int]] = {}
    for b in range(model.nbody):
        p = int(model.body_parentid[b])
        if p != b:
            children.setdefault(p, []).append(b)
    out = {root_id}
    stack = [root_id]
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            if ch not in out:
                out.add(ch)
                stack.append(ch)
    return out


def _geom_volume(model: mj.MjModel, geom_id: int) -> float:
    """Approximate solid volume [m^3] of a MuJoCo geom."""
    gtype = int(model.geom_type[geom_id])
    sz = model.geom_size[geom_id]
    if gtype == mj.mjtGeom.mjGEOM_BOX:
        return float(8.0 * sz[0] * sz[1] * sz[2])
    if gtype == mj.mjtGeom.mjGEOM_SPHERE:
        return float((4.0 / 3.0) * np.pi * (sz[0] ** 3))
    if gtype == mj.mjtGeom.mjGEOM_CAPSULE:
        r, half_len = float(sz[0]), float(sz[1])
        return float(np.pi * r * r * (2.0 * half_len) + (4.0 / 3.0) * np.pi * (r ** 3))
    if gtype == mj.mjtGeom.mjGEOM_CYLINDER:
        r, half_len = float(sz[0]), float(sz[1])
        return float(np.pi * r * r * (2.0 * half_len))
    if gtype == mj.mjtGeom.mjGEOM_ELLIPSOID:
        return float((4.0 / 3.0) * np.pi * sz[0] * sz[1] * sz[2])
    if gtype == mj.mjtGeom.mjGEOM_MESH:
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id >= 0:
            adr = int(model.mesh_vertadr[mesh_id])
            num = int(model.mesh_vertnum[mesh_id])
            verts = model.mesh_vert[adr:adr + num]
            if len(verts) >= 4:
                try:
                    return float(ConvexHull(verts).volume)
                except Exception:
                    span = np.ptp(verts, axis=0)
                    return float(np.prod(np.maximum(span, 1e-4)))
    # Fallback to geom AABB box volume if available
    aabb = model.geom_aabb[geom_id]
    half = np.maximum(aabb[3:], 0.0)
    return float(8.0 * half[0] * half[1] * half[2])


def _geom_world_aabb(model: mj.MjModel, data: mj.MjData, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Conservative world-space AABB (min_xyz, max_xyz) of a geom."""
    aabb = model.geom_aabb[geom_id]
    local_center = aabb[:3]
    local_half = np.maximum(aabb[3:], 0.0)
    if float(np.max(local_half)) <= 0.0:
        r = float(model.geom_rbound[geom_id])
        local_half = np.array([r, r, r], dtype=float)
    rot = data.geom_xmat[geom_id].reshape(3, 3)
    world_center = data.geom_xpos[geom_id] + rot @ local_center
    world_half = np.abs(rot) @ local_half
    return world_center - world_half, world_center + world_half


def _is_colliding_geom(model: mj.MjModel, geom_id: int) -> bool:
    return bool(int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0)


def _is_visible_geom(model: mj.MjModel, geom_id: int) -> bool:
    # MuJoCo convention: groups 0, 1, 2 are rendered by default (group 3+ typically collision-only)
    return bool(int(model.geom_group[geom_id]) < 3 and float(model.geom_rgba[geom_id, 3]) > 0.01)


def _object_body_map(model: mj.MjModel, meta: dict) -> dict[str, set[int]]:
    """Map each tracked free object (and dynamic instrument with freejoint) to its body IDs."""
    tracked: dict[str, set[int]] = {}
    for name, info in (meta or {}).get("objects", {}).items():
        body_name = info.get("body", name)
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
        if bid >= 0:
            tracked[name] = _body_tree_ids(model, int(bid))
    for name, info in (meta or {}).get("instruments", {}).items():
        body_name = info.get("body", name)
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
        if bid >= 0:
            jnum = int(model.body_jntnum[bid])
            jadr = int(model.body_jntadr[bid])
            if jnum > 0 and int(model.jnt_type[jadr]) == mj.mjtJoint.mjJNT_FREE:
                tracked[name] = _body_tree_ids(model, int(bid))
    return tracked


def _robot_body_ids(model: mj.MjModel, robot: Any) -> set[int]:
    """Identify robot body IDs via actuators and declared finger bodies."""
    bodies: set[int] = set()
    for act_list in (getattr(robot, "arm_actuators", ()), getattr(robot, "gripper_actuators", ())):
        for aid in act_list:
            trntype = int(model.actuator_trntype[aid])
            if trntype == mj.mjtTrn.mjTRN_JOINT:
                jid = int(model.actuator_trnid[aid, 0])
                bid = int(model.jnt_bodyid[jid])
                bodies.update(_body_tree_ids(model, bid))
                while bid > 0:
                    bodies.add(bid)
                    bid = int(model.body_parentid[bid])
    for bname in getattr(robot, "finger_bodies", ()):
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            bodies.update(_body_tree_ids(model, int(bid)))
    return bodies


def audit_model_facts(scene_xml: Path | str, meta: dict) -> dict[str, Any]:
    """Audit static model physics & geometry facts (RoboSimStudio ``model_facts`` port)."""
    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    adapter_name = meta.get("adapter")
    robot_bodies: set[int] = set()
    if adapter_name:
        adapter_cls = ROBOTS.get(adapter_name)
        robot = adapter_cls(model, data, lambda: None)
        robot_bodies = _robot_body_ids(model, robot)
    else:
        mj.mj_forward(model, data)

    tracked = _object_body_map(model, meta)
    all_tracked_bodies = {b for bs in tracked.values() for b in bs}
    body_to_obj = {b: name for name, bs in tracked.items() for b in bs}

    # 1. Gravity
    g_mag = float(np.linalg.norm(model.opt.gravity))
    gravity_ok = abs(g_mag - GRAVITY) / GRAVITY <= 0.02

    # 2. Per-object mass, volume, density, friction, drawn-only protrusion, kinematic flag
    things_facts: dict[str, dict[str, Any]] = {}
    density_notes: list[str] = []
    drawn_notes: list[str] = []
    drawn_fails: list[str] = []
    kinematic_objs: list[str] = []

    for name, bids in tracked.items():
        mass_kg = float(sum(model.body_mass[b] for b in bids))
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bids]
        col_geoms = [g for g in geoms if _is_colliding_geom(model, g)]
        vis_only = [g for g in geoms if _is_visible_geom(model, g) and not _is_colliding_geom(model, g)]

        vols = [_geom_volume(model, g) for g in col_geoms]
        vol_sum = float(sum(vols))
        vol_max = float(max(vols, default=0.0))
        density = round(mass_kg / vol_sum, 1) if vol_sum > 1e-12 else None
        density_max = round(mass_kg / vol_max, 1) if vol_max > 1e-12 else None

        mus = sorted({round(float(model.geom_friction[g, 0]), 3) for g in col_geoms})
        is_kinematic = any(float(model.body_invweight0[b, 0]) == 0.0 for b in bids)
        if is_kinematic:
            kinematic_objs.append(name)

        # Drawn-only protrusion beyond union of collision AABBs
        protrusion_mm = 0.0
        if col_geoms and vis_only:
            c_mins, c_maxs = zip(*[_geom_world_aabb(model, data, g) for g in col_geoms], strict=True)
            col_lo = np.min(c_mins, axis=0)
            col_hi = np.max(c_maxs, axis=0)
            for vg in vis_only:
                v_lo, v_hi = _geom_world_aabb(model, data, vg)
                over = max(float(np.max(col_lo - v_lo)), float(np.max(v_hi - col_hi)), 0.0) * 1000.0
                protrusion_mm = max(protrusion_mm, over)

        if density is not None and not (DENSITY_BOUNDS[0] <= density <= DENSITY_BOUNDS[1]):
            density_notes.append(f"{name}={density:.0f} kg/m^3")
        if protrusion_mm > DRAWN_ONLY_MM[1]:
            drawn_fails.append(f"{name} ({protrusion_mm:.1f} mm)")
        elif protrusion_mm > DRAWN_ONLY_MM[0]:
            drawn_notes.append(f"{name} ({protrusion_mm:.1f} mm)")

        things_facts[name] = {
            "mass_kg": round(mass_kg, 5),
            "volume_l": round(vol_sum * 1000.0, 5),
            "density": density,
            "density_max": density_max,
            "mu": mus,
            "drawn_only_mm": round(protrusion_mm, 2),
            "kinematic": is_kinematic,
        }

    # 3. Active equality ties / welds on tracked objects
    ties: list[str] = []
    welds: list[str] = []
    for eq in range(model.neq):
        if not bool(model.eq_active0[eq]):
            continue
        eq_type = int(model.eq_type[eq])
        if eq_type not in (mj.mjtEq.mjEQ_WELD, mj.mjtEq.mjEQ_CONNECT):
            continue
        b1, b2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
        o1, o2 = body_to_obj.get(b1), body_to_obj.get(b2)
        if not (o1 or o2):
            continue
        if b1 in robot_bodies or b2 in robot_bodies:
            ties.append(f"{o1 or o2} tied to robot by eq[{eq}]")
        elif o1 != o2:
            welds.append(f"{o1 or o2} welded by eq[{eq}]")

    # 4. Hidden static colliders (invisible non-plane static collision geoms on bodies with no visible geoms)
    body_has_vis: set[int] = {int(model.geom_bodyid[g]) for g in range(model.ngeom) if _is_visible_geom(model, g)}
    hidden_colliders: list[str] = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b in all_tracked_bodies or b in robot_bodies:
            continue
        if int(model.geom_type[g]) == mj.mjtGeom.mjGEOM_PLANE:
            continue
        if _is_colliding_geom(model, g) and not _is_visible_geom(model, g) and b not in body_has_vis:
            gname = model.geom(g).name or f"geom_{g}"
            bname = model.body(b).name or f"body_{b}"
            hidden_colliders.append(f"{bname}/{gname}")

    lines: list[VerifierLine] = [
        VerifierLine(
            "gravity",
            gravity_ok,
            f"|g| = {g_mag:.3f} m/s^2 (Earth {GRAVITY})",
            {"gravity_mag": round(g_mag, 4)},
        ),
        VerifierLine(
            "ties_and_kinematic",
            not (ties or kinematic_objs),
            "no active robot ties or kinematic tracked objects"
            if not (ties or kinematic_objs)
            else "; ".join(ties + [f"{k} is kinematic" for k in kinematic_objs]),
            {"ties": ties, "welds": welds, "kinematic": kinematic_objs},
        ),
        VerifierLine(
            "density",
            True if not density_notes else None,
            "all tracked object densities within [30, 12000] kg/m^3"
            if not density_notes
            else "unusual density: " + ", ".join(density_notes),
            {"density_notes": density_notes},
        ),
        VerifierLine(
            "drawn_only_reach",
            False if drawn_fails else (None if drawn_notes else True),
            "visual meshes match colliders within 3 mm"
            if not (drawn_fails or drawn_notes)
            else "visual protrudes past collider: " + ", ".join(drawn_fails + drawn_notes),
            {"drawn_fails": drawn_fails, "drawn_notes": drawn_notes},
        ),
        VerifierLine(
            "hidden_colliders",
            True if not hidden_colliders else None,
            "no invisible static colliders"
            if not hidden_colliders
            else f"{len(hidden_colliders)} invisible static collider(s): {', '.join(hidden_colliders[:6])}",
            {"hidden_colliders": hidden_colliders},
        ),
    ]

    return {
        "passed": all(line.ok is not False for line in lines),
        "gravity_mag": round(g_mag, 4),
        "things": things_facts,
        "ties": ties,
        "welds": welds,
        "kinematic": kinematic_objs,
        "hidden_colliders": hidden_colliders,
        "lines": [{"name": l.name, "ok": l.ok, "detail": l.detail, "metrics": l.metrics} for l in lines],
    }


def _open_gripper_ctrl(scene_xml: Path | str, adapter_name: str) -> tuple[list[int], np.ndarray]:
    """Query the adapter's native open-gripper actuator targets on a clean model copy."""
    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    adapter_cls = ROBOTS.get(adapter_name)
    robot = adapter_cls(model, data, lambda: None)
    grip_ids = list(getattr(robot, "gripper_actuators", ()))
    if not grip_ids:
        return [], np.zeros(0, dtype=float)
    robot.open_gripper()
    return grip_ids, data.ctrl[grip_ids].copy()


def _make_devices(model: mj.MjModel, data: mj.MjData, meta: dict, params: dict) -> dict:
    return {
        name: DEVICES.get(info["device"])(model, data, name, info, params)
        for name, info in (meta or {}).get("instruments", {}).items()
        if info.get("device")
    }


def _step_contact_telemetry(
    model: mj.MjModel,
    data: mj.MjData,
    tracked_bodies: dict[str, set[int]],
    finger_body_ids: set[int],
    robot_body_ids: set[int],
) -> tuple[dict[str, bool], dict[str, bool], dict[str, float]]:
    """Read per-object contact presence, robot touch, and total finger contact force [N]."""
    any_contact = {k: False for k in tracked_bodies}
    robot_touch = {k: False for k in tracked_bodies}
    finger_force = {k: 0.0 for k in tracked_bodies}
    body_to_obj = {b: name for name, bs in tracked_bodies.items() for b in bs}
    wrench = np.zeros(6, dtype=float)

    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        o1, o2 = body_to_obj.get(b1), body_to_obj.get(b2)
        if o1 == o2:
            continue
        for obj, other in ((o1, b2), (o2, b1)):
            if obj is None:
                continue
            any_contact[obj] = True
            if other in robot_body_ids:
                robot_touch[obj] = True
            if other in finger_body_ids:
                mj.mj_contactForce(model, data, ci, wrench)
                finger_force[obj] += float(np.linalg.norm(wrench[:3]))
    return any_contact, robot_touch, finger_force


def _replay_mode(
    scene_xml: Path | str,
    controls: np.ndarray,
    meta: dict,
    mode: str,
    *,
    fps: int = 50,
    plan_params: dict | None = None,
    real_mu: float = REAL_MU,
    heavy_scale: float = HEAVY_SCALE,
    open_grip_ids: list[int] | None = None,
    open_grip_vals: np.ndarray | None = None,
    arm_torque_limits: tuple[float, ...] | None = None,
    record_frames: bool = False,
) -> dict[str, Any]:
    """Execute one RoboSimStudio replay mode and gather per-object physics telemetry."""
    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    adapter_name = meta["adapter"]
    adapter_cls = ROBOTS.get(adapter_name)
    devices = _make_devices(model, data, meta, plan_params or {})
    robot = adapter_cls(model, data, lambda: None)
    tracked = _object_body_map(model, meta)
    robot_bodies = _robot_body_ids(model, robot)
    finger_bodies = {
        int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, bname))
        for bname in getattr(robot, "finger_bodies", ())
        if mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, bname) >= 0
    }
    if not finger_bodies:
        finger_bodies = robot_bodies

    lowered = {"friction": False, "torque": False}
    if mode in ("built", "heavy"):
        over_mu = model.geom_friction[:, 0] > real_mu
        if np.any(over_mu):
            model.geom_friction[over_mu, 0] = real_mu
            lowered["friction"] = True
        arm_ids = list(getattr(robot, "arm_actuators", ()))
        if arm_torque_limits and len(arm_ids) == len(arm_torque_limits):
            for aid, cap in zip(arm_ids, arm_torque_limits, strict=True):
                lo, hi = float(model.actuator_forcerange[aid, 0]), float(model.actuator_forcerange[aid, 1])
                limited = bool(model.actuator_forcelimited[aid])
                if (not limited) or hi > cap or lo < -cap:
                    model.actuator_forcelimited[aid] = 1
                    model.actuator_forcerange[aid] = [-cap, cap]
                    lowered["torque"] = True

    if mode == "heavy":
        tracked_body_ids = {b for bs in tracked.values() for b in bs}
        for b in tracked_body_ids:
            model.body_mass[b] *= heavy_scale
            model.body_inertia[b] *= heavy_scale

    mj.mj_forward(model, data)

    ctrl_arr = np.asarray(controls, dtype=float)
    nsteps = len(ctrl_arr)
    if mode == "frozen":
        # Cap frozen check at 2.0 s of simulation (or full episode if shorter) for speed.
        nsteps = min(nsteps, max(1, round(2.0 / model.opt.timestep)))
    stride = max(1, round(1.0 / (fps * model.opt.timestep)))
    dt_sample = stride * model.opt.timestep
    action_names = tuple(model.actuator(i).name or f"actuator_{i}" for i in range(model.nu))
    state_indices, _ = _state_channels(model, action_names)

    root_body = {
        name: int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY,
                                meta.get("objects", {}).get(name, meta.get("instruments", {}).get(name, {})).get("body", name)))
        for name in tracked
    }
    start_pos = {name: data.xpos[bid].copy() for name, bid in root_body.items()}
    max_moved = {name: 0.0 for name in tracked}
    max_rise = {name: 0.0 for name in tracked}
    peak_z = {name: float(start_pos[name][2]) for name in tracked}
    peak_step = {name: 0 for name in tracked}
    prev_z = {name: float(start_pos[name][2]) for name in tracked}
    prev_vz = {name: 0.0 for name in tracked}
    flight_run = {name: 0 for name in tracked}
    flight_longest = {name: 0 for name in tracked}
    flight_total = {name: 0 for name in tracked}
    finger_forces: dict[str, list[float]] = {name: [] for name in tracked}
    sample_trace: dict[str, list[tuple[int, float, np.ndarray]]] = {name: [] for name in tracked}

    init_ctrl = data.ctrl.copy()
    frames: list[dict] = []
    nonfinite = False
    warnings_total = 0

    for step_idx in range(1, nsteps + 1):
        if mode == "frozen":
            cmd = init_ctrl.copy()
        else:
            cmd = ctrl_arr[step_idx - 1].copy()
            if mode == "open" and open_grip_ids:
                cmd[open_grip_ids] = open_grip_vals
        data.ctrl[:] = cmd
        mj.mj_step(model, data)
        for dev in devices.values():
            dev.step(model, data, data.time)

        if step_idx % stride == 0:
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                nonfinite = True
                break
            warnings_total += int(np.sum(data.warning.number))
            any_con, _, f_force = _step_contact_telemetry(model, data, tracked, finger_bodies, robot_bodies)
            for name, bid in root_body.items():
                pos = data.xpos[bid].copy()
                moved_mm = float(np.linalg.norm(pos - start_pos[name]) * 1000.0)
                rise_mm = float((pos[2] - start_pos[name][2]) * 1000.0)
                if moved_mm > max_moved[name]:
                    max_moved[name] = moved_mm
                if rise_mm > max_rise[name]:
                    max_rise[name] = rise_mm
                if pos[2] > peak_z[name]:
                    peak_z[name] = float(pos[2])
                    peak_step[name] = step_idx
                if f_force[name] > 1e-4:
                    finger_forces[name].append(f_force[name])

                vz = (float(pos[2]) - prev_z[name]) / dt_sample
                az = (vz - prev_vz[name]) / dt_sample
                prev_z[name] = float(pos[2])
                prev_vz[name] = vz

                # Free-flight check: moved > FLIGHT_MM, zero contacts, AND not falling at ~g
                if moved_mm > FLIGHT_MM and (not any_con[name]) and (az > -0.5 * GRAVITY):
                    flight_run[name] += 1
                    flight_total[name] += 1
                    flight_longest[name] = max(flight_longest[name], flight_run[name])
                else:
                    flight_run[name] = 0

                if mode == "written":
                    sample_trace[name].append((step_idx, float(pos[2]), data.qpos.copy()))

            if record_frames:
                frame = _observe(model, data, robot, f"robosim_{mode}", state_indices)
                frame["devices"] = {n: d.observe() for n, d in devices.items()}
                frames.append(frame)

    things_summary = {}
    for name, bid in root_body.items():
        end_pos = data.xpos[bid].copy()
        forces = finger_forces[name]
        p50 = round(float(np.median(forces)), 2) if forces else 0.0
        p95 = round(float(np.percentile(forces, 95)), 2) if forces else 0.0
        things_summary[name] = {
            "start": [round(float(x), 5) for x in start_pos[name]],
            "end": [round(float(x), 5) for x in end_pos],
            "moved_max_mm": round(max_moved[name], 2),
            "rise_max_mm": round(max_rise[name], 2),
            "end_dist_from_start_mm": round(float(np.linalg.norm(end_pos - start_pos[name]) * 1000.0), 2),
            "free_flight_longest": flight_longest[name],
            "free_flight_total": flight_total[name],
            "hand_force_p50_N": p50,
            "hand_force_p95_N": p95,
            "peak_z": round(peak_z[name], 5),
            "peak_step": peak_step[name],
        }

    # Find first carried object's 90%-peak-height apex snapshot for the ``drop`` replay
    apex_info = None
    if mode == "written":
        carried = [n for n, t in things_summary.items() if t["rise_max_mm"] >= CARRIED_MM]
        for name in carried:
            target_z = start_pos[name][2] + 0.9 * (peak_z[name] - start_pos[name][2])
            for s_idx, z_val, q_snap in sample_trace[name]:
                if z_val >= target_z:
                    ctrl_snap = ctrl_arr[min(s_idx - 1, len(ctrl_arr) - 1)].copy()
                    if apex_info is None or s_idx < apex_info["step"]:
                        apex_info = {
                            "object": name,
                            "step": s_idx,
                            "qpos": q_snap,
                            "ctrl": ctrl_snap,
                        }
                    break

    return {
        "mode": mode,
        "nonfinite": nonfinite,
        "warnings": warnings_total,
        "lowered": lowered,
        "things": things_summary,
        "apex": apex_info,
        "frames": frames,
    }


def run_robosim_physics_suite(
    scene_xml: Path | str,
    controls: np.ndarray,
    meta: dict,
    task: TaskSpec | None = None,
    plan: SkillPlan | None = None,
    spans: list[tuple[int, int]] | None = None,
    skills: SkillRegistry | None = None,
    *,
    fps: int = 50,
    modes: tuple[str, ...] = DEFAULT_MODES,
    real_mu: float = REAL_MU,
    heavy_scale: float = HEAVY_SCALE,
    settle_mm: float = SETTLE_MM,
    pushed_mm: float = PUSHED_MM,
    end_mm: float = END_MM,
    flight_steps: int = FLIGHT_STEPS,
    arm_torque_limits: tuple[float, ...] | None = None,
    hand_force_limit_n: float | None = None,
) -> dict[str, Any]:
    """Run RoboSimStudio's full counterfactual physics verification suite on a MuJoCo episode."""
    adapter_name = meta["adapter"]
    torque_caps = arm_torque_limits if arm_torque_limits is not None else KNOWN_ARM_TORQUE_NM.get(adapter_name)
    force_cap = hand_force_limit_n if hand_force_limit_n is not None else KNOWN_HAND_FORCE_N.get(adapter_name)
    open_ids, open_vals = _open_gripper_ctrl(scene_xml, adapter_name)
    plan_params = plan.params if plan is not None else {}

    facts = audit_model_facts(scene_xml, meta)
    runs: dict[str, dict[str, Any]] = {}
    can_eval = (plan is not None and spans is not None and skills is not None)

    for mode in modes:
        if mode == "drop":
            continue
        runs[mode] = _replay_mode(
            scene_xml,
            controls,
            meta,
            mode,
            fps=fps,
            plan_params=plan_params,
            real_mu=real_mu,
            heavy_scale=heavy_scale,
            open_grip_ids=open_ids,
            open_grip_vals=open_vals,
            arm_torque_limits=torque_caps,
            record_frames=can_eval and mode in ("written", "built", "heavy"),
        )

    written = runs.get("written") or {}
    moved_names = [
        name for name, info in written.get("things", {}).items()
        if info["moved_max_mm"] > FLIGHT_MM
    ]

    # Build verdict lines mirroring RoboSimStudio's PASS / FAIL / NOTE report
    lines: list[VerifierLine] = [
        VerifierLine(l["name"], l["ok"], l["detail"], l["metrics"]) for l in facts["lines"]
    ]

    # 1. Written finite + free-flight + grip squeeze force
    if written:
        lines.append(VerifierLine(
            "written",
            not written["nonfinite"] and written["warnings"] == 0,
            f"finished cleanly; moved {', '.join(moved_names) or 'nothing'}"
            if (not written["nonfinite"] and written["warnings"] == 0)
            else f"nonfinite={written['nonfinite']}, warnings={written['warnings']}",
            {"moved": moved_names, "warnings": written["warnings"]},
        ))
        flew = {
            k: t["free_flight_longest"]
            for k, t in written["things"].items()
            if t["free_flight_longest"] >= flight_steps
        }
        lines.append(VerifierLine(
            "flight",
            not flew,
            "no sustained contact-free flight detected"
            if not flew
            else f"contact-free non-falling motion (>={flight_steps} steps): {flew}",
            {"free_flight_longest": {k: t["free_flight_longest"] for k, t in written["things"].items()}},
        ))

        force_summary = {
            k: {"p50_N": t["hand_force_p50_N"], "p95_N": t["hand_force_p95_N"]}
            for k, t in written["things"].items()
            if t["hand_force_p50_N"] > 0.0
        }
        crushed = []
        if force_cap is not None:
            limit_two_jaws = HAND_FORCE_MARGIN * 2.0 * force_cap
            for k, fstats in force_summary.items():
                if fstats["p50_N"] > limit_two_jaws:
                    crushed.append(f"{k} {fstats['p50_N']:.1f} N > {limit_two_jaws:.1f} N")
        lines.append(VerifierLine(
            "grip_force",
            not crushed,
            f"finger contact forces realistic: {force_summary}"
            if not crushed
            else "excessive squeeze force: " + "; ".join(crushed),
            {"forces": force_summary, "hand_force_limit_n": force_cap},
        ))

    # 2. Frozen check
    frozen = runs.get("frozen")
    if frozen:
        drifts = {k: t["moved_max_mm"] for k, t in frozen["things"].items()}
        worst_name = max(drifts, key=drifts.get) if drifts else ""
        worst_mm = drifts.get(worst_name, 0.0)
        if worst_mm > pushed_mm:
            lines.append(VerifierLine(
                "frozen", False,
                f"{worst_name} moved {worst_mm:.2f} mm with robot frozen (> {pushed_mm:g} mm): initial overlap or hidden force",
                {"drift_mm": drifts},
            ))
        elif worst_mm > settle_mm:
            lines.append(VerifierLine(
                "frozen", None,
                f"{worst_name} wobbled {worst_mm:.2f} mm with robot frozen (bar {settle_mm:g} mm)",
                {"drift_mm": drifts},
            ))
        else:
            lines.append(VerifierLine(
                "frozen", True,
                f"nothing moved more than {worst_mm:.2f} mm with robot frozen (bar {settle_mm:g} mm)",
                {"drift_mm": drifts},
            ))

    # Helper comparing end positions against written
    def _end_deltas_mm(other_run: dict) -> dict[str, float]:
        out = {}
        for k in moved_names:
            if k in written.get("things", {}) and k in other_run.get("things", {}):
                p_w = np.asarray(written["things"][k]["end"], dtype=float)
                p_o = np.asarray(other_run["things"][k]["end"], dtype=float)
                out[k] = round(float(np.linalg.norm(p_o - p_w) * 1000.0), 2)
        return out

    # 3. Open-gripper whole-episode check
    opened = runs.get("open")
    if opened:
        if not open_ids:
            lines.append(VerifierLine("open", None, "adapter exposes no gripper_actuators to hold open"))
        elif not moved_names:
            lines.append(VerifierLine("open", None, "no tracked objects moved in written replay"))
        else:
            deltas = _end_deltas_mm(opened)
            all_close = bool(deltas) and all(d <= end_mm for d in deltas.values())
            lines.append(VerifierLine(
                "open",
                None if all_close else True,
                f"objects still reached written endpoints with gripper held open ({deltas} mm): verify non-pinch carry"
                if all_close
                else f"with gripper held open, task diverged as expected (end delta mm: {deltas})",
                {"end_delta_mm": deltas},
            ))

    # 4. Built check (real friction <= REAL_MU + real torque limits)
    built = runs.get("built")
    if built:
        deltas = _end_deltas_mm(built)
        acc_ok = True
        if can_eval and built["frames"]:
            valid_spans = [(min(s, len(built["frames"])), min(e, len(built["frames"]))) for s, e in spans]
            acc_ok = verify_episode(task, plan, built["frames"], meta, valid_spans, skills, fps=fps).accepted
        pos_ok = (not deltas) or all(d <= end_mm for d in deltas.values())
        ok = (not built["nonfinite"]) and pos_ok and acc_ok
        lines.append(VerifierLine(
            "built",
            ok,
            f"passed under REAL_MU={real_mu:g} & torque caps (end delta mm: {deltas}, lowered={built['lowered']})"
            if ok
            else f"failed under real hardware caps (pos_ok={pos_ok}, accepted={acc_ok}, end_delta_mm={deltas})",
            {"end_delta_mm": deltas, "lowered": built["lowered"], "accepted": acc_ok},
        ))

    # 5. Heavy check (2.0x mass grasp margin — NOTE if fails, matching RoboSimStudio)
    heavy = runs.get("heavy")
    if heavy:
        deltas = _end_deltas_mm(heavy)
        acc_ok = True
        if can_eval and heavy["frames"]:
            valid_spans = [(min(s, len(heavy["frames"])), min(e, len(heavy["frames"]))) for s, e in spans]
            acc_ok = verify_episode(task, plan, heavy["frames"], meta, valid_spans, skills, fps=fps).accepted
        pos_ok = (not deltas) or all(d <= end_mm for d in deltas.values())
        ok = (not heavy["nonfinite"]) and pos_ok and acc_ok
        lines.append(VerifierLine(
            "heavy",
            True if ok else None,
            f"held {heavy_scale:g}x mass margin (end delta mm: {deltas})"
            if ok
            else f"grasp margin exceeded at {heavy_scale:g}x mass (end delta mm: {deltas}, accepted={acc_ok})",
            {"end_delta_mm": deltas, "heavy_scale": heavy_scale, "accepted": acc_ok},
        ))

    # 6. Drop check at 90% peak carry apex
    if "drop" in modes:
        apex = written.get("apex")
        if apex is None:
            lines.append(VerifierLine("drop", None, f"no tracked object lifted >= {CARRIED_MM:g} mm to test drop"))
        elif not open_ids:
            lines.append(VerifierLine("drop", None, "adapter exposes no gripper_actuators for drop check"))
        else:
            from nexus.checks.physics_ablation import verify_open_jaw_drop

            drop_res = verify_open_jaw_drop(
                scene_xml,
                {"qpos": apex["qpos"], "ctrl": apex["ctrl"]},
                apex["object"],
                adapter_name,
            )
            lines.append(VerifierLine(
                "drop",
                drop_res["passed"],
                f"opened gripper at apex step {apex['step']}: {apex['object']} fell {drop_res['drop_m']*1000:.1f} mm"
                if drop_res["passed"]
                else f"opened gripper at apex step {apex['step']}: {apex['object']} only dropped {drop_res['drop_m']*1000:.1f} mm",
                {"apex_step": apex["step"], **drop_res},
            ))

    passed = all(l.ok is not False for l in lines)
    return {
        "passed": passed,
        "checks": {l.name: l.ok for l in lines},
        "lines": [{"name": l.name, "ok": l.ok, "detail": l.detail, "metrics": l.metrics} for l in lines],
        "report": "\n".join(l.format_line() for l in lines),
        "model_facts": facts,
    }


def run_task_gauntlet(
    scene_xml: Path | str,
    meta: dict,
    task: TaskSpec | None,
    plan: SkillPlan,
    skills: SkillRegistry,
    *,
    fps: int = 50,
    floor_steps: int = FLOOR_STEPS,
) -> dict[str, Any]:
    """Port of RoboSimStudio's dynamic task gauntlet: ``non_trivial_start`` and ``do_nothing_floor``."""
    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    adapter_cls = ROBOTS.get(meta["adapter"])
    devices = _make_devices(model, data, meta, plan.params)
    robot = adapter_cls(model, data, lambda: None)
    action_names = tuple(model.actuator(i).name or f"actuator_{i}" for i in range(model.nu))
    state_indices, _ = _state_channels(model, action_names)
    stride = max(1, round(1.0 / (fps * model.opt.timestep)))

    idle_ctrl = data.ctrl.copy()
    n_steps = max(floor_steps, stride * 20)
    frames: list[dict] = []
    for step_idx in range(1, n_steps + 1):
        data.ctrl[:] = idle_ctrl
        mj.mj_step(model, data)
        for dev in devices.values():
            dev.step(model, data, data.time)
        if step_idx % stride == 0:
            frame = _observe(model, data, robot, "gauntlet_idle", state_indices)
            frame["devices"] = {n: d.observe() for n, d in devices.items()}
            frames.append(frame)

    # Split idle frames uniformly across plan steps so every skill/goal predicate is evaluated cleanly.
    n_steps_plan = max(1, len(plan.steps))
    n_frames = len(frames)
    spans = [
        (i * n_frames // n_steps_plan, max((i + 1) * n_frames // n_steps_plan, i * n_frames // n_steps_plan + 1))
        for i in range(n_steps_plan)
    ]
    spans[-1] = (spans[-1][0], n_frames)

    idle_report = verify_episode(task, plan, frames, meta, spans, skills, fps=fps, strict_physics=False)
    goal_checks = {k: v for k, v in idle_report.checks.items() if k.startswith("goal:")}
    goals_already_true = bool(goal_checks) and all(goal_checks.values())
    non_trivial_start = not goals_already_true
    do_nothing_rejected = not idle_report.accepted

    lines = [
        VerifierLine(
            "non_trivial_start",
            non_trivial_start,
            "task goals are not already satisfied at t=0"
            if non_trivial_start
            else f"TRIVIAL START: all goals already true while idle ({goal_checks})",
            {"goal_checks": goal_checks},
        ),
        VerifierLine(
            "do_nothing_floor",
            do_nothing_rejected,
            f"idle policy properly rejected across {len(frames)} frames"
            if do_nothing_rejected
            else f"DO-NOTHING FLOOR FAILED: idle robot passed acceptance ({idle_report.checks})",
            {"idle_accepted": idle_report.accepted, "idle_checks": idle_report.checks},
        ),
    ]
    return {
        "passed": all(l.ok is not False for l in lines),
        "checks": {l.name: l.ok for l in lines},
        "lines": [{"name": l.name, "ok": l.ok, "detail": l.detail, "metrics": l.metrics} for l in lines],
        "report": "\n".join(l.format_line() for l in lines),
    }
