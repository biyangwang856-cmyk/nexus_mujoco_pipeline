"""Reject nonphysical initial scenes before planning any motion.

Implements multi-stage scene verification gates:
1. Anti-shortcut & physics sanity (gravity, no welds/connect cheats, solid colliders, valid parameters).
2. Unified contact & settle stability (initial/post-settle penetration, settle drift, support force balance).
3. Offline kinematic preflight (IK reachability, joint-limit margin, robot-vs-table & self-collision clearance).
4. Camera visibility preflight (primary camera frustum & ray-occlusion check on task objects).
"""
from copy import copy
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from nexus.core.contracts import GateCheck, SceneGateReport
from nexus.core.errors import SceneGateError, ValidationError
from nexus.core.registry import ROBOTS


_DEFAULT_THRESHOLDS = {
    "initial_penetration_m": 0.001,
    "settle_penetration_m": 0.0025,
    "settle_duration_s": 0.4,
    "settle_shift_m": 0.01,
    "settle_vel": 0.05,
    "max_sliding_friction": 10.0,
    "min_support_ratio": 0.45,
    "max_support_ratio": 3.5,
    "min_weight_for_balance_n": 1e-4,
    "preflight_penetration_m": 0.003,
    "joint_margin_warn_rad": 0.02,
}


def _target(data, info, ref):
    """Resolve physical addresses from the forwarded model, never cached positions."""
    frame = data.site(ref["site"]) if "site" in ref else data.body(ref.get("body", info["body"]))
    return frame.xpos + frame.xmat.reshape(3, 3) @ np.asarray(ref.get("offset", [0, 0, 0]))


def _body_subtree(model, root_id: int) -> set[int]:
    return {i for i in range(model.nbody) if model.body_rootid[i] == root_id}


def _geom_is_solid(model, geom_id: int) -> bool:
    return bool(model.geom_contype[geom_id] != 0 and model.geom_conaffinity[geom_id] != 0)


def _check_anti_shortcut_and_physics(model, meta, free: set[int], cfg: dict) -> list[GateCheck]:
    gates: list[GateCheck] = []

    gravity_ok = (
        np.allclose(model.opt.gravity, [0, 0, -9.81], atol=1e-5)
        and not bool(model.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY)
    )
    gates.append(GateCheck(
        name="gravity", stage="physics_sanity", passed=bool(gravity_ok), severity="blocker",
        message="" if gravity_ok else "Require Earth gravity",
        metrics={"gravity": model.opt.gravity.tolist()},
        hint="" if gravity_ok else "Set <option gravity='0 0 -9.81'/> and ensure gravity is enabled.",
    ))

    has_weld = bool(mj.mjtEq.mjEQ_WELD in model.eq_type)
    free_subtrees = set().union(*(_body_subtree(model, i) for i in free)) if free else set()
    connect_on_free = []
    for eq_i, eq_t in enumerate(model.eq_type):
        if eq_t == mj.mjtEq.mjEQ_CONNECT:
            b1, b2 = int(model.eq_obj1id[eq_i]), int(model.eq_obj2id[eq_i])
            if b1 in free_subtrees or b2 in free_subtrees:
                connect_on_free.append((model.body(b1).name, model.body(b2).name))
    no_weld_ok = (not has_weld) and (not connect_on_free)
    if has_weld:
        weld_msg = "Scene contains a weld"
    elif connect_on_free:
        weld_msg = f"Scene contains a forbidden connect constraint on free bodies: {connect_on_free}"
    else:
        weld_msg = ""
    gates.append(GateCheck(
        name="no_weld", stage="physics_sanity", passed=no_weld_ok, severity="blocker",
        message=weld_msg,
        metrics={"weld_count": int(np.sum(model.eq_type == mj.mjtEq.mjEQ_WELD)),
                 "connect_on_free": connect_on_free},
        hint="" if no_weld_ok else "Remove weld/connect equality constraints on manipulable bodies.",
    ))

    ts = float(model.opt.timestep)
    ts_ok = 0.00001 <= ts <= 0.01
    gates.append(GateCheck(
        name="valid_timestep", stage="physics_sanity", passed=ts_ok, severity="blocker",
        message="" if ts_ok else "Invalid simulation timestep",
        metrics={"timestep_s": ts},
        hint="" if ts_ok else "Use a simulation timestep in [1e-5, 0.01] s.",
    ))

    missing_free = [name for name in meta.get("objects", {}) if model.body(name).id not in free]
    bad_mass = [model.body(i).name for i in free if model.body_gravcomp[i] or model.body_mass[i] <= 0
                or not np.all(model.body_inertia[i] > 0)]
    free_ok = (not missing_free) and (not bad_mass)
    if missing_free:
        free_msg = "Every manipulable object needs a free joint"
    elif bad_mass:
        free_msg = "Free objects must have mass and no gravity compensation"
    else:
        free_msg = ""
    gates.append(GateCheck(
        name="free_objects_valid", stage="physics_sanity", passed=free_ok, severity="blocker",
        message=free_msg,
        metrics={"missing_free_joint": missing_free, "invalid_mass_or_gravcomp": bad_mass},
        hint="" if free_ok else "Give every free object a freejoint, positive mass/inertia, and gravcomp=0.",
    ))

    # Solid support fixtures & physically plausible friction/condim on free objects (anti non-solid-wall shortcut).
    non_solid_supports = []
    required_supports = {meta.get("support", "table")}
    for obj in meta.get("objects", {}).values():
        if "support" in obj:
            required_supports.add(obj["support"])
    for sup in meta.get("instrument_supports", {}).values():
        required_supports.add(sup)
    for sup_name in sorted(s for s in required_supports if s):
        gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, sup_name)
        if gid < 0:
            continue
        if (not _geom_is_solid(model, gid) or model.geom_condim[gid] < 3
                or not (0.0 < model.geom_friction[gid, 0] <= cfg["max_sliding_friction"])):
            non_solid_supports.append(sup_name)

    bad_object_colliders = []
    for body_id in free:
        subtree = _body_subtree(model, body_id)
        solid_geoms = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in subtree and _geom_is_solid(model, g)
        ]
        if not solid_geoms:
            bad_object_colliders.append((model.body(body_id).name, "no_solid_collider"))
            continue
        for g in solid_geoms:
            mu = float(model.geom_friction[g, 0])
            if model.geom_condim[g] < 3 or not (0.0 < mu <= cfg["max_sliding_friction"]):
                bad_object_colliders.append((model.body(body_id).name, f"invalid_friction_or_condim:{mu:.3g}"))
                break

    solid_ok = (not non_solid_supports) and (not bad_object_colliders)
    solid_msg = ""
    if non_solid_supports:
        solid_msg = f"Non-solid or invalid support fixtures: {non_solid_supports}"
    elif bad_object_colliders:
        solid_msg = f"Invalid object colliders or contact parameters: {bad_object_colliders}"
    gates.append(GateCheck(
        name="solid_fixtures", stage="physics_sanity", passed=solid_ok, severity="blocker",
        message=solid_msg,
        metrics={"non_solid_supports": non_solid_supports, "bad_object_colliders": bad_object_colliders},
        hint="" if solid_ok else "Ensure support surfaces and free objects have active collision bits, condim>=3, and finite positive friction.",
    ))
    return gates


def _worst_contact(model, data) -> tuple[float, list[str] | None]:
    min_dist = 0.0
    worst_pair = None
    for c in data.contact:
        if c.dist < min_dist:
            min_dist = float(c.dist)
            worst_pair = [
                model.geom(int(c.geom[0])).name or model.body(int(model.geom_bodyid[c.geom[0]])).name,
                model.geom(int(c.geom[1])).name or model.body(int(model.geom_bodyid[c.geom[1]])).name,
            ]
    return min_dist, worst_pair


def _check_settle_and_balance(model, data, meta, free: set[int], cfg: dict) -> list[GateCheck]:
    gates: list[GateCheck] = []
    init_min_dist, init_pair = _worst_contact(model, data)
    init_ok = init_min_dist >= -cfg["initial_penetration_m"]
    gates.append(GateCheck(
        name="no_interpenetration", stage="settle_contact", passed=init_ok, severity="blocker",
        message="" if init_ok else f"Deep initial interpenetration ({-init_min_dist*1000:.2f} mm on {init_pair})",
        metrics={"initial_max_penetration_mm": round(max(0.0, -init_min_dist) * 1000.0, 4),
                 "initial_worst_pair": init_pair},
        hint="" if init_ok else "Raise or separate overlapping geoms before settle.",
    ))
    if not init_ok:
        return gates

    initial = data.xpos.copy()
    nstep = round(cfg["settle_duration_s"] / model.opt.timestep)
    mj.mj_step(model, data, nstep=nstep)
    mj.mj_forward(model, data)

    solver_ok = (
        not np.any(data.warning.number)
        and bool(np.isfinite(data.qpos).all())
        and data.time >= cfg["settle_duration_s"] - 0.01
    )
    settle_min_dist, settle_pair = _worst_contact(model, data)
    settle_pen_ok = settle_min_dist >= -cfg["settle_penetration_m"]

    supported = set()
    upward_force = dict.fromkeys(free, 0.0)
    wrench = np.empty(6)
    for idx, contact in enumerate(data.contact):
        if contact.efc_address < 0:
            continue
        b0 = int(model.body_rootid[model.geom_bodyid[contact.geom[0]]])
        b1 = int(model.body_rootid[model.geom_bodyid[contact.geom[1]]])
        for geom, other in (contact.geom, contact.geom[::-1]):
            root = int(model.body_rootid[model.geom_bodyid[geom]])
            name = model.body(root).name
            obj = meta.get("objects", {}).get(name, {})
            support = obj.get("support", meta.get("support", "table"))
            support = meta.get("instrument_supports", {}).get(name, support)
            if model.geom(other).name == support:
                supported.add(root)
        if b0 != b1 and (b0 in upward_force or b1 in upward_force):
            mj.mj_contactForce(model, data, idx, wrench)
            normal_z = float(contact.frame[2])  # world Z component of contact normal (geom0 -> geom1)
            fn = float(wrench[0])
            # Contact force on geom1 is +fn * normal; on geom0 is -fn * normal.
            if b1 in upward_force:
                upward_force[b1] += max(0.0, fn * normal_z)
            if b0 in upward_force:
                upward_force[b0] += max(0.0, -fn * normal_z)

    unstable_names = []
    shift_map = {}
    vel_map = {}
    for i in free:
        name = model.body(i).name
        shift = float(np.linalg.norm(data.xpos[i] - initial[i]))
        vel = float(np.linalg.norm(data.cvel[i]))
        shift_map[name] = round(shift * 1000.0, 4)
        vel_map[name] = round(vel, 5)
        if i not in supported or shift > cfg["settle_shift_m"] or vel > cfg["settle_vel"]:
            unstable_names.append(name)

    stable_ok = solver_ok and settle_pen_ok and (not unstable_names)
    if not solver_ok:
        stable_msg = "Unstable scene during settle"
    elif not settle_pen_ok:
        stable_msg = f"Deep post-settle interpenetration ({-settle_min_dist*1000:.2f} mm on {settle_pair})"
    elif unstable_names:
        stable_msg = f"{unstable_names[0]} did not settle stably on its support"
    else:
        stable_msg = ""
    gates.append(GateCheck(
        name="stable", stage="settle_contact", passed=stable_ok, severity="blocker",
        message=stable_msg,
        metrics={"settle_max_penetration_mm": round(max(0.0, -settle_min_dist) * 1000.0, 4),
                 "settle_worst_pair": settle_pair, "shift_mm": shift_map, "speed": vel_map},
        hint="" if stable_ok else "Check object spawn height, support plane alignment, and collider stability.",
    ))

    # Static gravity-support force equilibrium (catches floating/bouncing free objects).
    imbalanced = {}
    balance_ratios = {}
    g_mag = float(np.linalg.norm(model.opt.gravity))
    for i in free:
        name = model.body(i).name
        subtree = _body_subtree(model, i)
        total_mass = float(sum(model.body_mass[b] for b in subtree))
        weight = total_mass * g_mag
        if weight < cfg["min_weight_for_balance_n"]:
            continue
        ratio = upward_force[i] / weight
        balance_ratios[name] = round(ratio, 3)
        if not (cfg["min_support_ratio"] <= ratio <= cfg["max_support_ratio"]):
            imbalanced[name] = round(ratio, 3)

    balance_ok = not imbalanced
    gates.append(GateCheck(
        name="support_balance", stage="settle_contact", passed=balance_ok, severity="blocker",
        message="" if balance_ok else f"Free objects lack static support equilibrium (Fz/mg): {imbalanced}",
        metrics={"support_fz_over_mg": balance_ratios},
        hint="" if balance_ok else "Verify resting contact force balances gravity without bouncing or jamming.",
    ))
    return gates


def _check_kinematic_preflight(model, data, robot, meta, cfg: dict) -> list[GateCheck]:
    gates: list[GateCheck] = []
    robot_bodies = set()
    arm_q_indices = []
    arm_limits = []
    for act_id in getattr(robot, "arm_actuators", ()):
        if model.actuator_trntype[act_id] == mj.mjtTrn.mjTRN_JOINT:
            jid = int(model.actuator_trnid[act_id, 0])
            arm_q_indices.append(int(model.jnt_qposadr[jid]))
            if model.jnt_limited[jid]:
                arm_limits.append((len(arm_q_indices) - 1, model.jnt_range[jid].copy()))
            root_id = int(model.body_rootid[model.jnt_bodyid[jid]])
            robot_bodies.update(_body_subtree(model, root_id))

    table_gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, meta.get("support", "table"))
    checked = 0
    min_margin = float("inf")
    tight_targets = []
    limit_violations = []
    table_collisions = []
    ik_failure = None

    for name, info in (meta["objects"] | meta["instruments"]).items():
        sites = info["sites"]
        if name in meta["objects"] and "grip_point" not in sites:
            sites = {"grip_point": {}, **sites}
        for key, ref in (*sites.items(), *info["controls"].items()):
            address = ref.get("site", ref.get("body", info["body"]))
            try:
                point = _target(data, info, ref)
            except KeyError as error:
                raise ValidationError(f"{name}.{key}: missing model address {address}") from error
            try:
                q_sol = np.asarray(robot.ik(point), dtype=float)
            except ValueError as error:
                ik_failure = f"{name}.{key} ({address}): IK failed at {point.tolist()}: {error}"
                break
            checked += 1
            if arm_q_indices and len(q_sol) == len(arm_q_indices):
                for idx_local, (lo, hi) in arm_limits:
                    margin = float(min(q_sol[idx_local] - lo, hi - q_sol[idx_local]))
                    if margin < min_margin:
                        min_margin = margin
                    if margin < -1e-4:
                        limit_violations.append((f"{name}.{key}", round(margin, 5)))
                    elif margin < cfg["joint_margin_warn_rad"]:
                        tight_targets.append((f"{name}.{key}", round(margin, 4)))
                if table_gid >= 0 and robot_bodies:
                    scratch = copy(data)
                    scratch.qpos[arm_q_indices] = q_sol
                    mj.mj_forward(model, scratch)
                    for c in scratch.contact:
                        if c.dist >= -cfg["preflight_penetration_m"]:
                            continue
                        g0, g1 = int(c.geom[0]), int(c.geom[1])
                        b0, b1 = int(model.geom_bodyid[g0]), int(model.geom_bodyid[g1])
                        if (g0 == table_gid and b1 in robot_bodies) or (g1 == table_gid and b0 in robot_bodies):
                            table_collisions.append((f"{name}.{key}", round(-float(c.dist) * 1000.0, 2)))
                            break
        if ik_failure is not None:
            break

    gates.append(GateCheck(
        name="reachable", stage="kinematic_preflight", passed=ik_failure is None, severity="blocker",
        message=ik_failure or "",
        metrics={"targets_checked": checked},
        hint="" if ik_failure is None else "Move target inside robot workspace or adjust layout positions.",
    ))

    preflight_ok = (ik_failure is None) and (not limit_violations)
    preflight_msg = ""
    if limit_violations:
        preflight_msg = f"IK solutions violate joint limits: {limit_violations}"
    gates.append(GateCheck(
        name="kinematic_preflight", stage="kinematic_preflight", passed=preflight_ok, severity="blocker",
        message=preflight_msg,
        metrics={
            "min_joint_margin_rad": None if not np.isfinite(min_margin) else round(min_margin, 4),
            "limit_violations": limit_violations,
            "default_pose_table_collisions_mm": table_collisions,
        },
        hint="" if preflight_ok else "Adjust target placement so IK solutions stay within joint limits.",
    ))

    clearance_ok = not table_collisions
    gates.append(GateCheck(
        name="preflight_table_clearance", stage="kinematic_preflight", passed=clearance_ok, severity="warning",
        message="" if clearance_ok else f"Default-orientation IK brushes support table: {table_collisions}",
        metrics={"table_collisions_mm": table_collisions},
        hint="" if clearance_ok else "Verify skill approach orientation clears the support surface.",
    ))

    margin_ok = not tight_targets
    gates.append(GateCheck(
        name="joint_limit_margin", stage="kinematic_preflight", passed=margin_ok, severity="warning",
        message="" if margin_ok else f"Targets close to joint limits (<{cfg['joint_margin_warn_rad']} rad): {tight_targets}",
        metrics={"tight_targets": tight_targets},
        hint="" if margin_ok else "Prefer layouts further from joint stops to avoid elbow flips during motion.",
    ))
    return gates


def _check_camera_visibility(model, data, meta, free: set[int]) -> GateCheck:
    cameras = [name for name in meta.get("cameras", []) if mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name) >= 0]
    if not cameras or not free:
        return GateCheck(
            name="camera_visibility", stage="camera_visibility", passed=True, severity="warning",
            metrics={"cameras_checked": cameras, "visible_objects": [], "hidden_objects": []},
        )
    cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cameras[0])
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    fovy = float(model.cam_fovy[cam_id])
    half_tan = float(np.tan(np.deg2rad(fovy / 2.0)))
    aspect = 4.0 / 3.0
    geomgroup = np.ones(6, dtype=np.uint8)
    geomgroup[3:] = 0  # visible render groups only

    visible = []
    out_of_frustum = []
    occluded = []
    geomid_out = np.array([-1], dtype=np.int32)
    for body_id in sorted(free):
        name = model.body(body_id).name
        target = data.xpos[body_id].copy()
        local = cam_rot.T @ (target - cam_pos)
        depth = -float(local[2])
        if depth <= 1e-4 or abs(float(local[1])) > depth * half_tan or abs(float(local[0])) > depth * half_tan * aspect:
            out_of_frustum.append(name)
            continue
        direction = (target - cam_pos) / max(1e-9, float(np.linalg.norm(target - cam_pos)))
        hit_dist = float(mj.mj_ray(model, data, cam_pos, direction, geomgroup, 1, -1, geomid_out))
        dist_to_target = float(np.linalg.norm(target - cam_pos))
        hit_geom = int(geomid_out[0])
        if hit_geom >= 0 and hit_dist < dist_to_target - 0.03:
            hit_root = int(model.body_rootid[model.geom_bodyid[hit_geom]])
            if hit_root != body_id:
                occluded.append((name, model.body(hit_root).name))
                continue
        visible.append(name)

    passed = (not out_of_frustum) and (not occluded)
    msg_parts = []
    if out_of_frustum:
        msg_parts.append(f"out of {cameras[0]} frustum: {out_of_frustum}")
    if occluded:
        msg_parts.append(f"occluded in {cameras[0]}: {occluded}")
    return GateCheck(
        name="camera_visibility", stage="camera_visibility", passed=passed, severity="warning",
        message="; ".join(msg_parts),
        metrics={"camera": cameras[0], "visible_objects": visible,
                 "out_of_frustum": out_of_frustum, "occluded": occluded},
        hint="" if passed else "Reposition objects or primary camera so all targets are unobstructed at start.",
    )


class SceneGates:
    @staticmethod
    def evaluate(scene_xml: Path, scene_meta: dict | Path, *,
                 check_visibility: bool = True, thresholds: dict | None = None) -> SceneGateReport:
        """Run all scene verification gates and return a structured report without raising."""
        cfg = {**_DEFAULT_THRESHOLDS, **(thresholds or {})}
        meta = scene_meta if isinstance(scene_meta, dict) else json.loads(Path(scene_meta).read_text())
        model = mj.MjModel.from_xml_path(str(scene_xml))
        free = {int(model.jnt_bodyid[i]) for i in np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)}

        gates: list[GateCheck] = []
        gates.extend(_check_anti_shortcut_and_physics(model, meta, free, cfg))
        if all(g.passed for g in gates if g.severity == "blocker"):
            data = mj.MjData(model)
            adapter = ROBOTS.get(meta["adapter"])
            adapter.initialize(model, data)
            mj.mj_forward(model, data)
            gates.extend(_check_settle_and_balance(model, data, meta, free, cfg))
            if all(g.passed for g in gates if g.severity == "blocker"):
                robot = adapter(model, data, lambda: None)
                gates.extend(_check_kinematic_preflight(model, data, robot, meta, cfg))
                if check_visibility:
                    gates.append(_check_camera_visibility(model, data, meta, free))

        blockers = [g for g in gates if g.severity == "blocker"]
        passed = all(g.passed for g in blockers)
        checks = {g.name: g.passed for g in blockers}
        metrics = {g.name: g.metrics for g in gates if g.metrics}
        return SceneGateReport(passed=passed, checks=checks, gates=tuple(gates), metrics=metrics)

    @staticmethod
    def verify(scene_xml: Path, scene_meta: dict | Path) -> dict[str, bool]:
        """Run all scene gates, raising SceneGateError on the first blocker failure."""
        report = SceneGates.evaluate(scene_xml, scene_meta)
        if not report.passed:
            first = report.blockers()[0]
            raise SceneGateError(first.message or f"Scene gate failed: {first.name}")
        return dict(report.checks)
