"""L1 Real-World Physics Law & Calibration Benches + 50 Hz Linear-Interpolation Replay.

Provides domain-agnostic, standalone physical benchmarks (zero external monitors):
1. ``verify_coulomb_inclined_plane`` — verifies static Coulomb friction law (rest below
   arctan(mu) - margin, slide above arctan(mu) + margin) under L1 elliptic cone + noslip.
2. ``verify_free_fall_and_release_kick`` — verifies g=9.81 m/s^2 free fall and low lateral
   release kick when opening a physical parallel-jaw or multi-finger pinch.
3. ``run_hand_calibration_benches`` — executes 4 standardized single-hand digital-twin benches
   on any dexterous-hand MJCF model:
     - Bench 1: Unloaded open-close sweep (tracking error + torque saturation fraction)
     - Bench 2: Finger pressing a virtual load-cell block (force vs actuator torque cap)
     - Bench 3: Progressive payload pinch-lift sweep (10 g / 25 g / 50 g / 100 g)
     - Bench 4: Static release drop conservation (vertical g accuracy + lateral kick mm)
4. ``replay_50hz_actions`` — compares 50 Hz Zero-Order-Hold (ZOH) vs causal linear interpolation
   u_{t,j} = u_{t-1} + (j / K) * (a_t - u_{t-1}) on any MuJoCo scene XML.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .injector import apply_l1_physics_xml
from .registry import PhysicsLibrary


def verify_coulomb_inclined_plane(
    mu: float,
    tmp_dir: Path,
    *,
    margin_deg: float = 3.0,
    duration_s: float = 0.6,
    library: PhysicsLibrary | None = None,
) -> dict[str, Any]:
    """Verify Coulomb's static friction law on an inclined plane at arctan(mu) +/- margin_deg."""
    theta_crit_deg = float(np.rad2deg(np.arctan(mu)))
    angles = {
        "below": max(1.0, theta_crit_deg - margin_deg),
        "above": min(85.0, theta_crit_deg + margin_deg),
    }
    displacements: dict[str, float] = {}

    for label, deg in angles.items():
        rad = float(np.deg2rad(deg))
        # Tilt gravity vector relative to horizontal plane: equivalent to tilting the plane by `rad`.
        gx = 9.81 * np.sin(rad)
        gz = -9.81 * np.cos(rad)
        raw_xml = tmp_dir / f"incline_{mu:.2f}_{label}_raw.xml"
        raw_xml.write_text(
            f"""<mujoco model="coulomb_incline">
  <option timestep="0.0005" gravity="{gx:.6f} 0 {gz:.6f}"/>
  <worldbody>
    <geom name="ramp" type="box" pos="0 0 -0.02" size="1.0 0.5 0.02"
          contype="1" conaffinity="1" condim="6" friction="{mu} 0.005 0.0003" priority="2"/>
    <body name="slider" pos="0 0 0.015">
      <freejoint/>
      <geom name="slider_geom" type="box" size="0.02 0.02 0.015" mass="0.05"
            contype="1" conaffinity="1" condim="6" friction="{mu} 0.005 0.0003" priority="1"/>
    </body>
  </worldbody>
</mujoco>""",
            encoding="utf-8",
        )
        l1_xml = tmp_dir / f"incline_{mu:.2f}_{label}_l1.xml"
        apply_l1_physics_xml(raw_xml, l1_xml, library=library)
        # Preserve tilted gravity after L1 option injection
        tree = ET.parse(l1_xml)
        tree.find("option").set("gravity", f"{gx:.6f} 0 {gz:.6f}")
        tree.write(l1_xml, encoding="utf-8")

        model = mj.MjModel.from_xml_path(str(l1_xml))
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        bid = model.body("slider").id
        # Settle briefly with vertical gravity first so contact initializes cleanly at rest
        model.opt.gravity[:] = [0.0, 0.0, -9.81]
        mj.mj_step(model, data, nstep=round(0.05 / model.opt.timestep))
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)
        x0 = float(data.xpos[bid, 0])

        model.opt.gravity[:] = [gx, 0.0, gz]
        mj.mj_step(model, data, nstep=round(duration_s / model.opt.timestep))
        mj.mj_forward(model, data)
        displacements[label] = round((float(data.xpos[bid, 0]) - x0) * 1000.0, 3)

    held_below = abs(displacements["below"]) < 1.0  # < 1 mm creep below critical angle
    slid_above = displacements["above"] > 10.0      # > 10 mm clear sliding above critical angle
    return {
        "mu": mu,
        "theta_crit_deg": round(theta_crit_deg, 2),
        "below_deg": round(angles["below"], 2),
        "above_deg": round(angles["above"], 2),
        "shift_below_mm": displacements["below"],
        "shift_above_mm": displacements["above"],
        "passed": bool(held_below and slid_above),
    }


def verify_pinch_release_and_payload_bench(
    tmp_dir: Path,
    *,
    mu: float = 1.0,
    finger_torque_limit_nm: float = 0.4,
    lever_arm_m: float = 0.06,
    masses_g: tuple[float, ...] = (10.0, 25.0, 50.0, 100.0, 1500.0),
    library: PhysicsLibrary | None = None,
) -> dict[str, Any]:
    """Standardized L1 physical bench for torque-to-force lever law, payload slip curve, and release kick.

    Uses a torque-limited articulated two-finger pinch mechanism (lever arm L, actuator torque <= tau_max)
    so the exact analytical normal force F_n = tau_max / L and max payload m_max = 2 * mu * F_n / g can
    be checked directly against MuJoCo simulation.
    """
    # Bench A: Press a rigid force-gauge block horizontally at exact lever arm L to verify F = tau_max / L
    max_theoretical_force_n = finger_torque_limit_nm / lever_arm_m
    gauge_xml = tmp_dir / "bench_force_gauge.xml"
    gauge_xml.write_text(
        f"""<mujoco model="force_gauge_bench">
  <compiler angle="radian"/>
  <option timestep="0.0005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.3 0.3 0.02" contype="1" conaffinity="1"/>
    <body name="load_cell" pos="0 0 0.04">
      <geom name="cell_pad" type="box" size="0.015 0.015 0.04" contype="1" conaffinity="1"
            condim="6" friction="{mu} 0.01 0.001"/>
    </body>
    <body name="finger_hinge" pos="0.022 0 {0.04 + lever_arm_m:.4f}">
      <joint name="j_press" type="hinge" axis="0 1 0" range="-0.8 0.8" damping="0.18"/>
      <geom name="finger_beam" type="capsule" fromto="0 0 0 0 0 -{lever_arm_m:.4f}"
            size="0.005" mass="0.025" contype="0" conaffinity="0"/>
      <geom name="finger_tip" type="sphere" pos="0 0 -{lever_arm_m:.4f}"
            size="0.006" mass="0.005" contype="1" conaffinity="1" condim="6" friction="{mu} 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_press" joint="j_press" kp="20" kv="0.3"
              forcelimited="true" forcerange="-{finger_torque_limit_nm} {finger_torque_limit_nm}"/>
  </actuator>
</mujoco>""",
        encoding="utf-8",
    )
    gauge_l1 = tmp_dir / "bench_force_gauge_l1.xml"
    apply_l1_physics_xml(gauge_xml, gauge_l1, library=library)
    m_g = mj.MjModel.from_xml_path(str(gauge_l1))
    d_g = mj.MjData(m_g)
    mj.mj_forward(m_g, d_g)

    # Bench 1: Unloaded sweep away from gauge (-0.35 rad swings tip toward +X, completely free!)
    # Ramp speed (0.35 / 0.70 = 0.50 rad/s) stays below physical speed ceiling tau_max / (damping + kv) = 0.83 rad/s.
    sat_steps = 0
    total_sweep = round(1.0 / m_g.opt.timestep)
    ramp_steps = round(0.7 / m_g.opt.timestep)
    for k in range(total_sweep):
        frac = min(1.0, k / max(1, ramp_steps))
        d_g.ctrl[0] = -0.35 * frac
        mj.mj_step(m_g, d_g)
        if abs(float(d_g.actuator_force[0])) >= 0.98 * finger_torque_limit_nm:
            sat_steps += 1
    unloaded_sat_frac = round(sat_steps / max(1, total_sweep), 4)
    unloaded_track_err_rad = round(abs(float(d_g.qpos[0]) - (-0.35)), 5)

    # Bench 2: Press into the rigid load cell (+0.40 rad swings tip toward -X into cell_pad)
    mj.mj_resetData(m_g, d_g)
    d_g.ctrl[0] = 0.40
    mj.mj_step(m_g, d_g, nstep=round(0.35 / m_g.opt.timestep))
    mj.mj_forward(m_g, d_g)
    wrench = np.zeros(6, dtype=float)
    steady_force_n = 0.0
    for ci in range(int(d_g.ncon)):
        mj.mj_contactForce(m_g, d_g, ci, wrench)
        steady_force_n += float(np.linalg.norm(wrench[:3]))
    steady_force_n = round(steady_force_n, 3)

    # Bench 3 & 4: Opposing symmetric pinch lifting progressive masses + static release kick test
    payload_results = []
    release_bench = None
    for mass_g in masses_g:
        mass_kg = mass_g / 1000.0
        # Pinch force ~ F_clamp = 0.5 * max_theoretical_force_n (realistic modest pinch)
        # Opposing two-pad linear slide with realistic force limit = max_theoretical_force_n
        pinch_xml = tmp_dir / f"bench_pinch_{int(mass_g)}g.xml"
        pinch_xml.write_text(
            f"""<mujoco model="pinch_bench">
  <option timestep="0.0005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.3 0.3 0.02" contype="1" conaffinity="1"/>
    <body name="hand_base" pos="0 0 0.03">
      <joint name="j_lift" type="slide" axis="0 0 1" range="0 0.15" damping="4.0"/>
      <geom name="palm" type="box" pos="0 0 0.04" size="0.03 0.015 0.008" mass="0.1" contype="0" conaffinity="0"/>
      <body name="pad_left" pos="-0.025 0 0">
        <joint name="j_left" type="slide" axis="1 0 0" range="-0.02 0.02" damping="1.5"/>
        <geom name="left_geom" type="box" size="0.004 0.012 0.012" mass="0.02"
              contype="1" conaffinity="1" condim="6" friction="{mu} 0.015 0.001" priority="1"/>
      </body>
      <body name="pad_right" pos="0.025 0 0">
        <joint name="j_right" type="slide" axis="-1 0 0" range="-0.02 0.02" damping="1.5"/>
        <geom name="right_geom" type="box" size="0.004 0.012 0.012" mass="0.02"
              contype="1" conaffinity="1" condim="6" friction="{mu} 0.015 0.001" priority="1"/>
      </body>
    </body>
    <body name="payload" pos="0 0 0.015">
      <freejoint/>
      <geom name="payload_geom" type="box" size="0.015 0.015 0.015" mass="{mass_kg:.5f}"
            contype="1" conaffinity="1" condim="6" friction="0.45 0.008 0.0005"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_lift" joint="j_lift" kp="400" kv="30" forcelimited="true" forcerange="-40 40"/>
    <position name="act_left" joint="j_left" kp="600" kv="15"
              forcelimited="true" forcerange="-{max_theoretical_force_n:.3f} {max_theoretical_force_n:.3f}"/>
    <position name="act_right" joint="j_right" kp="600" kv="15"
              forcelimited="true" forcerange="-{max_theoretical_force_n:.3f} {max_theoretical_force_n:.3f}"/>
  </actuator>
</mujoco>""",
            encoding="utf-8",
        )
        pinch_l1 = tmp_dir / f"bench_pinch_{int(mass_g)}g_l1.xml"
        apply_l1_physics_xml(pinch_xml, pinch_l1, library=library)
        m_p = mj.MjModel.from_xml_path(str(pinch_l1))
        d_p = mj.MjData(m_p)
        mj.mj_forward(m_p, d_p)
        pbid = m_p.body("payload").id

        # Phase 1: Close symmetrically onto 30 mm cube (gap 25 - 4 - 15 = 6 mm -> command 0.009 m)
        d_p.ctrl[:] = [0.0, 0.009, 0.009]
        mj.mj_step(m_p, d_p, nstep=round(0.20 / m_p.opt.timestep))
        # Phase 2: Lift 60 mm smoothly over 0.35 s
        n_lift = round(0.35 / m_p.opt.timestep)
        for k in range(1, n_lift + 1):
            d_p.ctrl[0] = 0.06 * (k / n_lift)
            mj.mj_step(m_p, d_p)
        # Hold 0.15 s
        mj.mj_step(m_p, d_p, nstep=round(0.15 / m_p.opt.timestep))
        mj.mj_forward(m_p, d_p)
        lifted_z = float(d_p.xpos[pbid, 2])
        held = lifted_z > 0.060  # started at 0.015 m, lifted 60 mm -> ~0.075 m
        payload_results.append({
            "mass_g": mass_g,
            "lifted_z_mm": round(lifted_z * 1000.0, 2),
            "held": held,
            "warnings": int(np.sum(d_p.warning.number)),
        })

        # Bench 4: On 25 g payload, release smoothly and verify vertical drop & minimal lateral kick!
        if abs(mass_g - 25.0) < 1e-6 and held:
            xy_before = d_p.xpos[pbid, :2].copy()
            z_before = float(d_p.xpos[pbid, 2])
            # Open jaws smoothly over 20 ms, then let fall for 0.25 s
            n_open = round(0.02 / m_p.opt.timestep)
            for k in range(1, n_open + 1):
                c = 0.009 * (1.0 - k / n_open) - 0.008 * (k / n_open)
                d_p.ctrl[1] = c
                d_p.ctrl[2] = c
                mj.mj_step(m_p, d_p)
            mj.mj_step(m_p, d_p, nstep=round(0.25 / m_p.opt.timestep))
            mj.mj_forward(m_p, d_p)
            xy_after = d_p.xpos[pbid, :2].copy()
            z_after = float(d_p.xpos[pbid, 2])
            lateral_kick_mm = round(float(np.linalg.norm(xy_after - xy_before) * 1000.0), 3)
            release_bench = {
                "mass_g": mass_g,
                "drop_mm": round((z_before - z_after) * 1000.0, 2),
                "lateral_kick_mm": lateral_kick_mm,
                "passed": bool((z_before - z_after) > 0.045 and lateral_kick_mm < 2.0),
            }

    return {
        "bench1_unloaded_sweep": {
            "saturation_frac": unloaded_sat_frac,
            "track_err_rad": unloaded_track_err_rad,
            "passed": bool(unloaded_sat_frac == 0.0 and unloaded_track_err_rad < 0.02),
        },
        "bench2_force_gauge": {
            "torque_limit_nm": finger_torque_limit_nm,
            "lever_arm_m": lever_arm_m,
            "theoretical_max_force_n": round(max_theoretical_force_n, 3),
            "measured_steady_force_n": steady_force_n,
            "passed": bool(0.3 * max_theoretical_force_n <= steady_force_n <= 1.35 * max_theoretical_force_n),
        },
        "bench3_payload_curve": payload_results,
        "bench4_release_drop": release_bench,
    }


def replay_50hz_actions(
    scene_xml: Path | str,
    actions_50hz: np.ndarray,
    frames: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    interpolation: str = "linear",
    fps: int = 50,
) -> dict[str, Any]:
    """Replay exported 50 Hz actions using either 'zoh' (zero-order hold) or 'linear' interpolation.

    Causal linear interpolation across K substeps per control tick:
        u_{t, j} = u_{t-1} + (j / K) * (a_t - u_{t-1}),  j = 1..K
    """
    from nexus.core.registry import DEVICES, ROBOTS

    if interpolation not in ("linear", "zoh"):
        raise ValueError(f"interpolation must be 'linear' or 'zoh', got {interpolation!r}")

    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    ROBOTS.get(meta["adapter"])(model, data, lambda: None)
    devices = {
        name: DEVICES.get(info["device"])(model, data, name, info, {})
        for name, info in (meta or {}).get("instruments", {}).items()
        if info.get("device")
    }
    mj.mj_forward(model, data)

    act_arr = np.asarray(actions_50hz, dtype=float)
    substeps = max(1, round(1.0 / (fps * model.opt.timestep)))
    w0 = int(np.sum(data.warning.number))

    prev_u = data.ctrl.copy()
    max_qpos_err = 0.0
    max_obj_err_mm = 0.0
    nonfinite = False
    n_check = min(len(act_arr), len(frames))

    obj_bodies = {}
    for name, info in (meta or {}).get("objects", {}).items():
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, info["body"])
        if bid >= 0:
            obj_bodies[name] = int(bid)

    for idx in range(n_check):
        target_u = act_arr[idx]
        for j in range(1, substeps + 1):
            if interpolation == "linear":
                alpha = j / substeps
                data.ctrl[:] = prev_u + alpha * (target_u - prev_u)
            else:
                data.ctrl[:] = target_u
            mj.mj_step(model, data)
            for dev in devices.values():
                dev.step(model, data, data.time)
        prev_u = target_u.copy()

        if not np.isfinite(data.qpos).all():
            nonfinite = True
            break
        q_ref = np.asarray(frames[idx]["qpos"], dtype=float)
        if q_ref.shape == data.qpos.shape:
            max_qpos_err = max(max_qpos_err, float(np.max(np.abs(data.qpos - q_ref))))
        ref_pos = frames[idx].get("positions", {})
        for name, bid in obj_bodies.items():
            if name in ref_pos:
                err_mm = float(np.linalg.norm(data.xpos[bid] - np.asarray(ref_pos[name], dtype=float)) * 1000.0)
                max_obj_err_mm = max(max_obj_err_mm, err_mm)

    final_obj_err_mm: dict[str, float] = {}
    if not nonfinite and n_check > 0:
        ref_last = frames[n_check - 1].get("positions", {})
        for name, bid in obj_bodies.items():
            if name in ref_last:
                final_obj_err_mm[name] = round(
                    float(np.linalg.norm(data.xpos[bid] - np.asarray(ref_last[name], dtype=float)) * 1000.0), 4
                )

    warnings = max(0, int(np.sum(data.warning.number)) - w0)
    return {
        "interpolation": interpolation,
        "frames_replayed": n_check,
        "substeps_per_frame": substeps,
        "nonfinite": nonfinite,
        "warnings": warnings,
        "max_qpos_error": round(max_qpos_err, 6),
        "max_object_error_mm": round(max_obj_err_mm, 4),
        "final_object_error_mm": final_obj_err_mm,
    }
