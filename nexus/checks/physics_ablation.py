"""Physics anti-shortcut verifiers: deterministic control replay, open-jaw drop, and friction ablation.

Inspired by Narcissus (arXiv:2612.26114) and open-jaw / friction-ablation controls:
- Control-only replay proves recorded trajectories arise strictly from native actuators without teleports or hidden forces.
- Open-jaw drop proves a held object falls under gravity once the end-effector opens (no hidden welds/glue).
- Friction ablation proves a held object slips when sliding friction is reduced near zero (true frictional contact).
"""
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from nexus.core.registry import DEVICES, ROBOTS


def verify_control_replay(
    scene_xml: Path | str,
    controls: np.ndarray,
    frames: list[dict[str, Any]],
    adapter_name: str,
    *,
    meta: dict | None = None,
    plan_params: dict | None = None,
    qpos_tol: float = 1e-4,
) -> dict[str, Any]:
    """Replay recorded control vectors on a clean MjData and check state divergence."""
    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    adapter = ROBOTS.get(adapter_name)
    adapter.initialize(model, data)

    devices = {}
    if meta:
        devices = {
            name: DEVICES.get(info["device"])(model, data, name, info, plan_params or {})
            for name, info in meta.get("instruments", {}).items()
            if info.get("device")
        }

    ctrl_arr = np.asarray(controls, dtype=float)
    stride = round(0.02 / model.opt.timestep)
    max_err = 0.0
    term_err = 0.0
    warnings_total = 0
    checked = 0

    for step_idx, ctrl in enumerate(ctrl_arr, 1):
        data.ctrl[:] = ctrl
        mj.mj_step(model, data)
        for device in devices.values():
            device.step(model, data, data.time)
        if step_idx % stride == 0 and checked < len(frames):
            warnings_total += int(np.sum(data.warning.number))
            expected_qpos = np.asarray(frames[checked]["qpos"], dtype=float)
            err = float(np.max(np.abs(data.qpos - expected_qpos)))
            max_err = max(max_err, err)
            term_err = err
            checked += 1

    passed = (checked == len(frames)) and (warnings_total == 0) and (max_err <= qpos_tol)
    return {
        "passed": bool(passed),
        "checked_frames": checked,
        "expected_frames": len(frames),
        "max_qpos_error": max_err,
        "terminal_qpos_error": term_err,
        "warnings": warnings_total,
        "tolerance": qpos_tol,
    }


def _fork_at_frame(scene_xml: Path | str, frame: dict[str, Any]) -> tuple[mj.MjModel, mj.MjData]:
    model = mj.MjModel.from_xml_path(str(scene_xml))
    data = mj.MjData(model)
    data.qpos[:] = np.asarray(frame["qpos"], dtype=float)
    if "ctrl" in frame:
        data.ctrl[:] = np.asarray(frame["ctrl"], dtype=float)
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)
    return model, data


def verify_open_jaw_drop(
    scene_xml: Path | str,
    lifted_frame: dict[str, Any],
    object_name: str,
    adapter_name: str,
    *,
    drop_duration: float = 0.35,
    min_drop_m: float = 0.015,
) -> dict[str, Any]:
    """Fork simulation at a lifted state, open the gripper, and verify gravity drops the object."""
    model, data = _fork_at_frame(scene_xml, lifted_frame)
    body_id = model.body(object_name).id
    z_before = float(data.xpos[body_id, 2])

    adapter_cls = ROBOTS.get(adapter_name)
    robot = adapter_cls(model, data, lambda: None)
    # Restore lifted state because adapter.__init__ may call initialize() on servos.
    data.qpos[:] = np.asarray(lifted_frame["qpos"], dtype=float)
    if "ctrl" in lifted_frame:
        data.ctrl[:] = np.asarray(lifted_frame["ctrl"], dtype=float)
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    robot.open_gripper()
    nstep = max(1, round(drop_duration / model.opt.timestep))
    mj.mj_step(model, data, nstep=nstep)
    mj.mj_forward(model, data)

    z_after = float(data.xpos[body_id, 2])
    drop_m = z_before - z_after
    return {
        "passed": bool(drop_m >= min_drop_m),
        "object": object_name,
        "z_before_m": round(z_before, 5),
        "z_after_m": round(z_after, 5),
        "drop_m": round(drop_m, 5),
        "min_drop_m": min_drop_m,
    }


def verify_friction_ablation(
    scene_xml: Path | str,
    lifted_frame: dict[str, Any],
    object_name: str,
    *,
    hold_duration: float = 0.30,
    low_friction: float = 0.002,
    min_slip_m: float = 0.005,
) -> dict[str, Any]:
    """Fork simulation at a lifted state, reduce object friction near zero, and verify slip under gravity."""
    model, data = _fork_at_frame(scene_xml, lifted_frame)
    body_id = model.body(object_name).id
    pos_before = data.xpos[body_id].copy()

    # Scale sliding/torsional/rolling friction near zero on the object and contacting geoms.
    root_id = int(model.body_rootid[body_id])
    for g in range(model.ngeom):
        if int(model.body_rootid[model.geom_bodyid[g]]) == root_id:
            model.geom_friction[g] = [low_friction, low_friction * 0.1, low_friction * 0.01]
            # Lower contact pair friction override priority so low_friction actually takes effect.
            model.geom_priority[g] = max(int(model.geom_priority.max()) + 1, 5)
    mj.mj_forward(model, data)

    nstep = max(1, round(hold_duration / model.opt.timestep))
    mj.mj_step(model, data, nstep=nstep)
    mj.mj_forward(model, data)

    pos_after = data.xpos[body_id].copy()
    slip_m = float(np.linalg.norm(pos_after - pos_before))
    drop_z_m = float(pos_before[2] - pos_after[2])
    return {
        "passed": bool(slip_m >= min_slip_m and drop_z_m >= min_slip_m * 0.5),
        "object": object_name,
        "slip_m": round(slip_m, 5),
        "drop_z_m": round(drop_z_m, 5),
        "low_friction": low_friction,
        "min_slip_m": min_slip_m,
    }
