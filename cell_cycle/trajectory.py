"""Time-align the O6 capture without turning the equipment into robot actions."""

import json
import shutil

import mujoco as mj
import numpy as np

from .pickup_model import build_model
from .source import dump

FPS = 50
STRIDE = 5  # Five 4 ms targets in each 20 ms observation interval.
GOAL = "g2_o6_cell_cycle"
INSTRUCTION = "用双臂取镊、叠装扣式电池、移液、合壳、手动压封、卸压并将成品放回桌面。"
BASE = ("base_x", "base_y", "base_yaw")
ARMS = tuple(
    f"idx{offset + i}_arm_{side}_joint{i}"
    for offset, side in ((20, "l"), (60, "r"))
    for i in range(1, 8)
)
ACTIVE = (
    "thumb_cmc_yaw",
    "thumb_cmc_pitch",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
)
PASSIVE = ("thumb_ip", "index_dip", "middle_dip", "ring_dip", "pinky_dip")
STATE = BASE + ARMS + tuple(side + name for side in ("lh_", "rh_") for name in ACTIVE + PASSIVE)
ACTION = BASE + ARMS + tuple(side + name for side in ("lh_", "rh_") for name in ACTIVE)
ACTUATORS = tuple(name + ("_target" if name in BASE + ARMS else "_act") for name in ACTION)
INSTRUMENTS = (
    "pipette_plunger_target",
    "pipette_ejector_target",
    "press_ram_target",
    "press_handle_target",
    "press_valve_target",
)


def align(record, model, intervals):
    ctrl, qpos, t, stage = (record[key] for key in ("ctrl", "qpos", "t", "stage"))
    n = len(ctrl)
    if (
        ctrl.shape != (n, model.nu)
        or qpos.shape != (n + 1, model.nq)
        or stage.shape != (n + 1,)
        or t.shape != (n + 1,)
        or n < STRIDE
        or not np.isfinite(ctrl).all()
        or not np.isfinite(qpos).all()
        or not np.allclose(t, np.arange(n + 1) / (FPS * STRIDE), rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid 250 Hz controls or observations")
    if len(intervals) != 15 or stage[-1] != 15:
        raise ValueError("Expected all 15 stages")
    start = 0
    for i, interval in enumerate(intervals, 1):
        stop = interval["stop_control"]
        if (
            interval["stage"] != i
            or interval["first_control"] != start
            or not start < stop <= n
            or not np.all(stage[start:stop] == i)
            or not np.allclose(
                [t[start], t[stop]], [interval["start_s"], interval["end_s"]], rtol=0, atol=1e-10
            )
        ):
            raise ValueError(f"Invalid boundaries for stage {i}")
        start = stop
    if start != n:
        raise ValueError("Missing final control interval")

    names = [model.actuator(i).name for i in range(model.nu)]
    if set(names) != set(ACTUATORS + INSTRUMENTS):
        raise ValueError("Unexpected O6 actuator layout")
    action_idx = [names.index(name) for name in ACTUATORS]
    for index, joint in zip(action_idx, ACTION, strict=True):
        if (
            model.actuator_trntype[index] != mj.mjtTrn.mjTRN_JOINT
            or model.actuator_trnid[index, 0] != model.joint(joint).id
        ):
            raise ValueError(f"Incorrect actuator linkage for {joint}")
    if np.any(ctrl[:, [names.index(name) for name in INSTRUMENTS]]):
        raise ValueError("Unexpected direct equipment command")
    addresses = [int(model.joint(name).qposadr[0]) for name in STATE]
    rows = np.arange(0, n + 1, STRIDE)
    chunks = ctrl[: rows[-1]].reshape(-1, STRIDE, model.nu)
    # The standard raw convention stores the previous interval's action at row i+1.
    initial = mj.MjData(model)
    mj.mj_setState(model, initial, record["initial_state"], mj.mjtState.mjSTATE_INTEGRATION)
    return dict(
        time_s=t[rows],
        stage=stage[rows],
        qpos=qpos[rows],
        actuator_names=np.array(names),
        applied_ctrl=np.vstack((initial.ctrl, chunks[:, 0])),
        control_index=rows,
        state=qpos[rows][:, addresses],
        action_chunk=chunks[:, :, action_idx],
        stage_chunk=stage[: rows[-1]].reshape(-1, STRIDE),
    )


def write_raw(source, raw):
    manifest = json.loads((source / "timeline.json").read_bytes())
    model = build_model(source, retainer=True)
    with np.load(source / "timeline.npz", allow_pickle=False) as record:
        aligned = align(record, model, manifest["intervals"])
        pressure = record["trace"][:, 4]
        press_start = int(record["press_start"])
        native_steps = len(record["ctrl"])
    frames = len(aligned["action_chunk"])
    np.savez_compressed(raw / "trajectory.npz", **aligned)
    # Keep the exact terminal state and sub-frame tail. Do not round to another video frame.
    for name in ("timeline.npz", "timeline.json", "meter.npz", "measurements.json"):
        shutil.copyfile(source / name, raw / name)

    with np.load(source / "meter.npz", allow_pickle=False) as meter:
        volume = np.column_stack(
            [meter[k] for k in ("aspirated_uL", "dispensed_uL", "retained_uL")]
        )
    dose_start = manifest["intervals"][6]["first_control"]
    with (raw / "physics.jsonl").open("w", encoding="utf-8") as stream:
        for i, index in enumerate(aligned["control_index"]):
            sample = (index - dose_start) * 16 - 1
            taken, given, retained = (
                volume[min(sample, len(volume) - 1)] if sample >= 0 else (0.0, 0.0, 0.0)
            )
            row = dict(
                t=float(aligned["time_s"][i]),
                stage=int(aligned["stage"][i]),
                control_index=int(index),
                aspirated_uL=taken,
                dispensed_uL=given,
                retained_uL=retained,
                pressure_Pa=pressure[index - press_start] if index >= press_start else 0.0,
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    spec = dict(
        fps=FPS,
        control_hz=FPS * STRIDE,
        solver_hz=4000,
        recorded_time_origin_s=0,
        actuator_names=ACTUATORS,
        observation_fields=STATE,
        action_fields=ACTION,
        instrument_actuators_in_raw_only=INSTRUMENTS,
        observation="Measured positions at i/50 s. Base x and y in metres, all other fields in radians.",
        action="First applied position target at i/50 s. Same units as observation. No normalization.",
        action_chunk="Five consecutive 29-D targets, offset first, at 0, 4, 8, 12, 16 ms.",
        stage_chunk="One-based stage id for each of the five commands. See raw/timeline.json.",
        raw_observation_terminal_retained=True,
        native_controls=native_steps,
        native_tail_controls=native_steps - frames * STRIDE,
        native_duration_s=manifest["duration_s"],
        terminal_state="raw/timeline.npz: terminal_state and qpos[-1]",
    )
    dump(raw / "control-spec.json", spec)
    return frames
