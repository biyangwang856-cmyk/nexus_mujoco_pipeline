"""Independently integrate every control in a cell assembly recording.

All saved poses and checkpoints after the initial state are read-only references.
The source directory supplies data only. The physics implementation is local.
"""

import xml.etree.ElementTree as ET
import zipfile
import zlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .pickup_model import build_model
from .source import dump, verify
from .trajectory import INSTRUMENTS, BASE
from .hydraulic_press import Circuit

STATE = mj.mjtState.mjSTATE_INTEGRATION


def state(m, d):
    value = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, value, STATE)
    return value


def smooth(t):
    s = np.clip(t, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def blade_law(m, a, rolling=0.005):
    """The effective contact area increases as the fingers settle on the blades."""
    a0 = np.array([0.925, 0.95, 0.001])
    a1 = np.array([0.99, 0.9995, 0.00006])
    for key in ("a", "b"):
        g = m.geom("tw_blade_" + key)
        g.condim[0] = 6
        g.priority[0] = 3
        g.friction[:] = [1.35, 0.014, rolling]
        g.solref[:] = [0.012 + (0.00125 - 0.012) * a, 1.0]
        g.solimp[:3] = a0 + (a1 - a0) * a


class ManualPress:
    """Measured handle/valve movement drives the hydraulic and crimp models."""

    def __init__(self, m, d):
        self.hinges = m.jnt_qposadr[
            [m.joint(f"crimp_hinge_{j:02d}").id for j in range(32)]
        ]
        self.rest = m.qpos_spring[self.hinges].copy()
        self.circuit = Circuit()
        self.ram, self.handle, self.valve = (
            m.joint(name).qposadr[0]
            for name in ("press_ram_slide", "press_pump_hinge", "press_valve_hinge")
        )
        self.last_angle = float(d.qpos[self.handle])
        self.reactions = (0.0, 0.0)
        self.allowed = m.jnt_dofadr[
            [m.joint(k).id for k in ("press_ram_slide", "press_pump_hinge")]
        ]
        self.maximum = 0.0

    def trace(self):
        return (self.circuit.pressure, self.rest.min(), self.rest.max())

    def step(self, m, d, count):
        for _ in range(count):
            np.maximum(
                self.rest, np.minimum(0.90, d.qpos[self.hinges] - 0.105), out=self.rest
            )
            m.qpos_spring[self.hinges] = self.rest
            angle = float(d.qpos[self.handle])
            forces = self.circuit.advance(
                m.opt.timestep,
                angle - self.last_angle,
                d.qpos[self.valve],
                d.qpos[self.ram],
            )
            # Replace only the prior hydraulic contribution on these two DOFs.
            for dof, new, old in zip(self.allowed, forces, self.reactions, strict=True):
                d.qfrc_applied[dof] += new - old
            self.last_angle, self.reactions = angle, forces
            mj.mj_step(m, d)
            self.maximum = max(self.maximum, self.circuit.pressure)


def start_station(source, f):
    """Load the single permitted integration checkpoint at time zero."""
    q, ctrl = f["qpos"], f["ctrl"]
    m = build_model(source, retainer=True)
    d = mj.MjData(m)
    if f["initial_state"].shape != (mj.mj_stateSize(m, STATE),):
        raise ValueError("Wrong initial state size")
    if m.opt.timestep != f["dt"] or (m.nq, m.nu) != (q.shape[1], ctrl.shape[1]):
        raise ValueError("Model and recording are incompatible")
    blocked = (*INSTRUMENTS, *(name + "_target" for name in BASE))
    if np.any(ctrl[:, [m.actuator(name).id for name in blocked]]):
        raise ValueError("Direct equipment or base command in recording")
    mj.mj_setState(m, d, f["initial_state"], STATE)
    if d.time or d.xfrc_applied.any() or d.qfrc_applied.any():
        raise ValueError("Unexpected time or applied force in initial state")
    return m, d


def advance_station(m, d, f, ctrl):
    """Yield after each native command. Callers own all reference comparisons."""
    steps = f["solver_steps"]
    press_start = int(f["press_start"])
    pump_start = int(f["pump_start"])
    local_press_time = np.r_[0, np.cumsum(steps[press_start:])] * f["dt"]
    update = f["blade_update"]
    drive = None
    # The inner contact ring becomes load-bearing only after lid seating.
    ring = [m.geom(f"inner_liner_{j:02d}").id for j in range(32)]
    m.geom_contype[ring] = m.geom_conaffinity[ring] = 0
    for i in range(len(ctrl)):
        if update[0] <= i < update[1]:
            blade_law(m, smooth(((i - int(update[0])) * 0.004 - 0.06) / 0.30))
        if i == press_start:
            m.geom_contype[ring] = m.geom_conaffinity[ring] = 1
        if i >= press_start:
            elapsed = float(local_press_time[i - press_start])
            ramp = float(f["ramp"])
            if elapsed < max(ramp, 0.004) + 0.004:
                blade_law(
                    m,
                    smooth(min(1.0, (i - press_start) * 0.004 / ramp)) if ramp else 1.0,
                    float(f["roll"]),
                )
        d.ctrl[:] = ctrl[i]
        if i >= pump_start:
            if drive is None:
                drive = ManualPress(m, d)
            drive.step(m, d, int(steps[i]))
        else:
            mj.mj_step(m, d, nstep=int(steps[i]))
        active = np.flatnonzero(d.qfrc_applied)
        if (
            d.warning.number.any()
            or d.xfrc_applied.any()
            or not np.isfinite(d.qvel).all()
            or not np.isfinite(d.qfrc_applied).all()
            or (
                len(active)
                and (drive is None or not np.isin(active, drive.allowed).all())
            )
        ):
            raise RuntimeError(
                f"Warning, external force or non-finite dynamics at control {i}"
            )
        yield drive


def _integrate(source, f, checks):
    t, q, ctrl, steps, stage = [
        f[k] for k in ("t", "qpos", "ctrl", "solver_steps", "stage")
    ]
    n = len(ctrl)
    press_start = int(f["press_start"])
    pump_start = int(f["pump_start"])
    m, d = start_station(source, f)
    commands = advance_station(m, d, f, ctrl)
    joint_names = (
        "press_pump_hinge",
        "press_ram_slide",
        "press_valve_hinge",
        "press_unload_slide",
    )
    press_joints = m.jnt_qposadr[[m.joint(k).id for k in joint_names]]
    trace = f["trace"]
    ends = dict(zip(f["state_rows"], f["boundary_states"], strict=True))
    rows, bounds = [], []
    worst = 0.0
    drive = None
    last = None
    errors = []
    for i in range(n + 1):
        sn = int(stage[i])
        error = float(np.max(np.abs(d.qpos - q[i])))
        worst = max(worst, error)
        if not np.isfinite(error):
            raise RuntimeError(f"Non-finite state at row {i}")
        if error > 0:
            errors.append(
                {
                    "row": i,
                    "qpos_error": error,
                    "column": int(np.argmax(abs(d.qpos - q[i]))),
                }
            )
            break
        if i in ends:
            delta = float(np.max(abs(state(m, d) - ends[i])))
            if not np.isfinite(delta):
                raise RuntimeError(f"Non-finite checkpoint at row {i}")
            bounds.append({"row": i, "time_s": float(t[i]), "integration_error": delta})
            if delta > 0:
                errors.append(bounds[-1])
                break
        if press_start <= i:
            row = trace[i - press_start]
            internal = drive.trace() if drive else (0.0, 0.0, 0.0)
            if not np.array_equal(d.qpos[press_joints], row[:4]) or not np.array_equal(
                internal, row[4:]
            ):
                errors.append({"row": i, "error": "press trace mismatch"})
                break
        if i == n:
            break
        if sn != last:
            print(f"Stage {sn:02d} at {t[i]:.4f} s", flush=True)
            rows.append({"stage": sn, "time_s": float(t[i]), "first_control": i})
            last = sn
        drive = next(commands)
    if not errors:
        if not np.array_equal(drive.rest, f["plastic"]):
            errors.append(
                {"plastic_error": float(np.max(abs(drive.rest - f["plastic"])))}
            )
    return dict(
        passed=not errors,
        replay_matches=not errors,
        mujoco_version=mj.__version__,
        numpy_version=np.__version__,
        scene_sha256=checks["scene_sha256"],
        timeline_sha256=checks["files"]["timeline.npz"],
        duration_s=float(t[i]),
        physics_steps=int(steps[:i].sum()),
        control_rows=i,
        matched_positions=i + int(not errors),
        max_qpos_error=worst,
        stages=rows,
        source_boundaries=bounds,
        peak_pressure_Pa=drive.maximum if drive else None,
        liner_contact_from_s=float(t[press_start]),
        press_trace_samples=max(0, i - press_start + 1),
        hydraulic_response_from_s=float(t[pump_start]),
        errors=errors,
    )


def _validate(data: dict, manifest: dict) -> None:
    """Validate intervals before using them to index any live model state."""

    def array(key, shape, kinds="f"):
        x = data[key]
        if x.shape != shape or x.dtype.kind not in kinds or not np.isfinite(x).all():
            raise ValueError(f"Invalid shape, type or non-finite values in {key}")
        return x

    ctrl = data["ctrl"]
    if ctrl.ndim != 2 or not len(ctrl) or data["qpos"].ndim != 2:
        raise ValueError("Missing control or position samples")
    n = len(ctrl)
    array("ctrl", ctrl.shape)
    array("qpos", (n + 1, data["qpos"].shape[1]))
    dt = float(array("dt", ()))
    steps = array("solver_steps", (n,), "iu")
    times = array("t", (n + 1,))
    if (
        dt != 0.00025
        or not np.all(steps == 16)
        or not np.array_equal(times, np.arange(n + 1) * 16 * dt)
        or int(steps.sum()) != manifest["solver_steps"]
        or not np.isclose(times[-1], manifest["duration_s"], atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid control intervals or duration")

    stage = array("stage", (n + 1,), "iu")
    changes = np.r_[0, np.flatnonzero(np.diff(stage[:-1])) + 1, n]
    if (
        not np.array_equal(stage[changes[:-1]], np.arange(1, 16))
        or stage[-1] != stage[-2]
    ):
        raise ValueError("The complete 15-stage cycle is required")
    for sn, (start, end, row) in enumerate(
        zip(changes[:-1], changes[1:], manifest["intervals"], strict=True), 1
    ):
        if (row["stage"], row["first_control"], row["stop_control"]) != (
            sn,
            start,
            end,
        ) or not np.allclose(
            [row["start_s"], row["end_s"]], times[[start, end]], atol=1e-12, rtol=0
        ):
            raise ValueError(f"Inconsistent stage interval {sn}")

    # The four independently generated sections meet after stages 6, 8, 10 and 15.
    boundaries = array("state_rows", (5,), "iu")
    if not np.array_equal(boundaries, changes[[0, 6, 8, 10, 15]]):
        raise ValueError("Incomplete or reordered integration checkpoints")
    if not np.array_equal(data["source_parts"], ["lower", "dose", "lid", "press"]):
        raise ValueError("Unexpected source sections")
    for part, start, end, row in zip(
        data["source_parts"],
        boundaries[:-1],
        boundaries[1:],
        manifest["sources"],
        strict=True,
    ):
        if (row["operation"], row["start_control"], row["stop_control"]) != (
            part,
            start,
            end,
        ):
            raise ValueError(f"Wrong source boundaries for {part}")
    size = data["initial_state"].size
    states = array("boundary_states", (len(boundaries), size))
    if not np.array_equal(
        states[0], array("initial_state", (size,))
    ) or not np.array_equal(states[-1], array("terminal_state", (size,))):
        raise ValueError("First or last checkpoint disagrees with its saved state")

    start, end = array("blade_update", (2,), "iu")
    if not start == changes[3] < end <= changes[4]:
        raise ValueError("Invalid tweezer material transition")
    press_start = int(array("press_start", (), "iu"))
    pump_start = int(array("pump_start", (), "iu"))
    press = manifest["press"]
    if (
        press_start != changes[10]
        or not changes[12] <= pump_start < changes[13]
        or not array("retainer", (), "b")
        or press["retainer"] is not True
        or not np.allclose(
            [press["activation_s"], press["pump_enabled_s"]],
            times[[press_start, pump_start]],
            atol=1e-12,
            rtol=0,
        )
        or array("roll", ()) != press["rolling_friction"]
        or data["roll"] < 0
        or array("ramp", ()) != press["transition_s"]
        or data["ramp"] < 0
    ):
        raise ValueError("Inconsistent press activation or contact settings")
    array("trace", (n + 1 - press_start, 7))
    array("plastic", (32,))


def _load(folder: Path, checks: dict) -> dict:
    timeline = folder / "timeline.npz"
    manifest = json.loads((folder / "timeline.json").read_text(encoding="utf-8-sig"))
    if checks["files"]["timeline.npz"] != manifest["timeline_sha256"]:
        raise ValueError("Timeline SHA-256 mismatch")
    with np.load(timeline, allow_pickle=False) as record:
        if len(set(record.files)) != len(record.files):
            raise ValueError("Duplicate archive member")
        data = dict(record)
    _validate(data, manifest)
    return data


def run(source: Path, output: Path) -> dict:
    """Verify a whole source directory, writing replay.json on success or failure.

    The physics reference uses exact equality, including the terminal state,
    hydraulic readings, and crimp deformation. Only decimal manifest times
    allow rounding up to 1e-12 seconds.
    """
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        checks = verify(source)
        data = _load(source, checks)
        report = _integrate(source, data, checks)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
        EOFError,
        zipfile.BadZipFile,
        zlib.error,
        ET.ParseError,
        mj.FatalError,
        mj.UnexpectedError,
    ) as exc:
        report = dict(passed=False, replay_matches=False, errors=[str(exc)])
    dump(output / "replay.json", report)
    return report
