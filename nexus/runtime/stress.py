"""Configurable hardware disturbance stress suite for sim-to-real trajectory verification.

Models recurring hardware reality gaps in fast MuJoCo dynamics without altering robot code:
- Joint transport delay (actuator command latency queue)
- Steady-state gravity droop (arm joint position offset)
- End-effector jaw bias (asymmetric/offset actuator bias)
- Contact friction & object mass scaling
- Servo command noise
"""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from nexus.core.contracts import SkillPlan, TaskSpec
from nexus.core.errors import ValidationError
from nexus.core.registry import DEVICES, ROBOTS
from nexus.core.skill_registry import SkillRegistry
from nexus.runtime.acceptance import verify_episode
from nexus.runtime.runner import _observe, _state_channels


@dataclass(frozen=True)
class HardwareStressConfig:
    name: str = "nominal"
    transport_delay_steps: int = 0
    gravity_droop_rad: float = 0.0
    jaw_bias: float = 0.0
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    action_noise_std: float = 0.0

    def __post_init__(self):
        if type(self.transport_delay_steps) is not int or self.transport_delay_steps < 0:
            raise ValidationError("transport_delay_steps must be a nonnegative integer")
        for field_name in ("gravity_droop_rad", "jaw_bias", "action_noise_std"):
            val = getattr(self, field_name)
            if not np.isfinite(val):
                raise ValidationError(f"{field_name} must be finite")
        if self.action_noise_std < 0:
            raise ValidationError("action_noise_std must be nonnegative")
        if not np.isfinite(self.friction_scale) or self.friction_scale <= 0:
            raise ValidationError("friction_scale must be positive")
        if not np.isfinite(self.mass_scale) or self.mass_scale <= 0:
            raise ValidationError("mass_scale must be positive")


DEFAULT_STRESS_PROFILES: tuple[HardwareStressConfig, ...] = (
    HardwareStressConfig(name="nominal"),
    HardwareStressConfig(name="transport_delay_2", transport_delay_steps=2),
    HardwareStressConfig(name="low_friction_0p85", friction_scale=0.85),
    HardwareStressConfig(name="heavy_mass_1p15", mass_scale=1.15),
    HardwareStressConfig(name="droop_and_jaw_bias", gravity_droop_rad=0.004, jaw_bias=0.001),
)


class HardwareStressModel:
    """Apply parameterized hardware disturbances to a MuJoCo model and control stream."""

    def __init__(self, model: mj.MjModel, robot, config: HardwareStressConfig, *, seed: int = 0):
        self.model = model
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.arm_ids = list(getattr(robot, "arm_actuators", ()))
        self.jaw_ids = list(getattr(robot, "gripper_actuators", ()))
        self.closing_sign = int(getattr(robot, "closing_sign", -1))
        self._queue: deque[np.ndarray] = deque()

    def apply_model_scaling(self, meta: dict) -> None:
        if self.config.friction_scale == 1.0 and self.config.mass_scale == 1.0:
            return
        object_roots = {
            int(self.model.body(info["body"]).id)
            for info in meta.get("objects", {}).values()
            if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, info["body"]) >= 0
        }
        if not object_roots:
            return
        for b in range(self.model.nbody):
            if int(self.model.body_rootid[b]) in object_roots:
                self.model.body_mass[b] *= self.config.mass_scale
                self.model.body_inertia[b] *= self.config.mass_scale
        for g in range(self.model.ngeom):
            if int(self.model.body_rootid[self.model.geom_bodyid[g]]) in object_roots:
                self.model.geom_friction[g] *= self.config.friction_scale

    def filter_ctrl(self, ctrl: np.ndarray) -> np.ndarray:
        raw = np.asarray(ctrl, dtype=float).copy()
        if self.config.transport_delay_steps > 0:
            if not self._queue:
                for _ in range(self.config.transport_delay_steps):
                    self._queue.append(raw.copy())
            self._queue.append(raw)
            out = self._queue.popleft()
        else:
            out = raw
        if self.config.gravity_droop_rad != 0.0 and self.arm_ids:
            out[self.arm_ids] -= self.config.gravity_droop_rad
        if self.config.jaw_bias != 0.0 and self.jaw_ids:
            # Positive jaw_bias makes closing slightly weaker / looser.
            out[self.jaw_ids] -= self.closing_sign * self.config.jaw_bias
        if self.config.action_noise_std > 0.0:
            out += self.rng.normal(0.0, self.config.action_noise_std, size=out.shape)
        if self.model.actuator_ctrllimited.any():
            limited = np.flatnonzero(self.model.actuator_ctrllimited)
            lo = self.model.actuator_ctrlrange[limited, 0]
            hi = self.model.actuator_ctrlrange[limited, 1]
            out[limited] = np.clip(out[limited], lo, hi)
        return out


def replay_under_stress(
    scene_xml: Path | str,
    controls: np.ndarray,
    meta: dict,
    task: TaskSpec | None,
    plan: SkillPlan,
    spans: list[tuple[int, int]],
    skills: SkillRegistry,
    profiles: tuple[HardwareStressConfig, ...] = DEFAULT_STRESS_PROFILES,
    *,
    fps: int = 50,
    seed: int = 0,
    min_pass_rate: float = 0.8,
) -> dict[str, Any]:
    """Replay recorded controls across a suite of hardware disturbances and verify acceptance."""
    ctrl_arr = np.asarray(controls, dtype=float)
    adapter_cls = ROBOTS.get(meta["adapter"])
    results = []
    passed_count = 0

    for idx, cfg in enumerate(profiles):
        model = mj.MjModel.from_xml_path(str(scene_xml))
        data = mj.MjData(model)
        stride = round(1.0 / (fps * model.opt.timestep))
        action_names = tuple(model.actuator(i).name or f"actuator_{i}" for i in range(model.nu))
        state_indices, _ = _state_channels(model, action_names)
        devices = {
            name: DEVICES.get(info["device"])(model, data, name, info, plan.params)
            for name, info in meta.get("instruments", {}).items()
            if info.get("device")
        }
        robot = adapter_cls(model, data, lambda: None)
        stress = HardwareStressModel(model, robot, cfg, seed=seed + idx)
        stress.apply_model_scaling(meta)
        mj.mj_forward(model, data)

        frames = []
        aborted = False
        for step_idx, raw_ctrl in enumerate(ctrl_arr, 1):
            data.ctrl[:] = stress.filter_ctrl(raw_ctrl)
            mj.mj_step(model, data)
            for device in devices.values():
                device.step(model, data, data.time)
            if step_idx % stride == 0:
                if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                    aborted = True
                    break
                frame = _observe(model, data, robot, "stress_replay", state_indices)
                frame["devices"] = {name: dev.observe() for name, dev in devices.items()}
                frames.append(frame)

        if aborted or not frames:
            results.append({
                "profile": cfg.name,
                "config": asdict(cfg),
                "accepted": False,
                "failed_checks": ["solver_stability"],
            })
            continue

        # Clamp spans to available frames in case of early stop.
        valid_spans = [(min(s, len(frames)), min(e, len(frames))) for s, e in spans]
        report = verify_episode(task, plan, frames, meta, valid_spans, skills, fps=fps)
        if report.accepted:
            passed_count += 1
        results.append({
            "profile": cfg.name,
            "config": asdict(cfg),
            "accepted": report.accepted,
            "failed_checks": [k for k, v in report.checks.items() if not v],
            "physics": report.details.get("physics", {}),
        })

    total = max(1, len(profiles))
    pass_rate = passed_count / total
    return {
        "passed": bool(pass_rate >= min_pass_rate),
        "pass_rate": round(pass_rate, 4),
        "passed_profiles": passed_count,
        "total_profiles": len(profiles),
        "min_pass_rate": min_pass_rate,
        "profiles": results,
    }
