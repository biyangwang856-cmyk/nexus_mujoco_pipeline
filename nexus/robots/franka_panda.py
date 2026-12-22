"""Servo commands and site-Jacobian IK for the built-in Franka Panda."""

from collections.abc import Callable, Sequence
from copy import copy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from nexus.core.errors import PhysicalFailure, ValidationError
from nexus.robots.base import RobotAdapter
from nexus.core.registry import register_robot


_ARM = tuple(f"panda_joint{i}" for i in range(1, 8))
_FINGERS = ("panda_finger_joint1", "panda_finger_joint2")
_SERVOS = tuple(f"panda_actuator{i}" for i in range(1, 8))
_GRIP = ("panda_finger_actuator1", "panda_finger_actuator2")
_DOWNWARD = (0., 1., 0., 0.)  # World-frame quaternion, scalar first.


@register_robot("franka_panda")
class FrankaPandaAdapter(RobotAdapter):
    workspace = {"region_xy": [[.38, .54], [-.17, .17]]}
    camera_names = ("workcell", "wrist")
    capabilities = ("manipulation", "press_control")
    finger_bodies = ("panda_leftfinger", "panda_rightfinger")

    @classmethod
    def initialize(cls, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Hold the current robot configuration, including during scene admission."""
        for name, servo in zip(_ARM + _FINGERS, _SERVOS + _GRIP, strict=True):
            data.actuator(servo).ctrl[:] = data.joint(name).qpos
        mujoco.mj_forward(model, data)

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 on_step: Callable[[], None]) -> None:
        self.model, self.data, self.on_step = model, data, on_step
        self._tcp = model.site("panda_tcp").id
        joints = [model.joint(name).id for name in _ARM]
        self._q = model.jnt_qposadr[joints]
        self._dof = model.jnt_dofadr[joints]
        self._limits = model.jnt_range[joints].T
        self._arm = [model.actuator(name).id for name in _SERVOS]
        self._grip = [model.actuator(name).id for name in _GRIP]
        self.arm_actuators = self._arm
        self.gripper_actuators = self._grip
        self._pads = [model.geom(name).id for name in ("panda_leftpad", "panda_rightpad")]
        self.initialize(model, data)

    @property
    def tcp_position(self) -> np.ndarray:
        return self.data.site_xpos[self._tcp].copy()

    def observe(self, sample: mujoco.MjData) -> dict:
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, sample.site_xmat[self._tcp])
        return {"tcp": sample.site_xpos[self._tcp].tolist(), "ee_quat": quat.tolist(),
                "finger_opening": [float(sample.joint(name).qpos[0]) for name in _FINGERS]}

    def ik(self, pos: Sequence[float], quat: Sequence[float] | None = None) -> np.ndarray:
        """Return seven joint angles without perturbing the simulated state."""
        target = np.asarray(pos, dtype=float)
        orientation = np.asarray(_DOWNWARD if quat is None else quat, dtype=float)
        if (target.shape != (3,) or orientation.shape != (4,)
                or not np.all(np.isfinite(target)) or not np.all(np.isfinite(orientation))
                or np.linalg.norm(orientation) < 1e-10):
            raise ValidationError("IK needs a finite xyz position and a nonzero wxyz quaternion")
        orientation = orientation / np.linalg.norm(orientation)
        scratch = copy(self.data)
        jac = np.empty((6, self.model.nv))
        error, current, delta = np.empty(6), np.empty(4), np.empty(4)
        for _ in range(120):
            mujoco.mj_fwdPosition(self.model, scratch)
            error[:3] = target - scratch.site_xpos[self._tcp]
            mujoco.mju_mat2Quat(current, scratch.site_xmat[self._tcp])
            current[1:] *= -1
            mujoco.mju_mulQuat(delta, orientation, current)
            mujoco.mju_quat2Vel(error[3:], delta, 1.)
            if np.linalg.norm(error) < 1e-5:
                return scratch.qpos[self._q].copy()
            mujoco.mj_jacSite(self.model, scratch, jac[:3], jac[3:], self._tcp)
            arm = jac[:, self._dof]
            dq = arm.T @ np.linalg.solve(arm @ arm.T + .025**2 * np.eye(6), error)
            dq *= min(1., .18 / max(1e-12, np.max(np.abs(dq))))
            scratch.qpos[self._q] = np.clip(scratch.qpos[self._q] + dq, *self._limits)
        raise PhysicalFailure(f"Panda IK could not reach {target.tolist()} within joint limits")

    def _step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self.on_step()

    def wait(self, seconds: float) -> None:
        if not np.isfinite(seconds) or seconds < 0:
            raise ValidationError("wait duration must be nonnegative")
        for _ in range(round(seconds / self.model.opt.timestep)):
            self._step()

    def _servo(self, ids: list[int], goal: np.ndarray, duration: float) -> None:
        if not np.isfinite(duration) or duration <= 0:
            raise ValidationError("move duration must be positive")
        start = self.data.ctrl[ids]
        n = max(1, round(duration / self.model.opt.timestep))
        for i in range(1, n + 1):
            t = i / n
            blend = t**3 * (10 - 15*t + 6*t*t)
            self.data.ctrl[ids] = start + blend * (goal - start)
            self._step()

    def move_joints(self, joints: Sequence[float], duration: float = .75) -> None:
        goal = np.asarray(joints, dtype=float)
        low, high = self._limits
        if (goal.shape != (7,) or not np.all(np.isfinite(goal))
                or (goal < low).any() or (goal > high).any()):
            raise ValidationError("expected seven finite angles within Panda joint limits")
        self._servo(self._arm, goal, duration)

    def move_ee(self, pos: Sequence[float], quat: Sequence[float] | None = None,
                *, duration: float = .75) -> None:
        self.move_joints(self.ik(pos, quat), duration)
        self.wait(.15)

    def press_control(self, contact: np.ndarray, axis: np.ndarray) -> None:
        """Press along the panel normal with the open left pad, then withdraw."""
        up = np.array([0., 0., 1.])
        basis = Rotation.from_matrix(np.column_stack((np.cross(axis, up), axis, up)))
        orientation = basis * Rotation.from_euler("XZX", [50, 90, 180], degrees=True)
        quat = orientation.as_quat(scalar_first=True)
        # Leading corner of the open pad relative to the tool centre.
        target = contact - orientation.apply([.010, .046, .015])
        self.move_ee(np.r_[(contact - axis * .16)[:2], self.tcp_position[2]])
        self.move_ee(target - axis * .065, quat)
        self.move_ee(target - axis * .015, quat, duration=.4)
        self.move_ee(target + axis * .0035, quat, duration=.35)
        self.move_ee(target - axis * .065, quat, duration=.5)

    def open_gripper(self) -> None:
        self._servo(self._grip, np.full(2, .04), .25)
        self.wait(.10)

    def close_gripper(self, object_name: str) -> None:
        """Close symmetrically and require a loaded contact on each pad."""
        target = self.model.body(object_name).id
        self._servo(self._grip, np.zeros(2), .32)
        self.wait(.12)
        forces = dict.fromkeys(self._pads, 0.)
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            for pad, other in (contact.geom, contact.geom[::-1]):
                if pad in forces and self.model.geom_bodyid[other] == target:
                    mujoco.mj_contactForce(self.model, self.data, i, wrench)
                    forces[pad] += wrench[0]
        if min(forces.values()) < .1:
            raise PhysicalFailure(f"missing bilateral pad contact on {object_name}")
