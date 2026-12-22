"""Robot control surface for end-effector skills. Positions are in world meters."""
from abc import ABC, abstractmethod
from collections.abc import Sequence

import mujoco as mj
import numpy as np


class RobotAdapter(ABC):
    workspace: dict
    camera_names: tuple[str, ...]
    capabilities: tuple[str, ...]
    tcp_position: Sequence[float]
    arm_actuators: list[int]
    gripper_actuators: list[int]
    # Positive for a tool that engages as its command increases (e.g. suction).
    closing_sign = -1
    finger_bodies: tuple[str, ...] = ()
    thumb_bodies: tuple[str, ...] = ()
    opposing_bodies: tuple[str, ...] = ()

    @classmethod
    def initialize(cls, model, data):
        """Hold directly driven joints at the model's initial configuration."""
        direct = np.flatnonzero(model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
        joints = model.actuator_trnid[direct, 0]
        data.ctrl[direct] = data.qpos[model.jnt_qposadr[joints]]
        mj.mj_forward(model, data)

    def observe(self, sample) -> dict:
        """Return extra measurements from the forwarded, time-aligned MjData copy."""
        return {}

    @abstractmethod
    def ik(self, pos: Sequence[float], quat: Sequence[float] | None = None):
        """Return an arm joint vector for a reachable target or raise."""

    @abstractmethod
    def move_joints(self, joints: Sequence[float], duration: float):
        """Command a time-parameterized joint trajectory."""

    @abstractmethod
    def move_ee(self, pos: Sequence[float], quat=None, **kwargs):
        """Move the tool center using the robot's default grasp orientation if omitted."""

    @abstractmethod
    def open_gripper(self):
        """Command fingers open."""

    @abstractmethod
    def close_gripper(self, object_name: str):
        """Close and verify contact with the named object."""
