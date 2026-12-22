"""G2 adapter over a live LabSkills or AdvancedLabSkills controller."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from nexus.core.errors import PhysicalFailure, ValidationError
from nexus.core.registry import register_robot
from nexus.robots.base import RobotAdapter

if TYPE_CHECKING:
    from lab_runner import LabSkills


@register_robot("g2crsb90d")
class G2CRSB90DAdapter(RobotAdapter):
    workspace = {"reference": "mobile_base"}
    camera_names = ("workcell", "left_wrist", "right_wrist")
    capabilities = ("manipulation", "battery_lab", "dual_arm", "vacuum")

    def __init__(self, controller: LabSkills):
        self.controller = controller

    @property
    def tcp_position(self) -> np.ndarray:
        return self.controller.tcp()[0]

    def observe(self, sample):
        return {"tcp": sample.site(f"tcp_{self.controller.side}").xpos.tolist()}

    def wait(self, seconds):
        if not np.isfinite(seconds) or seconds < 0:
            raise ValidationError("Expected a nonnegative wait duration")
        self.controller.tick(repeat=round(seconds * 50))

    def _rotation(self, quat):
        if quat is None:
            return self.controller.tcp()[1]
        return Rotation.from_quat(np.roll(np.asarray(quat), -1)).as_matrix()

    def ik(self, pos, quat=None):
        arm = self.controller
        solutions = arm.ik(np.asarray(pos, dtype=float), self._rotation(quat), arm.curr_q(), 8)
        for joints, _ in solutions:
            return joints
        raise PhysicalFailure("G2 IK found no solution")

    def move_joints(self, joints, duration):
        arm = self.controller
        start, target = arm.curr_q(), np.asarray(joints, dtype=float)
        if (target.shape != start.shape or not np.isfinite(target).all()
                or not np.isfinite(duration) or duration <= 0
                or np.any(target < arm.low) or np.any(target > arm.high)):
            raise ValidationError("Invalid G2 joint target or trajectory duration")
        allowed = tuple(item[0] for item in arm.held.values())
        if arm.passage_ok(start, target, allowed) is not None:
            raise PhysicalFailure("G2 joint path collides with the workcell")
        ticks = int(np.ceil(duration * 50))
        for i in range(1, ticks + 1):
            fraction = 0.5 * (1 - np.cos(np.pi * i / ticks))
            arm.tick(arm.arm_commands(start + fraction * (target - start)))

    def move_ee(self, pos, quat=None, **kwargs):
        self.controller.along(np.asarray(pos, dtype=float), self._rotation(quat), **kwargs)

    def open_gripper(self):
        self.controller.release()

    def close_gripper(self, object_name):
        self.controller.close_grasp(object_name, starting_closure=self.controller.grip_fraction())
