"""Robot control surface for end-effector skills. Positions are in world meters."""
from abc import ABC, abstractmethod
from collections.abc import Sequence


class RobotAdapter(ABC):
    camera_names: tuple[str, ...]
    capabilities: tuple[str, ...]
    tcp_position: Sequence[float]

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
