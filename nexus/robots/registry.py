"""Robot controllers for scenes executed directly by the generic runner."""
from collections.abc import Iterable
from importlib import import_module
import inspect

from nexus.core.contracts import check_id
from .base import RobotAdapter


_ADAPTERS: dict[str, type[RobotAdapter]] = {}


def register_robot_adapter(robot_ids: Iterable[str]):
    """Bind every asset ID to the same concrete adapter, or register none of them."""
    if isinstance(robot_ids, str):
        robot_ids = (robot_ids,)
    names = tuple(check_id(name) for name in robot_ids)
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected one or more distinct robot identifiers")

    def register(cls: type[RobotAdapter]) -> type[RobotAdapter]:
        if (not isinstance(cls, type) or not issubclass(cls, RobotAdapter)
                or inspect.isabstract(cls) or not callable(getattr(cls, "wait", None))):
            raise TypeError("Register a concrete RobotAdapter with a wait method")
        for name in names:
            if name in _ADAPTERS and _ADAPTERS[name] is not cls:
                raise ValueError(f"Duplicate robot adapter: {name}")
        _ADAPTERS.update(dict.fromkeys(names, cls))
        return cls

    return register


def get_robot_adapter(robot_id: str) -> type[RobotAdapter]:
    """Load built-ins on demand so plugin scenes have no controller dependencies."""
    for module in ("franka_panda", "g2_o6"):
        if robot_id in _ADAPTERS:
            break
        import_module(f".{module}", __package__)
    try:
        return _ADAPTERS[robot_id]
    except KeyError:
        raise ValueError(f"No robot adapter registered for {robot_id}") from None
