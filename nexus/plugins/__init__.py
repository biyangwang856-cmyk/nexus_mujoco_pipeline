"""Resolve the same package hooks for assets, planning, building and execution."""
from importlib import import_module
from types import ModuleType

from nexus.core.contracts import check_id


BUILTINS = ("battery_lab", "cell_cycle", "franka_cleaner", "legacy_tabletop")


def load_plugin(name: str) -> ModuleType:
    return import_module(f"nexus.plugins.{check_id(name)}")
