"""SCIENTZ SB-5200DTD electronics driven by the simulated panel joints."""
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
import sys

from nexus import ROOT
from nexus.core.errors import ValidationError
from nexus.core.registry import register_device


@cache
def _cleaner_package():
    # Load the package alongside the MJCF only when this instrument is present.
    # The checkout's assets directory is outside the installed Python package.
    path = ROOT / "assets/battery-lab/cleaner/__init__.py"
    spec = spec_from_file_location("nexus.devices._scientz", path)
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


@register_device("ultrasonic_cleaner")
class UltrasonicCleaner:
    """Start with a preset on the display. Only a physical press starts a cycle."""

    def __init__(self, model, data, name, info, params):
        package = _cleaner_package()
        self.panel = package.CleanerDevice(model, data, prefix=info["prefix"])
        controller = self.panel.controller
        minutes = params.get("timer_minutes", controller.minutes)
        if type(minutes) is not int or not 1 <= minutes <= package.controller.MAX_MINUTES:
            raise ValidationError(f"{name}: timer_minutes must be an integer from 1 to 999")
        controller.minutes = minutes
        controller.remaining = minutes * 60.
        self.events = []

    def step(self, model, data, t):
        # The panel reads the bound MjData clock and encoder joints after mj_step.
        self.events.extend(self.panel.after_step())

    def observe(self) -> dict:
        return {**self.panel.state(), "panel_events": self.events.copy()}
