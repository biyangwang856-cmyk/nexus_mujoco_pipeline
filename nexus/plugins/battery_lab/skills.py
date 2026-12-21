"""Standalone V2 bindings for the operations used by the legacy station controllers."""
from nexus.core.skill_registry import BaseSkill, register_skill
from nexus.core.contracts import SkillSpec
from .contracts import SKILLS


def _spec(name, description, preconditions=(), effects=()):
    fields = {key: {"type": "string"} for key in SKILLS[name]}
    if "arm" in fields:
        fields["arm"]["enum"] = ["right"]
    if name == "slide_door":
        fields["target"]["enum"] = ["open", "closed"]
    return SkillSpec(name, description, fields, preconditions, effects, ("battery_lab",))


@register_skill
class PlaceHeld(BaseSkill):
    spec = _spec("place_held", "Seat and release the payload at a calibrated station target.",
                 ("held:{object}", "raised:{object}"), ("-held:{object}", "-raised:{object}", "empty", "at:{object}:{target}"))

    def execute(self, ctx, **params):
        ctx.robot.controller.place_lab(params["object"], params["target"])


@register_skill
class SlideDoor(BaseSkill):
    spec = _spec("slide_door", "Move the XS205 right door by its handle.", ("empty",), ("door:{target}",))

    def execute(self, ctx, **params):
        ctx.robot.controller.slide(params["target"])


@register_skill
class ReadBalance(BaseSkill):
    spec = _spec("read_balance", "Wait for a stable XS205 load reading.", ("door:closed",), ("measured",))

    def execute(self, ctx, **params):
        ctx.robot.controller.tick(repeat=80)


class _CleanerPanel(BaseSkill):
    def execute(self, ctx, **params):
        ctx.robot.controller.clean_control(self.spec.name)


@register_skill
class SetTimer(_CleanerPanel):
    spec = _spec("set_timer", "Turn the SCIENTZ timer to the requested minutes.",
                 ("at:cleaning_part:basket",), ("timer_set",))


@register_skill
class ConfirmTimer(_CleanerPanel):
    spec = _spec("confirm_timer", "Press the dial to confirm the timer.", ("timer_set",), ("timer_confirmed",))


@register_skill
class StartCleaner(_CleanerPanel):
    spec = _spec("start_cleaner", "Start the confirmed SCIENTZ cycle.", ("timer_confirmed",), ("cleaner_running",))


@register_skill
class WaitCleaner(BaseSkill):
    spec = _spec("wait_cleaner", "Observe the device until its timed cycle finishes.",
                 ("cleaner_running",), ("-cleaner_running", "cleaner_finished"))

    def execute(self, ctx, **params):
        ctx.robot.controller.wait_cleaner()


@register_skill
class InstallTip(BaseSkill):
    spec = _spec("install_tip", "Press the pipette nozzle into the detached tip.",
                 ("held:pipette",), ("tip_fitted",))

    def execute(self, ctx, **params):
        ctx.robot.controller.install_tip()


class _Plunger(BaseSkill):
    def execute(self, ctx, **params):
        take = self.spec.name == "aspirate"
        port = "water_source" if take else "transfer_target"
        ctx.robot.controller.plunger(port, ctx.meta["params"]["volume_ul"], take)


@register_skill
class Aspirate(_Plunger):
    spec = _spec("aspirate", "Draw simulated water through the fitted tip.",
                 ("tip_fitted",), ("tip_loaded",))


@register_skill
class Dispense(_Plunger):
    spec = _spec("dispense", "Depress the plunger over the target vial.",
                 ("tip_loaded",), ("-tip_loaded", "transferred"))


@register_skill
class OpenLid(BaseSkill):
    spec = _spec("open_lid", "Open the stationary centrifuge using the lid key.", effects=("lid_open",))

    def execute(self, ctx, **params):
        ctx.robot.controller.toggle_lid(True)


@register_skill
class CloseLid(BaseSkill):
    spec = _spec("close_lid", "Close the lid after seating the tube.",
                 ("lid_open", "at:sample_tube:rotor_well"), ("-lid_open", "lid_closed"))

    def execute(self, ctx, **params):
        ctx.robot.controller.toggle_lid(False)


@register_skill
class StartCentrifuge(BaseSkill):
    spec = _spec("start_centrifuge", "Press Start for the DEMO-01 program.",
                 ("lid_closed",), ("rotor_running",))

    def execute(self, ctx, **params):
        ctx.robot.controller.press_key("start")


@register_skill
class WaitCentrifuge(BaseSkill):
    spec = _spec("wait_centrifuge", "Wait for the programmed rotor to stop.",
                 ("rotor_running",), ("-rotor_running", "rotor_stopped"))

    def execute(self, ctx, **params):
        ctx.robot.controller.wait_rotor()


@register_skill
class TransferCell(BaseSkill):
    spec = _spec("transfer_cell", "Advance the completed stack on the loading shuttle.",
                 ("empty",), ("cell_in_press",))

    def execute(self, ctx, **params):
        ctx.robot.controller.transfer_cell()


@register_skill
class PumpPress(BaseSkill):
    spec = _spec("pump_press", "Pump the MSK-110 handle until the measured press stroke.",
                 ("cell_in_press",), ("pressed",))

    def execute(self, ctx, **params):
        ctx.robot.controller.pump_press()
