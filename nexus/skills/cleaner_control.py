"""Start a preset SCIENTZ cycle at the physical panel and wait on simulation time."""
from math import isclose

from nexus.core.errors import PhysicalFailure, ValidationError
from nexus.checks.cleaner import dial_pressed
from nexus.skills.base import BaseSkill, SkillSpec, register_skill


_TARGET = {"target": {"type": "string", "role": "instrument", "device": "ultrasonic_cleaner"}}


@register_skill
class PressCleanerStart(BaseSkill):
    spec = SkillSpec(
        "press_cleaner_start", "Press the right dial to start the preset cleaning cycle.",
        _TARGET, ("empty",), ("running:{target}",), ("press_control",),
    )

    def execute(self, ctx, *, target):
        device = ctx.devices[target]
        if not device.observe()["can_start"]:
            raise ValidationError(f"{target} is not ready to start")
        control = ctx.meta["instruments"][target]["controls"]["uc_cap_right"]
        contact = ctx.data.site(control["site"]).xpos.copy()
        _, slide = control["joints"]
        axis = ctx.data.joint(slide).xaxis.copy()
        ctx.robot.press_control(contact, axis)
        if not device.observe()["running"]:
            raise PhysicalFailure(f"The physical dial press did not start {target}")

    def verify(self, evidence, *, target):
        frames = evidence.frames
        control = evidence.meta["instruments"][target]["controls"]["uc_cap_right"]
        _, slide = control["joints"]
        return bool(frames and frames[0]["devices"][target]["can_start"]
                    and any(dial_pressed(frame, control) for frame in frames)
                    and all(frame["devices"][target]["running"] and frame["joints"][slide] <= .0008
                            for frame in frames[-1:] + evidence.settled))


@register_skill
class WaitCleanerCycle(BaseSkill):
    spec = SkillSpec(
        "wait_cleaner_cycle", "Wait until the cleaner's display reaches zero.",
        _TARGET, ("running:{target}",), ("-running:{target}", "finished:{target}"),
        ("manipulation",),
    )

    def execute(self, ctx, *, target):
        device = ctx.devices[target]
        state = device.observe()
        if not state["running"]:
            raise ValidationError(f"{target} is not running")
        # Leave at least one 50 Hz sample after the final physics tick.
        ctx.robot.wait(state["remaining_s"] + .04)
        if not device.observe()["finished"]:
            raise PhysicalFailure(f"{target} did not finish its countdown")

    def verify(self, evidence, *, target):
        frames = evidence.frames
        if not frames or not frames[0]["devices"][target]["running"]:
            return False
        end = next((f for f in frames if f["devices"][target]["finished"]), None)
        return bool(end and isclose(end["time"] - frames[0]["time"],
                                    frames[0]["devices"][target]["remaining_s"], abs_tol=.02)
                    and all(f["devices"][target]["finished"] and f["devices"][target]["remaining_s"] == 0
                            for f in frames[-1:] + evidence.settled))
