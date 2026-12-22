"""Independent checks for the SCIENTZ panel and timed cleaning cycle."""
from math import isclose

from nexus.core.registry import register_check


def dial_pressed(frame, control):
    _, slide = control["joints"]
    cap = control["body"]
    return frame["joints"][slide] >= .0025 and any(
        force > .025 and ((a == cap and b in frame["finger_bodies"])
                          or (b == cap and a in frame["finger_bodies"]))
        for a, b, force in frame["contacts"]
    )


@register_check("cleaner_ran_full_timer", required_params=("timer_minutes", "object"))
def cleaner_ran_full_timer(evidence, task) -> bool:
    """Require a physical start, uninterrupted countdown and continuous basket support."""
    instruments = evidence.meta["instruments"]
    requested = task.params.get("instrument")
    names = [name for name, info in instruments.items()
             if info["device"] == "ultrasonic_cleaner" and requested in (None, name)]
    if len(names) != 1:
        return False
    name = names[0]
    basket = instruments[name]["sites"]["uc_basket"]["body"]
    control = instruments[name]["controls"]["uc_cap_right"]
    duration = task.params["timer_minutes"] * 60
    part = task.params["object"]
    frames = evidence.frames
    states = [frame["devices"][name] for frame in frames]
    start = next((i for i, state in enumerate(states) if state["running"]), None)
    finish = next((i for i, state in enumerate(states) if state["finished"]), None)
    if start is None or finish is None or finish <= start:
        return False
    if not dial_pressed(frames[start], control) or "right.press" not in states[start]["panel_events"]:
        return False
    elapsed = frames[finish]["time"] - frames[start]["time"]
    if not isclose(elapsed, duration, abs_tol=.04) or states[finish]["remaining_s"] != 0:
        return False
    for i in range(start, finish):
        frame, state = frames[i], states[i]
        dt = frames[i + 1]["time"] - frame["time"]
        if not isclose(dt, .02, abs_tol=1e-8) or not state["running"] or state["preset_s"] != duration:
            return False
        remaining = duration - (frame["time"] - frames[start]["time"])
        if not isclose(state["remaining_s"], remaining, abs_tol=.02):
            return False
        if not any({a, b} == {part, basket} and force > .01 for a, b, force in frame["contacts"]):
            return False
    return True
