"""Reject plausible-looking trajectories when measured loads or final support disagree."""
from copy import deepcopy

import pytest

from nexus.core.errors import ValidationError
from nexus.core.skill_registry import EpisodeEvidence
from nexus.skills import atomic
from nexus.skills.dexterous_o6 import O6FingerTwistAndPress, O6PrecisionPinchPlace
from nexus.skills.o6_tools import (
    O6BimanualPipetteDose, O6PowerGraspLever, O6TweezerGraspPark, O6TweezerMicroManipulate,
)


def _parallel(x, z, contacts, opening=.04):
    return dict(positions={"part": [x, 0, z], "base": [.4, 0, .02]},
                contacts=contacts, finger_bodies=("left", "right"), finger_opening=[opening] * 2)


_PINCH = [("part", "left", .4), ("right", "part", .2)]
_BLOCKS = {"objects": {k: {"half_size": [.02] * 3} for k in ("part", "base")}, "support": "table"}
_BATH = {"sites": {"uc_basket": {"body": "uc_basket", "site": "uc_basket_zone", "rim_geom": "rim"}},
         "controls": {"timer": {"body": "dial"}}}


def test_pick_needs_both_pads_under_load_at_the_requested_height():
    pick = atomic.Pick()
    start = _parallel(.2, .02, [("part", "table", .3)])
    grasp = _parallel(.2, .02, _PINCH, .02)
    lift = _parallel(.2, .14, _PINCH, .02)
    evidence = EpisodeEvidence([start, grasp, lift], _BLOCKS)
    assert pick.verify(evidence, object="part")
    assert not pick.verify(evidence, object="part", height=.2)
    lift["contacts"] = _PINCH[:1]
    assert not pick.verify(evidence, object="part")
    lift["contacts"] = [("part", "left", .001), ("part", "right", .001)] * 110
    assert not pick.verify(evidence, object="part")
    lift["contacts"] = _PINCH
    evidence.settled = [lift] * 14 + [start]
    assert not pick.verify(evidence, object="part")


def test_grasp_and_release_check_their_final_state_when_requested_as_goals():
    held = _parallel(.2, .02, _PINCH, .02)
    shifted = _parallel(.21, .02, _PINCH, .02)
    released = _parallel(.2, .02, [("part", "table", .4)])
    evidence = EpisodeEvidence([held], _BLOCKS, [held] * 15)
    assert atomic.Grasp().verify(evidence, object="part")
    evidence.settled[6] = shifted
    assert not atomic.Grasp().verify(evidence, object="part")
    evidence = EpisodeEvidence([held, released], _BLOCKS, [released] * 15)
    assert atomic.Release().verify(evidence, object="part")
    evidence.settled[6] = dict(released, finger_opening=[.01, .01])
    assert not atomic.Release().verify(evidence, object="part")


def test_place_on_needs_a_loaded_carry_before_release():
    verify = atomic.PlaceOn().verify
    placed = _parallel(.4, .06, [("part", "base", .4), ("table", "base", .7)])
    evidence = EpisodeEvidence([placed], _BLOCKS, [placed] * 15)
    assert not verify(evidence, object="part", target="base")
    evidence.frames.insert(0, _parallel(.2, .14, _PINCH, .02))
    assert verify(evidence, object="part", target="base")


@pytest.mark.parametrize("fault", ["pad", "closed", "weak", "unsupported", "slip", "offset", "short"])
def test_stack_rejects_one_bad_frame_during_final_settle(fault):
    placed = _parallel(.4, .06, [("part", "base", .4), ("table", "base", .7)])
    tail = [deepcopy(placed) for _ in range(15)]
    evidence = EpisodeEvidence([_parallel(.2, .14, _PINCH, .02), placed], _BLOCKS, tail)
    verify = atomic.PlaceOn().verify
    assert verify(evidence, object="part", target="base")
    frame = tail[7]
    if fault == "pad":
        frame["contacts"].append(("left", "part", .02))
    elif fault == "closed":
        frame["finger_opening"][0] = .035
    elif fault == "weak":
        frame["contacts"][0] = ("part", "base", .001)
    elif fault == "unsupported":
        frame["contacts"].pop()
    elif fault == "slip":
        frame["positions"]["base"][0] += .0006
    elif fault == "offset":
        for f in tail:
            f["positions"]["part"][0] += .011
    elif fault == "short":
        tail.pop()
    assert not verify(evidence, object="part", target="base")


@pytest.mark.parametrize("fault", ["rim", "one_pad", "weak", "height", "outside", "held", "slide"])
def test_cleaner_needs_loaded_rim_clearance_and_stable_basket_support(fault):
    carry = _parallel(.2, .34, _PINCH, .018)
    placed = _parallel(.5, .191, [("part", "uc_basket", .06)])
    placed["sites"] = {"uc_basket_zone": [.5, 0, .225]}
    tail = [deepcopy(placed) for _ in range(15)]
    evidence = EpisodeEvidence([carry, placed], {**_BLOCKS, "instruments": {"bath": _BATH}}, tail)
    verify = atomic.PlaceIn().verify
    assert verify(evidence, object="part", target="uc_basket")
    if fault == "rim":
        carry["positions"]["part"][2] = .28
    elif fault == "one_pad":
        carry["contacts"] = _PINCH[:1] + [("right", "part", .1)]
    elif fault == "weak":
        tail[5]["contacts"] = [("uc_basket", "part", .01)]
    elif fault == "held":
        tail[5]["contacts"].append(("part", "left", .1))
    elif fault == "slide":
        tail[5]["positions"]["part"][0] += .0031
    else:
        for f in tail:
            f["positions"]["part"] = [.5, 0, .23] if fault == "height" else [.5, .071, .191]
    assert not verify(evidence, object="part", target="uc_basket")


def test_basket_addresses_identify_the_loaded_instrument_when_two_are_present():
    second = {"sites": {"uc_basket": {"body": "right_rack", "site": "right_zone", "rim_geom": "right_rim"}}}
    meta = {**_BLOCKS, "instruments": {"bath": _BATH, "second": second}}
    placed = _parallel(.5, .191, [("part", "right_rack", .06)])
    placed["sites"] = {"right_zone": [.5, 0, .225], "uc_basket_zone": [.5, .3, .225]}
    evidence = EpisodeEvidence([_parallel(.2, .34, _PINCH, .018), placed], meta, [placed] * 15)
    verify = atomic.PlaceIn().verify
    assert verify(evidence, object="part", target="second.uc_basket")
    assert not verify(evidence, object="part", target="bath.uc_basket")
    with pytest.raises(ValidationError, match="uc_basket"):
        verify(evidence, object="part", target="uc_basket")


def test_marker_alone_cannot_be_used_as_an_open_basket():
    meta = {**_BLOCKS, "instruments": {"bath": {"sites": {"indicator": {"site": "light"}}}}}
    evidence = EpisodeEvidence([_parallel(.2, .34, _PINCH, .018)], meta)
    with pytest.raises(ValidationError, match="indicator.*rim_geom"):
        atomic.PlaceIn().verify(evidence, object="part", target="indicator")


def _o6(contacts, **values):
    return dict(contacts=contacts, thumb_bodies=["rh_thumb"], opposing_bodies=["rh_index"],
                finger_bodies=["rh_thumb", "rh_index"], **values)


def test_o6_turn_rejects_a_dial_that_unwinds_during_settle():
    def sample(q):
        return _o6([("rh_index", "dial", .4)], joint_bodies={"knob": "dial"},
                   joint_types={"knob": "hinge"}, joint_ranges={}, joints={"knob": q})

    released = dict(sample(-6.28), contacts=[])
    meta = {"instruments": {"bath": _BATH}}
    evidence = EpisodeEvidence([sample(0), sample(-3.), sample(-6.28), released], meta, [released] * 15)
    verify = O6FingerTwistAndPress().verify
    assert verify(evidence, target="bath.timer", hand="right", action="twist_ccw")
    evidence.settled[11] = dict(sample(0), contacts=[])
    assert not verify(evidence, target="bath.timer", hand="right", action="twist_ccw")


def test_o6_press_must_unload_after_the_stroke():
    released = _o6([], joint_bodies={"button": "dial"}, joint_types={"button": "slide"},
                   joints={"button": 0.})
    pressed = dict(released, contacts=[("rh_index", "dial", .4)], joints={"button": .003})
    evidence = EpisodeEvidence([released, pressed, released], {"instruments": {"bath": _BATH}}, [released] * 15)
    verify = O6FingerTwistAndPress().verify
    assert verify(evidence, target="timer", hand="right", action="press_start")
    evidence.settled[2] = pressed
    assert not verify(evidence, target="timer", hand="right", action="press_start")


def test_o6_pinch_requires_a_known_target_region_and_loaded_transfer():
    held = [("rh_thumb", "part", .2), ("part", "rh_index", .15)]
    start = _o6([], positions={"part": [0, 0, .01]})
    transfer = [_o6(held, positions={"part": [x, 0, .2]}) for x in (0, .025, .05, .075, .1)]
    placed = _o6([("part", "tray", .1)], positions={"part": [.1, 0, .02]}, sites={})
    info = {"sites": {"seat": {"site": "tray_zone", "body": "tray"}}}
    meta = {"objects": {}, "zones": {}, "instruments": {"bath": info}}
    evidence = EpisodeEvidence([start, *transfer] + [placed] * 15, meta)
    verify = O6PrecisionPinchPlace().verify
    assert not verify(evidence, object="part", target="seat", hand="right")
    placed["sites"]["tray_zone"] = [.1, 0, .02]
    evidence.meta["zones"]["tray_zone"] = [.04, .04, .02]
    assert verify(evidence, object="part", target="seat", hand="right")
    transfer[2]["contacts"] = held[:1]
    assert not verify(evidence, object="part", target="seat", hand="right")


def test_o6_tool_pickup_needs_to_remain_gripped_if_it_is_the_goal(tweezer_meta):
    hold = [("rh_thumb", "tweezers", .2), ("tw_arm_b", "rh_index", .15)]
    start = _o6([], positions={"tweezers": [.2, 0, .02]})
    lifted = _o6(hold, positions={"tweezers": [.2, 0, .075]})
    evidence = EpisodeEvidence([start, lifted], tweezer_meta, [lifted] * 15)
    verify = O6TweezerGraspPark().verify
    assert verify(evidence, hand="right", mode="pickup")
    evidence.settled[7] = start
    assert not verify(evidence, hand="right", mode="pickup")


def test_o6_generic_tool_transfer_cannot_lose_target_contact_after_placement(tweezer_meta):
    hold = [("rh_thumb", "tweezers", .2), ("tw_arm_b", "rh_index", .15)]
    start = _o6(hold, positions={"part": [0, 0, 0]})
    carried = _o6(hold + [("part", "tweezers", .2), ("tw_arm_b", "part", .2)],
                  positions={"part": [.05, 0, .1]})
    placed = _o6([("part", "tray", .2)], positions={"part": [.1, 0, .01]})
    evidence = EpisodeEvidence([start, carried, placed], tweezer_meta, [placed] * 15)
    verify = O6TweezerMicroManipulate().verify
    params = dict(object="part", target="tray", hand="right", operation="place")
    assert verify(evidence, **params)
    evidence.settled[5] = dict(placed, contacts=[])
    assert not verify(evidence, **params)


def test_o6_pipette_must_stay_relaxed_after_metering():
    grip = [(f"lh_{digit}_distal", "pipette", .2) for digit in ("thumb", "index", "middle")]
    relaxed = _o6(grip, sites={"pipette_tip_site": [0, 0, .019], "aspirate_surface": [0, 0, .02]},
                  joints={"pipette_plunger_slide": 0.})
    compressed = dict(relaxed, contacts=grip + [("rh_pinky_distal", "pipette_plunger", .2)],
                      joints={"pipette_plunger_slide": -.001325})
    evidence = EpisodeEvidence([relaxed, compressed, relaxed], {}, [relaxed] * 15)
    verify = O6BimanualPipetteDose().verify
    assert verify(evidence, phase="aspirate", dose_ul=50)
    evidence.settled[10] = compressed
    assert not verify(evidence, phase="aspirate", dose_ul=50)


def test_o6_lever_must_remain_home_and_unloaded_after_a_full_cycle():
    hold = [("rh_thumb", "handle", .1), ("handle", "rh_index", .2)]
    start = _o6(hold, joint_bodies={"pivot": "handle"}, joint_types={"pivot": "hinge"}, joints={"pivot": 0.})
    pushed = dict(start, joints={"pivot": .4})
    released = dict(start, contacts=[])
    evidence = EpisodeEvidence([start, pushed, start, released], {}, [released] * 15)
    verify = O6PowerGraspLever().verify
    assert verify(evidence, target="handle", hand="right")
    for displaced in (start, dict(pushed, contacts=[])):
        evidence.settled[5] = displaced
        assert not verify(evidence, target="handle", hand="right")


def test_stack_support_requires_load_through_every_layer():
    meta = {**_BLOCKS, "objects": {**_BLOCKS["objects"], "bottom": {"half_size": [.02] * 3}}}
    placed = _parallel(.4, .10, [("part", "base", .4), ("base", "bottom", .8), ("bottom", "table", 1.2)])
    placed["positions"].update(base=[.4, 0, .06], bottom=[.4, 0, .02])
    evidence = EpisodeEvidence([_parallel(.2, .16, _PINCH, .02), placed], meta, [placed] * 15)
    verify = atomic.PlaceOn().verify
    assert verify(evidence, object="part", target="base")
    for index in (1, 2):
        a, b, force = placed["contacts"][index]
        placed["contacts"][index] = (a, b, .001)
        assert not verify(evidence, object="part", target="base")
        placed["contacts"][index] = (a, b, force)
    placed["positions"]["bottom"][2] = .08
    assert not verify(evidence, object="part", target="base")
