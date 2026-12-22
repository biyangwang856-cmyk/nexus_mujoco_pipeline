"""Top-down parallel-gripper skills. Positions and distances are in world metres."""

import numpy as np

from nexus.core.errors import ValidationError
from nexus.core.contracts import SkillSpec
from nexus.core.registry import register_skill
from nexus.core.skill_registry import BaseSkill, EpisodeEvidence, ExecutionContext
from .targets import instrument_target


_OBJECT = {"type": "string", "role": "object"}
_ARM = {"type": "string", "required": False}
_HEIGHT = {"type": "number", "minimum": .01, "required": False}
_MANIPULATION = ("manipulation",)
_CARRYING = ("held:{object}", "raised:{object}")
_ACQUIRE = ("-empty", "-on:{object}:*", "-on:*:{object}", "-in:{object}:*", "held:{object}")
_RELEASE = ("-held:{object}", "-raised:{object}", "empty")


def _position(ctx: ExecutionContext, name: str) -> np.ndarray:
    return ctx.data.body(name).xpos.copy()


def _half_size(meta: dict, name: str) -> np.ndarray:
    return np.asarray(meta["objects"][name]["half_size"])


def _contacts(frame: dict, name: str, minimum: float = 0.) -> set[str]:
    """A pad can distribute its normal load over several contact points."""
    loads = {}
    for a, b, force in frame["contacts"]:
        if name in (a, b) and force > 0.:
            other = b if a == name else a
            loads[other] = loads.get(other, 0.) + force
    return {other for other, load in loads.items() if load >= minimum}


def _pinched(frame: dict, name: str) -> bool:
    fingers = set(frame["finger_bodies"])
    return len(fingers) == 2 and fingers <= _contacts(frame, name, .1) and fingers <= _loaded(frame, name, .001)


def _released(frame: dict, name: str) -> bool:
    return not _contacts(frame, name).intersection(frame["finger_bodies"])


def _loaded(frame: dict, name: str, threshold: float) -> set[str]:
    """Require at least one contact point above the calibrated force threshold."""
    return {b if a == name else a for a, b, force in frame["contacts"]
            if name in (a, b) and force > threshold}


def _stable(tail: list[dict], *names: str) -> bool:
    if not tail:
        return True
    positions = [[f["positions"][name] for name in names] for f in tail]
    return bool(len(tail) == 15 and np.max(np.ptp(positions, axis=0)) < .0005)


@register_skill
class Grasp(BaseSkill):
    spec = SkillSpec(
        "grasp", "Approach an object from above and pinch it between both pads.",
        {"object": _OBJECT, "arm": _ARM}, ("empty",), _ACQUIRE,
        _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        name = params["object"]
        point = _position(ctx, name)
        ctx.robot.open_gripper()
        approach = point + [0, 0, .12]
        # Clear the last placement vertically before traversing to the next object.
        tcp = ctx.robot.tcp_position
        if tcp[2] < approach[2]:
            ctx.robot.move_ee([tcp[0], tcp[1], approach[2]])
        ctx.robot.move_ee(approach)
        ctx.robot.move_ee(point)
        ctx.robot.close_gripper(name)

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        name = params["object"]
        return (bool(evidence.frames) and _stable(evidence.settled, name)
                and all(_pinched(f, name) for f in evidence.frames[-1:] + evidence.settled))


@register_skill
class Lift(BaseSkill):
    spec = SkillSpec(
        "lift", "Lift the grasped object vertically by height (default 0.12 m).",
        {"object": _OBJECT, "arm": _ARM, "height": _HEIGHT}, ("held:{object}",),
        ("raised:{object}",), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        point = _position(ctx, params["object"])
        ctx.robot.move_ee(point + [0, 0, params.get("height", .12)])

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not evidence.frames:
            return False
        name = params["object"]
        initial_z = evidence.frames[0]["positions"][name][2]
        rise = max(.05, .9 * params.get("height", .12))
        return _stable(evidence.settled, name) and all(
            _pinched(f, name) and f["positions"][name][2] > initial_z + rise
            for f in evidence.frames[-1:] + evidence.settled
        )


@register_skill
class Pick(BaseSkill):
    spec = SkillSpec(
        "pick", "Grasp between both pads and lift vertically (default 0.12 m).",
        {"object": _OBJECT, "arm": _ARM, "height": _HEIGHT}, ("empty",),
        (*_ACQUIRE, "raised:{object}"), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        Grasp().execute(ctx, object=params["object"])
        Lift().execute(ctx, **params)

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not Lift().verify(evidence, **params):
            return False
        name = params["object"]
        start = evidence.frames[0]["positions"][name][2]
        return any(_pinched(f, name) and f["positions"][name][2] < start + .005
                   for f in evidence.frames)


def _above_target(ctx: ExecutionContext, name: str, target: str, clearance: float) -> np.ndarray:
    point = _position(ctx, target)
    point[2] += _half_size(ctx.meta, target)[2] + _half_size(ctx.meta, name)[2] + clearance
    return point


@register_skill
class MoveHeld(BaseSkill):
    spec = SkillSpec(
        "move_held", "Carry a lifted object above a target with vertical clearance in metres.",
        {"object": _OBJECT, "target": _OBJECT, "height": _HEIGHT},
        _CARRYING, (), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        point = _above_target(ctx, params["object"], params["target"], params.get("height", .09))
        ctx.robot.move_ee(point)

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not evidence.frames:
            return False
        name, target = params["object"], params["target"]
        end = evidence.frames[-1]
        offset = np.subtract(end["positions"][name], end["positions"][target])
        gap = offset[2] - _half_size(evidence.meta, name)[2] - _half_size(evidence.meta, target)[2]
        return bool(_pinched(end, name) and np.linalg.norm(offset[:2]) < .005
                    and abs(gap - params.get("height", .09)) < .005)


@register_skill
class Release(BaseSkill):
    spec = SkillSpec(
        "release", "Open the gripper to release the held object.", {"object": _OBJECT},
        ("held:{object}",), _RELEASE, _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        ctx.robot.open_gripper()

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        name = params["object"]
        return (bool(evidence.frames) and _stable(evidence.settled, name)
                and _released(evidence.frames[-1], name)
                and all(_released(f, name) and min(f["finger_opening"]) > .035 for f in evidence.settled))


def _lower_and_release(ctx: ExecutionContext, name: str, target: str) -> None:
    MoveHeld().execute(ctx, object=name, target=target)
    point = _above_target(ctx, name, target, .002)
    ctx.robot.move_ee(point)
    Release().execute(ctx, object=name)


def _aligned(frame, meta, name, target):
    offset = np.subtract(frame["positions"][name], frame["positions"][target])
    half = _half_size(meta, target)
    height = half[2] + _half_size(meta, name)[2]
    return (offset[2] > 0 and abs(offset[2] - height) < .003
            and np.linalg.norm(offset[:2]) < .01 and np.all(np.abs(offset[:2]) < half[:2]))


def _supported(frame: dict, meta: dict, name: str) -> bool:
    """Follow loaded contacts strictly downward through the stack to the table."""
    contacts = _loaded(frame, name, .001)
    return meta["support"] in contacts or any(
        _aligned(frame, meta, name, below) and _supported(frame, meta, below)
        for below in contacts.intersection(meta["objects"])
    )


@register_skill
class PlaceOn(BaseSkill):
    spec = SkillSpec(
        "place_on", "Carry to the target, lower to its top surface and release.",
        {"object": _OBJECT, "target": _OBJECT}, _CARRYING,
        (*_RELEASE, "on:{object}:{target}"), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        _lower_and_release(ctx, params["object"], params["target"])

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not evidence.frames:
            return False
        name, target = params["object"], params["target"]
        height = _half_size(evidence.meta, target)[2] + _half_size(evidence.meta, name)[2]
        if not any(_pinched(f, name) and f["positions"][name][2] > f["positions"][target][2] + height
                   for f in evidence.frames):
            return False
        for f in evidence.frames[-1:] + evidence.settled:
            if not (target in _loaded(f, name, .001) and _supported(f, evidence.meta, target)
                    and _released(f, name) and min(f["finger_opening"]) > .035
                    and _aligned(f, evidence.meta, name, target)):
                return False
        return _stable(evidence.settled, name, target)


def _load_basket(ctx: ExecutionContext, name: str, basket: dict) -> None:
    rim = ctx.data.geom(basket["rim_geom"])
    point = ctx.data.site(basket["site"]).xpos.copy()
    point[2] = rim.xpos[2] + ctx.model.geom(rim.id).size[2] + _half_size(ctx.meta, name)[2]
    ctx.robot.move_ee(point + [0, 0, .10])
    ctx.robot.move_ee(point + [0, 0, .002])
    ctx.robot.open_gripper()


def _in_basket(evidence: EpisodeEvidence, name: str, basket: dict) -> bool:
    """Check loaded clearance over the rim and support within the basket's working volume."""
    if not any(f["positions"][name][2] > .28 and len(set(f["finger_bodies"])) == 2
               and set(f["finger_bodies"]) <= _loaded(f, name, .1) for f in evidence.frames):
        return False
    for f in evidence.frames[-1:] + evidence.settled:
        pos = f["positions"][name]
        delta = np.subtract(pos, f["sites"][basket["site"]])
        if not (abs(delta[0]) < .10 and abs(delta[1]) < .07 and .165 < pos[2] < .23
                and basket["body"] in _loaded(f, name, .01) and _released(f, name)
                and min(f["finger_opening"]) > .035):
            return False
    if not evidence.settled:
        return True
    pos = np.asarray([f["positions"][name] for f in evidence.settled])
    return bool(len(pos) == 15 and np.max(np.linalg.norm(pos - pos[-1], axis=1)) < .003)


@register_skill
class PlaceIn(BaseSkill):
    spec = SkillSpec(
        "place_in", "Lower to the rim of an open container and release into the cavity.",
        {"object": _OBJECT, "target": {"type": "string", "role": "container"}}, _CARRYING,
        (*_RELEASE, "in:{object}:{target}"), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        name, target = params["object"], params["target"]
        if target not in ctx.meta["objects"]:
            basket = instrument_target(ctx.meta, target, "sites", "site", "rim_geom")
            _load_basket(ctx, name, basket)
            return
        if np.any(_half_size(ctx.meta, name)[:2] >= _half_size(ctx.meta, target)[:2]):
            raise ValidationError("Object is too wide for container")
        _lower_and_release(ctx, name, target)

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not evidence.frames:
            return False
        name, target = params["object"], params["target"]
        if target not in evidence.meta["objects"]:
            basket = instrument_target(evidence.meta, target, "sites", "site", "rim_geom")
            return _in_basket(evidence, name, basket)
        room = _half_size(evidence.meta, target) - _half_size(evidence.meta, name)
        for f in evidence.frames[-1:] + evidence.settled:
            offset = np.subtract(f["positions"][name], f["positions"][target])
            if not (_released(f, name) and target in _contacts(f, name)
                    and np.all(np.abs(offset) <= room + .001)):
                return False
        return _stable(evidence.settled, name, target)


@register_skill
class Retreat(BaseSkill):
    spec = SkillSpec(
        "retreat", "Withdraw the open gripper vertically by height (default 0.12 m).",
        {"arm": _ARM, "height": _HEIGHT}, ("empty",), (), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        point = np.asarray(ctx.robot.tcp_position)
        ctx.robot.move_ee(point + [0, 0, params.get("height", .12)])

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not evidence.frames:
            return False
        start, end = evidence.frames[0], evidence.frames[-1]
        return end["tcp"][2] - start["tcp"][2] > .9 * params.get("height", .12)
