"""Top-down parallel-gripper skills. Positions and distances are in world metres."""

import numpy as np

from nexus.core.contracts import SkillSpec
from nexus.core.skill_registry import register_skill
from nexus.skills.base import BaseSkill, EpisodeEvidence, ExecutionContext


_OBJECT = {"type": "string", "role": "object"}
_ARM = {"type": "string", "required": False}
_HEIGHT = {"type": "number", "minimum": .01, "required": False}
_MANIPULATION = ("manipulation",)
_CARRYING = ("held:{object}", "raised:{object}")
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
    return len(fingers) == 2 and fingers <= _contacts(frame, name, .1)


def _released(frame: dict, name: str) -> bool:
    return not _contacts(frame, name).intersection(frame["finger_bodies"])


@register_skill
class Grasp(BaseSkill):
    spec = SkillSpec(
        "grasp", "Approach an object from above and pinch it between both pads.",
        {"object": _OBJECT, "arm": _ARM}, ("empty",), ("-empty", "held:{object}"),
        _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        name = params["object"]
        point = _position(ctx, name)
        ctx.robot.open_gripper()
        ctx.robot.move_ee(point + [0, 0, .12])
        ctx.robot.move_ee(point)
        ctx.robot.close_gripper(name)

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        return bool(evidence.frames) and _pinched(evidence.frames[-1], params["object"])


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
        start, end = evidence.frames[0], evidence.frames[-1]
        rise = end["positions"][name][2] - start["positions"][name][2]
        return _pinched(end, name) and rise > .9 * params.get("height", .12)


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
        return bool(evidence.frames) and _released(evidence.frames[-1], params["object"])


def _lower_and_release(ctx: ExecutionContext, name: str, target: str) -> None:
    MoveHeld().execute(ctx, object=name, target=target)
    point = _above_target(ctx, name, target, .002)
    ctx.robot.move_ee(point)
    Release().execute(ctx, object=name)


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
        end = evidence.frames[-1]
        offset = np.subtract(end["positions"][name], end["positions"][target])
        half = _half_size(evidence.meta, target)
        height = half[2] + _half_size(evidence.meta, name)[2]
        return bool(target in _contacts(end, name) and _released(end, name)
                    and np.all(np.abs(offset[:2]) < half[:2]) and abs(offset[2] - height) < .003)


@register_skill
class PlaceIn(BaseSkill):
    spec = SkillSpec(
        "place_in", "Lower to the rim of an open container and release into the cavity.",
        {"object": _OBJECT, "target": _OBJECT}, _CARRYING,
        (*_RELEASE, "in:{object}:{target}"), _MANIPULATION,
    )

    def execute(self, ctx: ExecutionContext, **params) -> None:
        name, target = params["object"], params["target"]
        if np.any(_half_size(ctx.meta, name)[:2] >= _half_size(ctx.meta, target)[:2]):
            raise ValueError("Object is too wide for container")
        _lower_and_release(ctx, name, target)

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        if not evidence.frames:
            return False
        name, target = params["object"], params["target"]
        end = evidence.frames[-1]
        offset = np.subtract(end["positions"][name], end["positions"][target])
        room = _half_size(evidence.meta, target) - _half_size(evidence.meta, name)
        return bool(_released(end, name) and target in _contacts(end, name)
                    and np.all(np.abs(offset) <= room + .001))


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
