"""Linker Hand O6 precision placement and control actuation."""
import numpy as np

from nexus.core.errors import PhysicalFailure, ValidationError
from nexus.core.contracts import SkillSpec
from nexus.core.registry import register_skill
from nexus.core.skill_registry import BaseSkill

from .targets import instrument_target

_DEX = ("dexterous_o6",)
_HAND = {"type": "string", "role": "hand", "enum": ["left", "right"]}
_OBJ = {"type": "string", "role": "object"}


def _load(frame, name, bodies):
    return sum(force for a, b, force in frame["contacts"]
               if (name == a and b in bodies) or (name == b and a in bodies))


def _digits(frame, hand, group="finger_bodies"):
    return {n for n in frame[group] if n.startswith(hand[0] + "h_")}


def _placement(meta, target):
    if target == "table" or target in meta["objects"]:
        return {"body": target}
    return instrument_target(meta, target, "sites", "site")


def _free_table_spot(ctx, name):
    """Find a nearby drop point with enough clearance for the fingers."""
    m, d = ctx.model, ctx.data
    table = m.geom("table").id
    center, size = d.geom_xpos[table], m.geom_size[table]
    origin = d.body(name).xpos[:2]
    margin = .05 + max(ctx.meta["objects"][name]["half_size"][:2])
    ids = np.flatnonzero((m.geom_contype | m.geom_conaffinity) & (np.arange(m.ngeom) != table))
    rotation = d.geom_xmat[ids].reshape(-1, 3, 3)
    bounds = m.geom_aabb[ids]
    xy = (d.geom_xpos[ids] + (rotation @ bounds[:, :3, None])[:, :, 0])[:, :2]
    half = (abs(rotation) @ bounds[:, 3:, None])[:, :2, 0]
    for distance in (.12, .2, .3):
        for angle in np.arange(8)*np.pi/4:
            point = origin + distance * np.array([np.cos(angle), np.sin(angle)])
            if np.any(abs(point-center[:2]) + margin > size[:2]):
                continue
            if not np.any(np.all(abs(xy-point) < half + margin, axis=1)):
                return np.r_[point, center[2]+size[2]], .08
    raise PhysicalFailure("No clear tabletop placement within reach")


def _surface(ctx, target):
    """Center of the widest supporting face and clearance above its housing."""
    m, d = ctx.model, ctx.data
    body = m.body(target)
    collision = m.geom_contype | m.geom_conaffinity
    ids = np.flatnonzero((m.geom_bodyid == body.id) & collision)
    if not len(ids):
        raise ValidationError(f"No supporting geometry on {target}")
    half = np.abs(d.geom_xmat[ids].reshape(-1, 3, 3)) @ m.geom_aabb[ids, 3:, None]
    g = np.argmax(half[:, 0, 0] * half[:, 1, 0])
    point = d.geom_xpos[ids[g]] + [0, 0, half[g, 2, 0]]
    parent = m.body_parentid[body.id]
    housing = np.flatnonzero((m.geom_bodyid == parent) & collision) if parent else ids
    rim = max((d.geom_xpos[i, 2] + abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m.geom_aabb[i, 3:]
               for i in housing), default=point[2])
    return point, max(.08, rim - point[2] + .06)


@register_skill
class O6PrecisionPinchPlace(BaseSkill):
    """Thumb-index fingertip precision pinch and placement (Stages 15 & ultrasonic cleaner part loading)."""

    spec = SkillSpec(
        name="o6_precision_pinch_place",
        description="使用 Linker O6 拇指与食指指尖精密捏取目标物体并平稳放置到指定目标位（适用于扣式电池成品取放、超声清洗练习件入篮/取回）",
        parameters={"object": _OBJ, "target": {"type": "string", "role": "destination"}, "hand": _HAND},
        preconditions=("empty",),
        effects=("at:{object}:{target}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, *, object, target, hand):
        robot = ctx.robot
        target = _placement(ctx.meta, target)["body"]
        obj = ctx.data.body(object)
        half = ctx.meta["objects"][object]["half_size"]
        robot.pinch_object(object, hand)
        support, clearance = (_free_table_spot(ctx, object) if target == "table"
                              else _surface(ctx, target))
        safe_z = max(obj.xpos[2] + .08, support[2] + clearance)

        def carry(point, duration):
            # Correct the measured offset after lift and any small slip in transit.
            tcp, quat = robot.palm_pose(hand)
            robot.move_palm(tcp + point - obj.xpos, quat, hand, duration)

        carry(np.r_[obj.xpos[:2], safe_z], .7)
        carry(np.r_[support[:2], safe_z], .8)
        if target != "table":
            support, _ = _surface(ctx, target)
        carry(support + [0, 0, half[2] + .008], .56)
        robot.release_hand(hand)
        tcp, quat = robot.palm_pose(hand)
        robot.move_palm(np.r_[tcp[:2], safe_z], quat, hand, .52)
        robot.wait(.16)

    def verify(self, evidence, *, object, target, hand):
        frames = evidence.frames
        if len(frames) < 20 or len(evidence.settled) not in (0, 15):
            return False
        placement = _placement(evidence.meta, target)
        target = placement["body"]
        start = np.asarray(frames[0]["positions"][object])
        held = [f["positions"][object] for f in frames
                if f["positions"][object][2] > start[2] + .015
                and all(_load(f, object, _digits(f, hand, group)) > .05
                        for group in ("thumb_bodies", "opposing_bodies"))]
        tail = frames[-15:] + evidence.settled
        pos = np.array([f["positions"][object] for f in tail])
        travel = np.linalg.norm(pos[-1, :2] - start[:2])
        if (len(held) < 5 or np.linalg.norm(np.ptp(held, axis=0)[:2]) < travel*.75
                or np.ptp(pos, axis=0).max() > .0005):
            return False
        if not all(_load(f, object, {target}) > 0 and not _load(f, object, f["finger_bodies"])
                   for f in tail):
            return False
        if target == "table":
            return True
        objects = evidence.meta["objects"]
        if target in objects:
            delta = pos - np.array([f["positions"][target] for f in tail])
            half = np.asarray(objects[target]["half_size"])
            if "inner_radius" in objects[target]:
                radius = objects[object]["half_size"][0]
                return bool(np.all(np.linalg.norm(delta[:, :2], axis=1) + radius
                                   <= objects[target]["inner_radius"]) and np.all(abs(delta[:, 2]) < half[2]))
            return bool(np.all(abs(delta[:, :2]) <= half[:2]) and np.all(delta[:, 2] > 0))
        zone = placement["site"]
        if zone not in evidence.meta["zones"]:
            return False
        offset = pos - np.array([f["sites"][zone] for f in tail])
        return bool(np.all(abs(offset) <= evidence.meta["zones"][zone]))


@register_skill
class O6FingerTwistAndPress(BaseSkill):
    """Fingertip rotary twist and axial press (Stage 14 relief valve & SCIENTZ ultrasonic cleaner dial)."""

    spec = SkillSpec(
        name="o6_finger_twist_and_press",
        description="使用 Linker O6 指尖摩擦旋转旋钮/阀门或轴向按压确认启动（适用于 MSK-110 卸压阀、SCIENTZ 超声清洗仪定时旋钮）",
        parameters={
            "target": {"type": "string", "role": "control"},
            "hand": _HAND,
            "action": {"type": "string", "enum": ["twist_cw", "twist_ccw", "press_confirm", "press_start"]},
            "value": {"type": "number", "exclusiveMinimum": 0, "default": 1, "required": False},
        },
        preconditions=(),
        effects=("actuated:{target}:{action}:{value:g}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, *, target, hand, action, value=1):
        target = instrument_target(ctx.meta, target, "controls")["body"]
        if action.startswith("twist_"):
            ctx.robot.twist_target(target, action.removeprefix("twist_"), value, hand)
        else:
            ctx.robot.press_target(target, hand)

    def verify(self, evidence, *, target, hand, action, value=1):
        frames = evidence.frames
        if not frames:
            return False
        target = instrument_target(evidence.meta, target, "controls")["body"]
        first = frames[0]
        twist = action.startswith("twist_")
        kind = "hinge" if twist else "slide"
        joints = [j for j, b in first["joint_bodies"].items()
                  if b == target and first["joint_types"][j] == kind]
        if len(joints) != 1:
            return False
        joint = joints[0]
        travel = [f["joints"][joint] - first["joints"][joint] for f in frames
                  if _load(f, target, _digits(f, hand)) > .01]
        tail = frames[-1:] + evidence.settled
        if (not travel or len(evidence.settled) not in (0, 15)
                or any(_load(f, target, f["finger_bodies"]) for f in tail)):
            return False
        end = np.array([f["joints"][joint] - first["joints"][joint] for f in tail])
        if not twist:
            return bool(np.max(np.abs(travel)) > .0005 and np.max(np.abs(end)) < .0005)
        sign = -1 if action == "twist_ccw" else 1
        expected = 2*np.pi*value
        if joint in first["joint_ranges"]:
            bound = first["joint_ranges"][joint][int(sign > 0)]
            expected = min(expected, abs(bound - first["joints"][joint]))
        return bool(expected > 0 and np.ptp(travel) > .4*expected
                    and np.all(abs(sign * end - expected) <= max(.08, .1*expected)))
