"""O6 hand tools. Operate through the palm and fingers, observe the passive tool joints."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from nexus.core.contracts import SkillSpec
from nexus.core.errors import ValidationError
from nexus.core.registry import register_skill
from nexus.core.skill_registry import BaseSkill

_DEX = ("dexterous_o6",)
_HAND = {"type": "string", "role": "hand", "enum": ["left", "right"]}
_OBJ = {"type": "string", "role": "object"}
_UP = np.array([0., 0., 1.])
_STROKE_M_PER_UL = .00265 / 100  # Crystalgen R3 metering stroke, see cell_cycle.acceptance._dose


def _name(names, *roles):
    """MjSpec may prefix instrument names on attachment. Never guess between two tools."""
    for role in roles:
        if role in names:
            return role
        matches = [name for name in names if name.endswith("_" + role)]
        if len(matches) == 1:
            return matches[0]
    return None


def _live(ctx, kind, *roles):
    lookup = getattr(ctx.model, kind)
    count = ctx.model.njnt if kind == "joint" else getattr(ctx.model, "n" + kind)
    names = [lookup(i).name for i in range(count)]
    name = _name(names, *roles)
    if not name:
        raise ValidationError(f"O6 tool requires a {kind} named {' or '.join(roles)}")
    return getattr(ctx.data, kind)(name)


def _point(frame, *roles):
    for role in roles:
        for key in ("sites", "positions"):
            table = frame.get(key, {})
            if name := _name(table, role):
                return np.asarray(table[name])
    return np.full(3, np.nan)


def _contacts(frame, *roles, minimum=0.):
    loads = {}
    for a, b, force in frame.get("contacts", ()):
        if force > 0:
            for body, other in ((a, b), (b, a)):
                if any(body == r or body.endswith("_" + r) for r in roles):
                    loads[other] = loads.get(other, 0.) + force
    return {other for other, force in loads.items() if force > minimum}


def _held(frame, hand, *roles):
    prefix = hand[0] + "h_"
    pads = {p for p in _contacts(frame, *roles, minimum=.05) if p.startswith(prefix)}
    return all(pads.intersection(frame.get(group, ())) for group in ("thumb_bodies", "opposing_bodies"))


def _grasp(ctx, hand, point, profile, closure):
    ctx.robot.release_hand(hand=hand)
    ctx.robot.move_palm(point + .05 * _UP, hand=hand)
    ctx.robot.move_palm(point, hand=hand, duration=.4)
    ctx.robot.set_hand_profile(profile, closure, hand=hand)


def _move_feature(ctx, hand, feature, target, rotation=None, duration=.5):
    """Move a point on a tool with its measured offset from the pinch center."""
    tcp, quat = ctx.robot.palm_pose(hand)
    offset = np.subtract(tcp, feature)
    if rotation is not None:
        offset = rotation.apply(offset)
        quat = (rotation * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
    ctx.robot.move_palm(target + offset, quat, hand=hand, duration=duration)


def _transfer(ctx, hand, read_point, destination, rotation=None):
    start = read_point().copy()
    safe_z = max(start[2], destination[2]) + .04
    _move_feature(ctx, hand, start, np.r_[start[:2], safe_z])
    _move_feature(ctx, hand, read_point(), np.r_[destination[:2], safe_z], rotation)
    _move_feature(ctx, hand, read_point(), destination)


class _Tweezers:
    """Physical addresses for the passive tool selected by its declared control."""

    def __init__(self, meta):
        tools = [info for info in meta["instruments"].values() if "tw_close" in info["controls"]]
        if len(tools) != 1:
            raise ValidationError("Tweezer operations require one instrument with a tw_close control")
        info = tools[0]
        tips = [info["sites"][key] for key in ("tw_tip_a", "tw_tip_b")]
        self.blades = tuple(ref["body"] for ref in tips)
        self.tips = tuple(ref["site"] for ref in tips)
        self.body = info["body"]
        self.handle = info["sites"]["grip_point"]["site"]
        self.hinge, = info["controls"]["tw_close"]["joints"]
        self.upright = info.get("support") == "tweezer_stand"

    def midpoint(self, ctx):
        a, b = (ctx.data.site(name).xpos for name in self.tips)
        return (a + b) / 2

    def axis(self, ctx):
        a, b = (ctx.data.site(name).xpos for name in self.tips)
        return b - a


def _pickup(ctx, hand, refs):
    tool = ctx.data.body(refs.body)
    ctx.state["tweezer_home"] = (tool.xpos.copy(), tool.xmat.copy())
    if refs.upright:
        ctx.robot.grasp_wafer_tweezers(tool.xpos.copy(), refs.axis(ctx), hand)
    else:
        handle = ctx.data.site(refs.handle).xpos.copy()
        ctx.robot.grasp_tweezers(handle, Rotation.from_matrix(tool.xmat.reshape(3, 3)), hand)
    tcp, quat = ctx.robot.palm_pose(hand)
    ctx.robot.move_palm(tcp + .055 * _UP, quat, hand=hand)
    ctx.state["tweezer_hand"] = hand


@register_skill
class O6TweezerGraspPark(BaseSkill):
    spec = SkillSpec(
        name="o6_tweezer_grasp_park",
        description="使用 Linker O6 夹持精密镊子、旋腕对槽或归位至蓝/红盖支架",
        parameters={"hand": _HAND, "mode": {"type": "string", "enum": ["pickup", "align_slot", "park"]}},
        effects=("tweezer_state:{mode}",), capabilities=_DEX,
    )

    def execute(self, ctx, *, hand, mode):
        refs = _Tweezers(ctx.meta)
        if mode == "pickup":
            _pickup(ctx, hand, refs)
            return
        tool = ctx.data.body(refs.body)
        if mode == "align_slot":
            entry = _live(ctx, "site", "slot_1_entry").xpos.copy()
            pick = _live(ctx, "site", "slot_1_pick").xpos.copy()
            turn, _ = Rotation.align_vectors(pick - entry, refs.midpoint(ctx) - tool.xpos)
            _transfer(ctx, hand, lambda: refs.midpoint(ctx), entry, turn)
            return
        if "tweezer_home" in ctx.state:
            home, orientation = ctx.state.pop("tweezer_home")
            turn = Rotation.from_matrix(orientation.reshape(3, 3) @ tool.xmat.reshape(3, 3).T)
        else:
            home = _live(ctx, "site", "tweezer_stand_seat", "tweezer_return").xpos.copy()
            turn = None
        _transfer(ctx, hand, lambda: tool.xpos, home, turn)
        ctx.robot.release_hand(hand=hand)
        ctx.robot.move_palm(ctx.robot.palm_pose(hand)[0] + .05 * _UP, hand=hand)
        ctx.robot.wait(.2)
        ctx.state.pop("tweezer_hand", None)

    def verify(self, evidence, *, hand, mode):
        frames = evidence.frames
        if not frames or len(evidence.settled) not in (0, 15):
            return False
        refs = _Tweezers(evidence.meta)
        tail = frames[-1:] + evidence.settled
        if mode == "pickup":
            start = _point(frames[0], refs.body)[2]
            return all(_held(f, hand, *refs.blades) and _point(f, refs.body)[2] > start + .01 for f in tail)
        if mode == "align_slot":
            for f in tail:
                tip = (_point(f, refs.tips[0]) + _point(f, refs.tips[1])) / 2
                if not (_held(f, hand, *refs.blades) and np.linalg.norm(tip - _point(f, "slot_1_entry")) < .004):
                    return False
            return True
        tail = frames[-3:] + evidence.settled
        for frame in tail:
            contacts = _contacts(frame, *refs.blades)
            if any(p.startswith(("rh_", "lh_")) for p in contacts):
                return False
            if not any("tweezer_stand" in p or p.endswith(("blue_organizer", "red_organizer")) for p in contacts):
                return False
        positions = [_point(f, refs.body) for f in tail]
        return bool(len(frames) >= 3 and np.max(np.ptp(positions, axis=0)) < .001
                    and any(_held(f, hand, *refs.blades) for f in frames))


def _place_wafer(ctx, refs, hand, obj, base, diameter, rim_height):
    # Center both tips about the edge while still above the pedestal. The
    # gripping faces extend 1.5 mm up from the distal sites to their centers.
    start = obj.xpos.copy()
    tips = refs.midpoint(ctx)
    _move_feature(ctx, hand, tips, np.r_[start[:2], tips[2]], duration=.6)
    _move_feature(ctx, hand, refs.midpoint(ctx), start - .0015 * _UP)
    ctx.robot.squeeze_wafer_tweezers(diameter, hand)
    tips = refs.midpoint(ctx)
    _move_feature(ctx, hand, tips, tips + .04 * _UP)
    # Re-measure after each leg to correct small elastic deflections. Keep
    # the pads clear of the can wall while the wafer drops into the recess.
    _move_feature(ctx, hand, obj.xpos, np.r_[base.xpos[:2], obj.xpos[2]], duration=.8)
    # The moving jaw unloads asymmetrically. Lead the measured opening
    # direction by the calibrated 0.85 mm lateral shift during relaxation.
    axis = refs.axis(ctx)
    lead = .00085 * axis / np.linalg.norm(axis)
    _move_feature(ctx, hand, obj.xpos, base.xpos + lead + (rim_height + .0034) * _UP)
    ctx.robot.squeeze_wafer_tweezers(None, hand)
    tips = refs.midpoint(ctx)
    _move_feature(ctx, hand, tips, tips + .04 * _UP)


@register_skill
class O6TweezerMicroManipulate(BaseSkill):
    spec = SkillSpec(
        name="o6_tweezer_micro_manipulate",
        description="通过 O6 拇指/食指捏合驱动镊尖闭合，完成薄片/底壳/隔膜/垫片/顶盖的夹取、微调对齐与入模",
        parameters={"object": _OBJ, "target": {"type": "string", "role": "target"}, "hand": _HAND,
                    "operation": {"type": "string", "enum": ["seat", "place", "nudge_align", "level", "load_die"]}},
        effects=("micro_placed:{object}:{target}",), capabilities=_DEX,
    )

    def execute(self, ctx, *, object, target, hand, operation):
        obj = _live(ctx, "body", object)
        base = _live(ctx, "body", target)
        refs = _Tweezers(ctx.meta)
        if ctx.state.get("tweezer_hand") != hand:
            _pickup(ctx, hand, refs)
        dims = ctx.meta["objects"][object]["half_size"]
        radius, height = dims[0], dims[2]
        if refs.upright and operation in ("place", "seat"):
            rim_height = ctx.meta["objects"][target]["half_size"][2]
            _place_wafer(ctx, refs, hand, obj, base, 2 * radius, rim_height)
            ctx.robot.wait(.2)
            return
        start, goal = obj.xpos.copy(), base.xpos.copy()
        if operation in ("nudge_align", "level"):
            ctx.robot.squeeze_tweezers(.95, hand)
            if operation == "nudge_align":
                direction = goal - start
                direction[2] = 0
                direction /= max(np.linalg.norm(direction), 1e-9)
                edge = start - direction * radius
                _transfer(ctx, hand, lambda: refs.midpoint(ctx), edge - direction * .001)
                _move_feature(ctx, hand, refs.midpoint(ctx), edge + direction * np.linalg.norm((goal - start)[:2]))
            else:
                _transfer(ctx, hand, lambda: refs.midpoint(ctx), start + (height - .0001) * _UP)
            ctx.robot.wait(.12)
        else:
            # Grip the accessible rim, then transport the measured object center.
            ctx.robot.squeeze_tweezers(.45, hand)
            axis = ctx.data.body(refs.body).xmat.reshape(3, 3)[:, 0]
            rim = start - axis * radius * .7
            _transfer(ctx, hand, lambda: refs.midpoint(ctx), rim)
            ctx.robot.squeeze_tweezers(.96, hand)
            base_height = ctx.meta["objects"].get(target, {}).get("half_size", [0., 0., 0.])[2]
            if operation == "load_die":
                goal = _live(ctx, "site", "press_place", "assembly_target").xpos.copy()
                base_height = 0.
            _transfer(ctx, hand, lambda: obj.xpos, goal + (height + base_height + .0005) * _UP)
            ctx.robot.squeeze_tweezers(.45, hand)
        ctx.robot.move_palm(ctx.robot.palm_pose(hand)[0] + .035 * _UP, hand=hand)
        ctx.robot.wait(.2)

    def verify(self, evidence, *, object, target, hand, operation):
        frames = evidence.frames
        if not frames or len(evidence.settled) not in (0, 15):
            return False
        refs = _Tweezers(evidence.meta)
        tail = frames[-1:] + evidence.settled
        for f in tail:
            contacts = _contacts(f, object)
            if (not _name(contacts, target) or _name(contacts, *refs.blades)
                    or any(p.startswith(("rh_", "lh_")) for p in contacts)):
                return False
        if not np.max(np.ptp([_point(f, object) for f in tail], axis=0)) < .0005:
            return False
        if operation in ("level", "nudge_align"):
            if not any(_held(f, hand, *refs.blades) and _name(_contacts(f, object), *refs.blades) for f in frames):
                return False
            if operation == "level":
                return all(1 - 2 * (q[1]**2 + q[2]**2) > np.cos(np.deg2rad(.5))
                           for q in (f["orientations"][object] for f in tail))
            return all(np.linalg.norm((_point(f, object) - _point(f, target))[:2]) < .001 for f in tail)
        return _verify_transfer(evidence, refs, object, target, hand)


def _verify_transfer(evidence, refs, obj, target, hand):
    frames = evidence.frames
    start = _point(frames[0], obj)
    carried = []
    for frame in frames:
        contacts = _contacts(frame, obj)
        if any(p.startswith(("rh_", "lh_")) for p in contacts):
            return False
        if (_point(frame, obj)[2] > start[2] + .005 and _held(frame, hand, *refs.blades)
                and all(_name(contacts, blade) for blade in refs.blades)):
            carried.append(frame)
    if not carried:
        return False
    objects = evidence.meta.get("objects", {})
    shell = objects.get(target, {})
    if "inner_radius" not in shell:
        return True

    # A loaded lift alone cannot establish a transfer. Check both tip sites
    # against the wafer rim, and compare the passive hinge before and after.
    radius, _, height = objects[obj]["half_size"]
    positions = [_point(f, obj) for f in carried]
    travel = np.linalg.norm((_point(frames[-1], obj) - start)[:2])
    if len(carried) < 5 or np.linalg.norm(np.ptp(positions, axis=0)[:2]) < .75 * travel:
        return False
    if refs.upright:
        open_angle = np.min([f.get("joints", {}).get(refs.hinge, np.nan) for f in (frames[0], frames[-1])])
        for frame, center in zip(carried, positions):
            angle = frame.get("joints", {}).get(refs.hinge, np.nan)
            if not angle < open_angle - .003:
                return False
            for tip in refs.tips:
                if not np.linalg.norm(_point(frame, tip) - center) <= radius + .002:
                    return False

    # Rim contact alone is insufficient. Require stable support inside the
    # can both at release and after any subsequent tool parking motion.
    tail = frames[-15:] + evidence.settled
    for frame in tail:
        contacts = _contacts(frame, obj)
        delta = _point(frame, obj) - _point(frame, target)
        if (not _name(contacts, target) or _name(contacts, *refs.blades)
                or any(p.startswith(("rh_", "lh_")) for p in contacts)
                or np.linalg.norm(delta[:2]) + radius > shell["inner_radius"]
                or abs(delta[2]) + height > shell["half_size"][2]):
            return False
    return bool(np.max(np.ptp([_point(f, obj) for f in tail], axis=0)) < .0005)


def _pinky_tip(ctx):
    """Use the end of the actual distal collision mesh, measured along the finger."""
    geom = _live(ctx, "geom", "rh_pinky_distal_col_geom")
    mesh = ctx.model.mesh(int(ctx.model.geom_dataid[geom.id]))
    start = int(mesh.vertadr[0])
    vertices = ctx.model.mesh_vert[start:start + int(mesh.vertnum[0])]
    points = vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
    shaft = _live(ctx, "body", "rh_pinky_distal").xmat.reshape(3, 3)[:, 2]
    axial = points @ shaft
    return points[axial > axial.max() - .0005].mean(axis=0), shaft


@register_skill
class O6BimanualPipetteDose(BaseSkill):
    spec = SkillSpec(
        name="o6_bimanual_pipette_dose",
        description="双灵巧手协同移液：左手拇/食/中三指稳持移液枪，右手小指精准按压与释放活塞完成吸液/滴加",
        parameters={"phase": {"type": "string", "enum": ["aspirate", "dispense"]},
                    "dose_ul": {"type": "number", "minimum": 10, "maximum": 100}},
        effects=("pipette_phase:{phase}",), capabilities=(*_DEX, "dual_arm"),
    )

    def execute(self, ctx, *, phase, dose_ul):
        tip = _live(ctx, "site", "pipette_tip_site")
        cap = _live(ctx, "site", "pipette_button_site")
        slider = _live(ctx, "joint", "pipette_plunger_slide")
        if phase == "aspirate":
            port = _live(ctx, "site", "aspirate_surface").xpos.copy() + .0005 * _UP
        else:
            port = _live(ctx, "body", "assembly_cup", "case_shell").xpos.copy() + .005 * _UP
        if not ctx.state.get("held_pipette"):
            _grasp(ctx, "left", _live(ctx, "site", "pipette_grasp_site").xpos.copy(), "pinch_3finger", .85)
            ctx.state["held_pipette"] = True
        upright, _ = Rotation.align_vectors(_UP, slider.xaxis)
        _transfer(ctx, "left", lambda: tip.xpos, port, upright)

        ctx.robot.set_hand_profile("pinch_3finger", .9, hand="right")
        pad, shaft = _pinky_tip(ctx)
        axis = slider.xaxis.copy()
        turn, _ = Rotation.align_vectors(-axis, shaft)
        _move_feature(ctx, "right", pad, cap.xpos + .02 * axis, turn)
        _move_feature(ctx, "right", _pinky_tip(ctx)[0], cap.xpos.copy())
        stroke = dose_ul * _STROKE_M_PER_UL
        _move_feature(ctx, "right", _pinky_tip(ctx)[0], cap.xpos - stroke * axis, duration=.25)
        if phase == "aspirate":
            # Maintain compression as both hands lower the nozzle through the surface.
            for _ in range(10):
                for hand in ("right", "left"):
                    ctx.robot.move_palm(ctx.robot.palm_pose(hand)[0] - .00015 * _UP, hand=hand, duration=.02)
        ctx.robot.move_palm(ctx.robot.palm_pose("right")[0] + stroke * axis, hand="right", duration=.4)
        ctx.robot.move_palm(ctx.robot.palm_pose("right")[0] + .04 * axis, hand="right")
        ctx.robot.wait(.15)
        ctx.robot.move_palm(ctx.robot.palm_pose("left")[0] + .03 * _UP, hand="left")

    def verify(self, evidence, *, phase, dose_ul):
        slide = _name(evidence.frames[0].get("joints", {}), "pipette_plunger_slide") if evidence.frames else None
        if not slide or len(evidence.settled) not in (0, 15):
            return False
        strokes = np.array([-f["joints"][slide] for f in evidence.frames])
        peak = int(np.argmax(strokes))
        expected = dose_ul * _STROKE_M_PER_UL
        if not (abs(strokes[0]) < expected * .15 and abs(strokes[peak] - expected) < expected * .15
                and all(abs(f["joints"][slide]) < expected * .15
                        and "rh_pinky_distal" not in _contacts(f, "pipette_plunger")
                        for f in evidence.frames[-1:] + evidence.settled)):
            return False

        # Read both phases from compressed to relaxed. Dispensing meters on
        # the downstroke, so its evidence is traversed in reverse time.
        frames = evidence.frames if phase == "aspirate" else reversed(evidence.frames)
        compressed = None
        for frame in frames:
            grip = _contacts(frame, "pipette")
            tripod = all(any(p.startswith(f"lh_{digit}_") for p in grip) for digit in ("thumb", "index", "middle"))
            tip = _point(frame, "pipette_tip_site")
            if phase == "aspirate":
                d = tip - _point(frame, "aspirate_surface")
                aligned = np.linalg.norm(d[:2]) < .008 and -.0017 < d[2] < 0
            else:
                d = tip - _point(frame, "assembly_cup", "case_shell")
                aligned = np.linalg.norm(d[:2]) < .007 and .0022 < d[2] < .01
            if not (tripod and aligned):
                compressed = None
                continue
            stroke = -frame["joints"][slide]
            if "rh_pinky_distal" in _contacts(frame, "pipette_plunger"):
                compressed = max(compressed or 0., stroke)
            if compressed is not None and compressed - stroke >= .85 * expected:
                return True
        return False


@register_skill
class O6PowerGraspLever(BaseSkill):
    spec = SkillSpec(
        name="o6_power_grasp_lever",
        description="使用 Linker O6 全掌五指力握（Power Grasp）驱动 MSK-110 手动液压压杆完成往复压封",
        parameters={"target": {"type": "string", "role": "target"}, "hand": _HAND},
        effects=("lever_cycled:{target}",), capabilities=_DEX,
    )

    def execute(self, ctx, *, target, hand):
        body = _live(ctx, "body", target, "press_handle" if target == "msk110_handle" else target)
        hinges = [j for j in np.flatnonzero(ctx.model.jnt_bodyid == body.id)
                  if ctx.model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE]
        if len(hinges) != 1:
            raise ValidationError(f"Expected a single lever hinge on {target}")
        j = int(hinges[0])
        grip = _live(ctx, "site", body.name + "_grasp")
        ctx.robot.set_hand_profile("tube_wrap", .01, hand=hand, duration=.5)
        center, axis = ctx.data.xanchor[j].copy(), ctx.data.xaxis[j].copy()
        # Align the finger row with the shaft. The open hand slides over the
        # grip before curling, so the palm need not pass through the lever.
        radial = grip.xpos - center
        radial -= axis * (radial @ axis)
        if np.linalg.norm(radial) < .001:
            raise ValidationError(f"Lever grasp site too close to {target} pivot")
        along = -radial / np.linalg.norm(radial)
        wrist = Rotation.from_matrix(np.column_stack((-axis, along, np.cross(-axis, along))))
        if hand == "left":
            wrist *= Rotation.from_rotvec([0, 0, np.pi])
        base = _live(ctx, "body", hand[0] + "h_hand_base_link")
        tcp, quat = ctx.robot.palm_pose(hand)
        local_tcp = Rotation.from_quat(quat, scalar_first=True).inv().apply(tcp - base.xpos)
        # Center of the O6 tube-wrap aperture in hand-base coordinates (m).
        delta = wrist.apply(local_tcp - [.052, 0., .080])
        quat = wrist.as_quat(scalar_first=True)
        ctx.robot.move_palm(grip.xpos + delta + .12 * _UP, quat, hand=hand)
        ctx.robot.move_palm(grip.xpos + delta, quat, hand=hand)
        ctx.robot.set_hand_profile("tube_wrap", .88, hand=hand, duration=.4)
        ctx.robot.wait(.1)
        tcp, quat = ctx.robot.palm_pose(hand)
        orientation = Rotation.from_quat(quat, scalar_first=True)
        limits = ctx.model.jnt_range[j] - ctx.data.joint(j).qpos[0]
        travel = .8 * limits[np.argmax(np.abs(limits))] if ctx.model.jnt_limited[j] else .6
        for angle in np.r_[np.linspace(0, travel, 9)[1:], np.linspace(travel, 0, 9)[1:]]:
            rotation = Rotation.from_rotvec(angle * axis)
            ctx.robot.move_palm(center + rotation.apply(tcp - center),
                                (rotation * orientation).as_quat(scalar_first=True), hand=hand, duration=.09)
        ctx.robot.release_hand(hand=hand)
        ctx.robot.move_palm(tcp + .05 * _UP, hand=hand)

    def verify(self, evidence, *, target, hand):
        if not evidence.frames or len(evidence.settled) not in (0, 15):
            return False
        frame = evidence.frames[0]
        owners = frame.get("joint_bodies", {})
        body = _name(owners.values(), target, "press_handle" if target == "msk110_handle" else target)
        hinges = [j for j, owner in owners.items()
                  if owner == body and frame.get("joint_types", {}).get(j, "hinge") == "hinge"]
        if len(hinges) != 1:
            return False
        angles = [f["joints"][hinges[0]] for f in evidence.frames if _held(f, hand, body)]
        if len(angles) < 3 or np.ptp(angles) <= .05:
            return False
        tolerance = .2 * np.ptp(angles)
        return bool(abs(angles[-1] - angles[0]) < tolerance and all(
            abs(f["joints"][hinges[0]] - angles[0]) < tolerance
            and not any(p.startswith(("lh_", "rh_")) for p in _contacts(f, body))
            for f in evidence.settled
        ))
