"""Position servo control of a Linker O6 on a Cartesian carrier or G2 arm."""
from copy import copy

import mujoco as mj
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from nexus.robots.o6_hand import (
    O6_PROFILES, O6_TCP_IN_BASE_POS, o6_actuator_names, o6_coupled_qpos,
    o6_grip_targets, o6_pad_geom_names, o6_thumb_and_opposing_contacts,
)
from nexus.core.errors import PhysicalFailure, ValidationError
from nexus.assets.o6_carrier import AXES, MOUNT
from nexus.core.registry import register_robot
from .base import RobotAdapter


def _orientation(body):
    return Rotation.from_matrix(body.xmat.reshape(3, 3))


def _arm_ik(model, data, site, ids, position, orientation):
    """Damped least squares at the flange site, with inactive DOFs frozen."""
    scratch = copy(data)
    q, dof = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    bounds = np.where(model.jnt_limited[ids, None], model.jnt_range[ids], [-np.inf, np.inf])
    jac = np.empty((6, model.nv))
    for _ in range(150):
        mj.mj_fwdPosition(model, scratch)
        current = Rotation.from_matrix(scratch.site_xmat[site].reshape(3, 3))
        error = np.r_[position - scratch.site_xpos[site], (orientation * current.inv()).as_rotvec()]
        if np.linalg.norm(error) < 1e-5:
            return scratch.qpos[q].copy()
        mj.mj_jacSite(model, scratch, jac[:3], jac[3:], site)
        arm = jac[:, dof]
        delta = arm.T @ np.linalg.solve(arm @ arm.T + .02**2 * np.eye(6), error)
        delta /= max(1., np.max(np.abs(delta)) / .15)
        scratch.qpos[q] = np.clip(scratch.qpos[q] + delta, *bounds.T)
    raise PhysicalFailure(f"G2 IK cannot reach {position} within joint limits")


@register_robot("linkerhand_o6_arm")
@register_robot("g2_o6")
@register_robot("g2crsb_o6_v2")
class G2O6Adapter(RobotAdapter):
    workspace = {"region_xy": [[.2, .7], [-.3, .3]]}
    capabilities = ("manipulation", "dexterous_o6")
    closing_sign = 1

    @classmethod
    def initialize(cls, model, data):
        """Hold only the arm axes, leaving the hand and other assemblies untouched."""
        for servo in np.flatnonzero(model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT):
            joint = model.actuator_trnid[servo, 0]
            name = model.joint(joint).name
            if ("arm_r_joint" in name or "arm_l_joint" in name
                    or model.actuator(servo).name.startswith("carrier_")):
                data.ctrl[servo] = data.qpos[model.jnt_qposadr[joint]]
        mj.mj_forward(model, data)

    def __init__(self, model, data, on_step):
        self.model, self.data, self.on_step = model, data, on_step
        self.camera_names = tuple(model.camera(i).name for i in range(model.ncam))
        self.carrier = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "carrier") >= 0
        if not self.carrier:
            self.workspace = {"reference": "mobile_base"}
        self.arms, self.fingers, self.offsets, self.pregrasp = {}, {}, {}, {}
        names = [model.body(i).name for i in range(model.nbody)]
        for hand in ("right", "left"):
            side = hand[0]
            if f"{side}h_hand_base_link" not in names:
                continue
            servos = {model.joint(j).name: i for i, (j, _) in enumerate(model.actuator_trnid)
                      if model.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT}
            self.fingers[hand] = [servos[n] for n in o6_actuator_names(side)]
            self.offsets[hand] = np.asarray(O6_TCP_IN_BASE_POS)
            if self.carrier:
                arm = [model.actuator("carrier_" + n).id for n in AXES]
            else:
                arm = [i for name, i in servos.items() if f"arm_{side}_joint" in name]
                if len(arm) != 7:
                    raise ValidationError(f"Expected seven G2 {hand} arm position servos")
            self.arms[hand] = arm
        self.thumb_bodies = tuple(n for n in names if n[2:].startswith("_thumb_"))
        self.opposing_bodies = tuple(n for n in names if n[2:].startswith(
            ("_index_", "_middle_", "_ring_", "_pinky_")))
        self.finger_bodies = self.thumb_bodies + self.opposing_bodies
        self.initialize(model, data)

    @classmethod
    def open_recording(cls, dataset, actions, states, fps):
        from cell_cycle.route_b import StationRecording

        return StationRecording(dataset, actions, states, fps)

    @property
    def arm_actuators(self):
        return self.arms["right"]

    @property
    def gripper_actuators(self):
        return self.fingers["right"]

    def _base(self, hand, data=None):
        if hand not in self.arms:
            raise ValidationError(f"No {hand} O6 hand on this robot")
        return (data if data is not None else self.data).body(f"{hand[0]}h_hand_base_link")

    def palm_pose(self, hand="right", data=None):
        base = self._base(hand, data)
        return base.xpos + _orientation(base).apply(self.offsets[hand]), base.xquat.copy()

    @property
    def tcp_position(self):
        return self.palm_pose()[0]

    def observe(self, sample):
        pos, quat = self.palm_pose(data=sample)
        joints = self.model.actuator_trnid[self.gripper_actuators, 0]
        return {"tcp": pos.tolist(), "ee_quat": quat.tolist(),
                "finger_opening": sample.qpos[self.model.jnt_qposadr[joints]].tolist()}

    def contacts(self):
        for i, contact in enumerate(self.data.contact):
            bodies = tuple(self.model.body(self.model.geom_bodyid[g]).name for g in contact.geom)
            yield i, contact, (), bodies

    def _step(self):
        mj.mj_step(self.model, self.data)
        self.on_step()

    def wait(self, seconds):
        if not np.isfinite(seconds) or seconds < 0:
            raise ValidationError("Expected nonnegative wait")
        for _ in range(round(seconds/self.model.opt.timestep)):
            self._step()

    def _servo(self, ids, goal, duration):
        start = self.data.ctrl[ids]
        if (not np.isfinite(duration) or duration <= 0 or np.shape(goal) != start.shape
                or not np.isfinite(goal).all()):
            raise ValidationError("Expected finite joint targets and positive duration")
        n = max(1, round(duration/self.model.opt.timestep))
        for i in range(1, n+1):
            t = i/n
            self.data.ctrl[ids] = start + (goal-start) * (t**3 * (10 - 15*t + 6*t*t))
            self._step()

    def ik(self, pos, quat=None, hand="right"):
        base = self._base(hand)
        rot = _orientation(base) if quat is None else Rotation.from_quat(quat, scalar_first=True)
        origin = np.asarray(pos) - rot.apply(self.offsets[hand])
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValidationError("Expected a finite xyz tool position")
        if self.carrier:
            mount = Rotation.from_quat(self.model.body(base.id).quat, scalar_first=True)
            wrist = rot * mount.inv()
            return np.r_[origin - self.model.body("carrier").pos, wrist.as_euler("ZYX")]
        site = self.model.site(f"tcp_{hand[0]}").id
        local_site = _orientation(base).inv().apply(self.data.site_xpos[site] - base.xpos)
        ids = self.model.actuator_trnid[self.arms[hand], 0]
        return _arm_ik(self.model, self.data, site, ids, origin + rot.apply(local_site), rot)

    def move_joints(self, joints, duration=.7, hand="right"):
        self._servo(self.arms[hand], np.asarray(joints), duration)

    def move_palm(self, pos, quat=None, hand="right", duration=.7):
        self.move_joints(self.ik(pos, quat, hand), duration, hand)
        self.wait(.08)

    move_ee = move_palm

    def set_hand_profile(self, profile, closure, hand="right", duration=.3):
        if profile not in O6_PROFILES or not 0 <= closure <= 1:
            raise ValidationError("Invalid O6 hand profile or closure")
        targets = o6_grip_targets(closure, hand[0], profile)
        self._servo(self.fingers[hand], np.array(list(targets.values())), duration)

    def _pad(self, hand, digit):
        # Private G2 captures may omit geom names. Identify the collision mesh
        # from its distal body in that case.
        name = o6_pad_geom_names(hand[0])[int(digit == "index")]
        g = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, name)
        if g >= 0:
            return g
        body = self.model.body(f"{hand[0]}h_{digit}_distal")
        ids = np.flatnonzero((self.model.geom_bodyid == body.id) &
                             (self.model.geom_type == mj.mjtGeom.mjGEOM_MESH) &
                             (self.model.geom_contype | self.model.geom_conaffinity))
        if len(ids) != 1:
            raise ValidationError(f"Expected one {hand} {digit} collision mesh")
        return int(ids[0])

    def _fit_pinch(self, width, hand, thumb_yaw=1.1, thumb_pitch=.30):
        """Solve the true convex mesh gap at the required aperture on a scratch hand."""
        model, scratch = self.model, copy(self.data)
        pads = [self._pad(hand, digit) for digit in ("thumb", "index")]
        points = np.empty(6)
        targets = o6_grip_targets(1., hand[0], "well_pinch_tucked")
        yaw, thumb, index, middle, *_ = targets
        targets.update({yaw: thumb_yaw, thumb: thumb_pitch, middle: 1.45})

        def gap(angle):
            targets[index] = angle
            for name, value in o6_coupled_qpos(targets, hand[0]).items():
                scratch.joint(name).qpos[0] = value
            mj.mj_fwdPosition(model, scratch)
            return mj.mj_geomDistance(model, scratch, *pads, .2, points) - width

        if gap(.05) < 0 or gap(1.05) > 0:
            raise ValidationError(f"Object width {width:g} m outside O6 pinch range")
        gap(brentq(gap, .05, 1.05))
        base = self._base(hand, scratch)
        midpoint = points.reshape(2, 3).mean(axis=0)
        self.offsets[hand] = _orientation(base).inv().apply(midpoint - base.xpos)
        return np.array(list(targets.values()))

    def _approach_tweezers(self, point, orientation, opened, hand):
        quat = orientation.as_quat(scalar_first=True)
        self.pregrasp[hand] = opened
        self._servo(self.fingers[hand], opened, .5)
        self.move_palm(point + [0, 0, .05], quat, hand, .66)
        self.move_palm(point, quat, hand, .5)

    def _squeeze(self, delta, hand):
        # Keep the wrist and three folded fingers fixed while loading the spring.
        target = self.pregrasp[hand] + [0, delta, delta, 0, 0, 0]
        self._servo(self.fingers[hand], target, .36)
        self.wait(.08)

    def grasp_wafer_tweezers(self, heel, axis, hand="right"):
        """Pinch 18 mm down the upright shank, leaving the spring partly open."""
        nominal = self._fit_pinch(.0065, hand)
        # Align the mesh contact normal with the line between the open tips.
        yaw = np.arctan2(axis[1], axis[0]) - .15
        orientation = Rotation.from_euler("z", yaw) * Rotation.from_quat(MOUNT, scalar_first=True)
        opened = nominal - [0, .045, .045, 0, 0, 0]
        self._approach_tweezers(heel - [0, 0, .018], orientation, opened, hand)
        self.squeeze_wafer_tweezers(None, hand)

    def squeeze_wafer_tweezers(self, diameter, hand="right"):
        # Return to the nominal grip to release only the disc. A 16 mm disc
        # takes 5 mrad more flexion, with ~0.46 m/rad travel at the two tips.
        delta = .045
        if diameter is not None:
            delta += .005 + (.016 - diameter) / .46
        self._squeeze(delta, hand)

    def grasp_tweezers(self, handle, tool_rotation, hand="right"):
        """Oppose the two blades near their heel with clearance for a flat bench."""
        nominal = self._fit_pinch(.0036, hand, thumb_yaw=1.075, thumb_pitch=.35)
        # Hand-to-tool rotation calibrated on the official distal convex hulls.
        mount = Rotation.from_matrix([[-.481, .004, .877], [-.26, .954, -.147],
                                      [-.837, -.299, -.458]])
        orientation = tool_rotation * Rotation.from_euler("z", -np.pi/2) * mount
        point = handle + tool_rotation.apply([.0076, 0, .0006])
        opened = nominal - [0, .04, .04, 0, 0, 0]
        self._approach_tweezers(point, orientation, opened, hand)
        self.squeeze_tweezers(.6, hand)

    def squeeze_tweezers(self, closure, hand="right"):
        self._squeeze(.04 + .01*closure, hand)

    def pinch_object(self, object_name, hand="right"):
        body = self._base(hand)
        obj = self.data.body(object_name)
        ids = np.flatnonzero((self.model.geom_bodyid == obj.id) &
                             (self.model.geom_contype | self.model.geom_conaffinity))
        bounds = self.model.geom_aabb[ids]
        rot = self.data.geom_xmat[ids].reshape(-1, 3, 3)
        extent = np.abs(rot[:, 0, :]) * bounds[:, 3:]
        width = 2 * extent.sum(axis=1).max()
        closed = self._fit_pinch(width, hand)
        opened = closed - [0, .055, .07, 0, 0, 0]
        self.pregrasp[hand] = opened
        # Calibrated horizontal pinch, reflected about the hand's sagittal plane on the left.
        quat = self.model.body(body.id).quat if self.carrier else np.asarray(MOUNT)
        if hand == "left":
            quat = quat * [1, -1, 1, -1]
        point = obj.xpos.copy()
        self._servo(self.fingers[hand], opened, .54)
        self.move_palm(point + [0, 0, .05], quat, hand, .64)
        self.move_palm(point, quat, hand, .46)
        self._servo(self.fingers[hand], closed + [0, .003, .003, 0, 0, 0], .36)
        self.wait(.1)
        if not o6_thumb_and_opposing_contacts(self, object_name, hand[0]):
            raise PhysicalFailure(f"O6 pinch on {object_name} lacks bilateral load above 0.05 N")

    close_gripper = pinch_object

    def release_hand(self, hand="right"):
        if hand in self.pregrasp:
            self._servo(self.fingers[hand], self.pregrasp.pop(hand), .08)
        else:
            self.set_hand_profile("open", 0, hand)

    open_gripper = release_hand

    def _touch_control(self, name, hand, kind, sign=0):
        """Aim the extended index at the exposed face of a passive control."""
        m, d = self.model, self.data
        body = m.body(name)
        joints = np.flatnonzero((m.jnt_bodyid == body.id) & (m.jnt_type == kind))
        if len(joints) != 1:
            raise ValidationError(f"{name} needs one matching passive joint")
        j = int(joints[0])
        axis = d.xaxis[j].copy()
        center = d.xanchor[j].copy()
        # Approach in the positive direction of an inward slide. On a valve,
        # the vector from the panel to its hub determines the exposed side.
        parent = d.xpos[m.body_parentid[body.id]]
        if (center - parent) @ axis > 0:
            axis *= -1
        up = np.eye(3)[2 if abs(axis[2]) < .9 else 1]
        x = np.cross(axis, up)
        x /= np.linalg.norm(x)
        radial = np.cross(x, axis)
        quat = Rotation.from_matrix(np.column_stack([x, -radial, axis])).as_quat(scalar_first=True)
        geoms = np.flatnonzero((m.geom_bodyid == body.id) & (m.geom_contype | m.geom_conaffinity))
        if not len(geoms):
            raise ValidationError(f"{name} has no contact surface")
        half = m.geom_aabb[geoms, 3:]
        projected = np.abs(axis @ d.geom_xmat[geoms].reshape(-1, 3, 3))
        extent = (projected * half).sum(axis=1)
        capsules = m.geom_type[geoms] == mj.mjtGeom.mjGEOM_CAPSULE
        sizes = m.geom_size[geoms[capsules]]
        extent[capsules] = sizes[:, 0] + sizes[:, 1] * projected[capsules, 2]
        front = np.min((d.geom_xpos[geoms]-center) @ axis - extent)
        radius = np.median(half[0])
        grasp = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, name + "_grasp")
        spoked = bool(sign and grasp >= 0 and capsules.any())
        if spoked:
            # Enter the space between spokes, then bear on the flank of one.
            spoke = d.site_xpos[grasp] - center
            offset = .76 * (spoke - axis * (spoke @ axis))
            radial = Rotation.from_rotvec(-sign * axis * np.pi/4).apply(offset)
        else:
            radial *= .58*radius

        # Clear the housing before lowering the hand in front of the panel.
        tcp = self.palm_pose(hand)[0]
        self.move_palm(center - .29*axis + up*max(.18, (tcp-center) @ up), hand=hand)
        pose = o6_grip_targets(1., hand[0], "poke_index")
        pose[f"{hand[0]}h_thumb_cmc_pitch"] = .25  # clear the folded middle finger
        self._servo(self.fingers[hand], np.array(list(pose.values())), .4)
        self.move_palm(center - .14*axis + .12*up, quat, hand)
        # Calibrate the index-tip TCP from the actual distal collision mesh.
        g = self._pad(hand, "index")
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        verts = m.mesh_vert[start:start + m.mesh_vertnum[mesh]]
        rot = d.geom_xmat[g].reshape(3, 3)
        tip = d.geom_xpos[g] + rot @ verts[np.argmax(verts @ (rot.T @ axis))]
        base = self._base(hand)
        self.offsets[hand] = _orientation(base).inv().apply(tip - base.xpos)
        face = center + axis*front
        if kind == mj.mjtJoint.mjJNT_SLIDE:
            radial *= 0
        depth = .0015 if np.any((m.jnt_bodyid == body.id) &
                               (m.jnt_type == mj.mjtJoint.mjJNT_SLIDE)) else .00045
        if spoked:
            depth = 2 * sizes[0, 0]
        self.move_palm(face + radial - .035*axis, quat, hand, .56)
        self.move_palm(face + radial + depth*axis, quat, hand, .4)
        return j, face + depth*axis, axis, radial, quat, spoked

    def twist_target(self, target_name, direction="ccw", turns=1, hand="right"):
        if direction not in ("cw", "ccw") or not np.isfinite(turns) or turns <= 0:
            raise ValidationError("Expected a positive number of cw or ccw turns")
        # Looking at the panel, a counterclockwise rotation is about the outward normal.
        sign = -1 if direction == "ccw" else 1
        j, center, axis, radial, quat, spoked = self._touch_control(
            target_name, hand, mj.mjtJoint.mjJNT_HINGE, sign)
        angle = 2*np.pi*turns
        start = self.data.joint(j).qpos[0]
        sense = sign * np.sign(axis @ self.data.xaxis[j])
        if self.model.jnt_limited[j]:
            limit = self.model.jnt_range[j, int(sense > 0)]
            angle = min(angle, abs(limit-start))
        # Follow the dial in small arcs. Feedback compensates for fingertip slip.
        step = .04 if spoked else .08
        for i in range(1, int(2*angle/step)+3):
            if sense*(self.data.joint(j).qpos[0]-start) >= angle - min(.09, angle*.1):
                break
            point = center + Rotation.from_rotvec(axis*sign*step*i).apply(radial)
            self.move_joints(self.ik(point, quat, hand), .02, hand)
        self.move_palm(self.palm_pose(hand)[0] - .06*axis, quat, hand, .32)

    def press_target(self, target_name, hand="right"):
        _, center, axis, _, quat, _ = self._touch_control(target_name, hand, mj.mjtJoint.mjJNT_SLIDE)
        self.wait(.16)
        self.move_palm(center - .06*axis, quat, hand, .32)
