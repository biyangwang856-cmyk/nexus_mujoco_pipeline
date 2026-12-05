"""Contact-triggered, force-limited vacuum used by the laboratory tools."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from controller import StageFailure, orientation


TOOL = "gripper_r_support_link_suction"
SITE = "press_suction_site"
PAD = "press_suction_pad"
LIMITS = {"sample_tube": (2.0, .006), "pipette": (2.8, .012), "cleaning_part": (.8, .003)}


class VacuumPlant:
    def setup_vacuum(self):
        self.suction = None
        self.suction_request = None
        self.suction_seals = []
        self.suction_breaks = []
        self.grasped = set()

    def contact_load(self, body, geom):
        wrench = np.zeros(6)
        load = 0.
        for index, con, names, bodies in self.contacts():
            if con.efc_address >= 0 and body in bodies and geom in names:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                load += float(wrench[0])
        return load

    def start_suction(self, name):
        load = self.contact_load(name, PAD)
        if load <= 0.:
            raise StageFailure(f"Vacuum cup did not touch {name}")
        tool, part = self.site(SITE), self.body(name)
        frame = tool.xmat.reshape(3, 3)
        self.suction = name, frame.T @ (part.xpos-tool.xpos), frame.T @ part.xmat.reshape(3, 3)
        self.suction_seals.append({"part": name, "time_s": float(self.data.time), "load_n": load})
        self.grasped.add(name)
        self.events.append(f"vacuum_on:{name}")

    def stop_suction(self):
        if self.suction is not None:
            name = self.suction[0]
            self.events.append(f"vacuum_off:{name}")
            self.data.xfrc_applied[self.model.body(name).id] = 0
            self.data.xfrc_applied[self.model.body(TOOL).id] = 0
        self.suction = None

    def update_vacuum_tool(self):
        if self.suction_request is not None and self.contact_load(self.suction_request, PAD) > .00015:
            self.start_suction(self.suction_request)
            self.suction_request = None
        if self.suction is None:
            return
        name, offset, reference = self.suction
        tool, part = self.site(SITE), self.body(name)
        frame = tool.xmat.reshape(3, 3)
        target = tool.xpos + frame @ offset
        position_error = target - part.xpos
        angle_error = Rotation.from_matrix(frame @ reference @ part.xmat.reshape(3, 3).T).as_rotvec()
        if np.linalg.norm(position_error) > .015 or np.linalg.norm(angle_error) > .65:
            self.suction_breaks.append({"part":name, "time_s":float(self.data.time),
                                        "translation_m":float(np.linalg.norm(position_error)),
                                        "angle_rad":float(np.linalg.norm(angle_error))})
            self.stop_suction()
            self.events.append(f"vacuum_dropped:{name}")
            return
        part_speed = np.zeros(6)
        tool_speed = np.zeros(6)
        body_frame = mujoco.mjtObj.mjOBJ_XBODY
        long_payload = name in {"pipette", "sample_tube"}
        if long_payload:
            # Control at the payload's center of mass. Damping each
            # principal axis by its own inertia avoids unstable roll impulses.
            target = target + frame @ reference @ self.model.body_ipos[part.id]
            position_error = target - self.data.xipos[part.id]
            body_frame = mujoco.mjtObj.mjOBJ_BODY
        mujoco.mj_objectVelocity(self.model, self.data, body_frame, part.id, part_speed, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, tool.id, tool_speed, 0)
        velocity = tool_speed[3:] + np.cross(tool_speed[:3], target-tool.xpos)
        mass = self.model.body_mass[part.id]
        inertia = self.model.body_inertia[part.id].mean()*np.eye(3)
        if long_payload:
            axes = self.data.ximat[part.id].reshape(3,3)
            inertia = (axes*self.model.body_inertia[part.id]) @ axes.T
        force_cap, torque_cap = LIMITS.get(name, (.28, .001))
        force = np.clip(mass*(150.**2*position_error + 270.*(velocity-part_speed[3:])-self.model.opt.gravity),
                        -force_cap, force_cap)
        torque = np.clip(inertia@(130.**2*angle_error + 220.*(tool_speed[:3]-part_speed[:3])),
                         -torque_cap, torque_cap)
        self.data.xfrc_applied[part.id] = np.concatenate((force, torque))
        holder = self.model.body(TOOL).id
        reaction_torque = -torque
        if long_payload:
            reaction_torque -= np.cross(self.data.xipos[part.id]-self.data.xipos[holder],force)
        self.data.xfrc_applied[holder] = np.concatenate((-force, reaction_torque))


def vacuum_grasp(controller, name, surface, axis, preferred_jaw=None, departure=None):
    plant = controller.plant
    controller.tick(plant.grip(.66, controller.side), repeat=12)
    choices = ((0.,1.,0.),(1.,1.,0.),(-1.,1.,0.),(1.,0.,0.),(1.,-1.,0.),(0.,0.,1.))
    if preferred_jaw is not None:
        choices = (preferred_jaw, *choices)
    for jaw in choices:
        if np.linalg.norm(np.cross(axis,jaw)) < .12:
            continue
        frame = orientation(-axis, jaw)
        if departure is not None:
            exit_pose = surface + axis*.074 + departure
            if not any(controller.passage_ok(q,q,(name,)) is None
                       for q,_ in controller.ik(exit_pose,frame,controller.curr_q(),7)):
                continue
        approach = surface + axis*.095
        try:
            try:
                controller.along(approach, frame, direct=True, position_tolerance=.010)
            except StageFailure:
                controller.plan_free_tool(approach, frame, ())
            plant.suction_request = name
            for depth in (.076,.074,.072,.0705,.069,.0675,.066):
                gentle_regrasp = preferred_jaw is not None
                should_stop = (lambda: plant.suction is not None) if gentle_regrasp else None
                controller.along(surface+axis*depth, frame, allowed=(name,), distance_step=.004,
                                 position_tolerance=.004, max_joint_step=.004 if gentle_regrasp else .018,
                                 stop_when=should_stop)
                if plant.suction is not None and plant.suction[0] == name:
                    controller.hold_transform(name)
                    controller.tick(repeat=5)
                    if plant.suction is not None:
                        return
                    controller.held.pop(controller.side, None)
                    break
        except StageFailure as exc:
            controller.events.append({"phase": controller.stage, "suction_candidate_rejected": str(exc)})
            plant.stop_suction()
            controller.held.pop(controller.side, None)
        finally:
            plant.suction_request = None
    raise StageFailure(f"No physical suction cup contact with {name}")
