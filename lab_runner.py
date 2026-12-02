"""Contact-driven battery lab primitives on the existing G2 MuJoCo controller."""

from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from component_probe import HOME
from controller import StageFailure, orientation
from finemanip_control import ManipulationController, ManipulationPlant
from grasp_helpers import close_until_contact
from lab_scene import CLEANER_HANDOFF, FLOOR
from motion_planner import _plan_birrt
from push_candidates import finger_vertices

OBJECTS = {"ultrasonic_clean": ["cleaning_part"], "xs205_weigh": ["weighing_part"],
           "pipette_transfer": ["pipette", "pipette_tip"]}
UP = np.array([0., 0., 1.])


class LabPlant(ManipulationPlant):
    def __init__(self, scene, goal, plan):
        self.goal = goal
        self.load_scene(scene)
        self.objects = OBJECTS[goal]
        self.geometry = {"task": goal, "table_z": FLOOR}
        self.object_geoms = {name: np.where((self.model.geom_bodyid == self.model.body(name).id)
                                            & (self.model.geom_contype != 0))[0] for name in self.objects}
        self.cleaner = None
        self.events = []
        self.source_ul, self.tip_ul, self.target_ul = 1000., 0., 0.
        self.timer = plan.get("timer_minutes", 1)
        self.load_kg = None
        self.reset(HOME)
        if goal in {"ultrasonic_clean", "xs205_weigh"}:
            asset_code = next(parent / "assets" / "battery-lab" for parent in Path(scene).resolve().parents
                              if (parent / "assets" / "battery-lab").is_dir())
            sys.path.insert(0, str(asset_code))
            try:
                if goal == "ultrasonic_clean":
                    from cleaner.device import CleanerDevice

                    self.cleaner = CleanerDevice(self.model, self.data)
                    self.cleaner.controller.minutes = self.timer + 1
                    self.cleaner.controller.remaining = (self.timer + 1) * 60.
                else:
                    from balance import pan_load_kg

                    self.load_kg = pan_load_kg
            finally:
                sys.path.remove(str(asset_code))

    def step(self, targets=None, ticks=10):
        if self.cleaner is None:
            return super().step(targets, ticks)
        if targets:
            for name, value in targets.items():
                i = self.names[name]
                self.data.ctrl[i] = np.clip(value, *self.model.actuator_ctrlrange[i])
        for _ in range(ticks):
            mujoco.mj_step(self.model, self.data)
            self.events.extend(self.cleaner.after_step())
        mujoco.mj_forward(self.model, self.data)

    def contact_between(self, one, other, *, geoms=False):
        return any(c.efc_address >= 0 and {one, other} <= set(names if geoms else bodies)
                   for _, c, names, bodies in self.contacts())

    def force_on(self, body):
        force = np.zeros(6)
        total = 0.
        for i, contact, _, bodies in self.contacts():
            if body in bodies and any(name.startswith("gripper_") for name in bodies) and contact.efc_address >= 0:
                mujoco.mj_contactForce(self.model, self.data, i, force)
                total += force[0]
        return float(total)

    def tip_fit(self):
        p = self.site("pipette_nozzle_site")
        t = self.body("pipette_tip")
        axis = p.xmat.reshape(3, 3)[:, 2]
        d = t.xpos - p.xpos
        radial = np.linalg.norm(d - (axis @ d) * axis)
        contact = self.contact_between("pipette_shaft", "pipette_tip")
        return {"axial_m": float(axis @ d), "radial_m": float(radial), "contact": contact,
                "fitted": bool(radial < .0028 and -.007 < axis @ d < .009 and contact)}

    def physiology(self):
        if self.goal == "ultrasonic_clean":
            return {"cleaner": self.cleaner.state(), "panel_events": list(self.events),
                    "dial_hand_force_n": self.force_on("uc_cap_right")}
        if self.goal == "xs205_weigh":
            return {"door_m": self.q("balance_right_door_slide"), "door_hand_force_n": self.force_on("balance_right_door"),
                    "pan_g": self.load_kg(self.model, self.data) * 1000.,
                    "sample_on_pan": self.contact_between("uc_block_core", "balance_pan", geoms=True)}
        p = self.site("pipette_tip_site").xpos.copy()
        source = self.data.geom("water_source_liquid").xpos
        target = self.site("transfer_target_port").xpos
        return {"tip_fit": self.tip_fit(), "tip_xyz": p.tolist(), "plunger_m": self.q("pipette_plunger_slide"),
                "plunger_hand_force_n": self.force_on("pipette_plunger"), "water_source_ul": self.source_ul,
                "tip_ul": self.tip_ul, "target_ul": self.target_ul,
                "source_immersed": bool(np.linalg.norm(p[:2] - source[:2]) < .018 and source[2]-.025 < p[2] < source[2]),
                "over_target": bool(np.linalg.norm(p[:2] - target[:2]) < .018 and .015 < p[2]-FLOOR < .071)}

    def physics_row(self):
        poses = {name: [p.tolist(), rotation.tolist()] for name in self.objects
                 for p, rotation in [self.pose(name)]}
        contact_pairs = [[list(names), list(bodies)] for _, c, names, bodies in self.contacts()
                         if c.efc_address >= 0 and set(bodies).intersection(self.objects)]
        grips = {name: {side: self.loaded_grip(name, side) for side in "rl"} for name in self.objects}
        return {"t": float(self.data.time), "poses": poses, "contact_pairs": contact_pairs, "grips": grips,
                **self.physiology()}

    def render_state(self, row):
        if self.goal != "pipette_transfer":
            return
        index = self.model.geom("transfer_target_liquid").id
        self.model.geom_rgba[index, 3] = 0.55 if row["target_ul"] > 0 else 0.


class LabSkills(ManipulationController):
    def __init__(self, plant, seed):
        super().__init__(plant, seed)
        self.initial = None
        self.basket_grasp = None

    def grasp_options(self, name):
        center, rot = self.plant.pose(name)
        if name == "pipette":
            center = self.plant.site("pipette_grasp_site").xpos.copy()
        jaw = rot[:, 0]
        in_basket = name == "cleaning_part" and self.plant.contact_between(name,"uc_basket")
        if in_basket:
            center = center + UP*.004
        directions = (jaw,-jaw,np.cross(UP,jaw),-np.cross(UP,jaw))
        frames = [(direction,-UP) for direction in directions]
        if in_basket:
            frames = [(direction,normalized(approach)) for approach in
                      ([.78,.12,-.62],[.93,.08,-.36],[.50,.1,-.85], [0.,0.,-1.],[.75,-.3,-.58])
                      for direction in (*directions,np.array([0.,1.,0.]))]
        for direction, approach in frames:
            if np.linalg.norm(np.cross(direction,approach)) < .2:
                continue
            tool = orientation(approach,direction)
            extension = .055 if name == "weighing_part" else 0.
            for base_offset in (.041, .037, .045, .032, .050, .028):
                offset = base_offset + extension
                target = center - offset * approach
                for q, _ in self.ik(target, tool, self.curr_q(), 4):
                    scratch = self.plant.scratch
                    scratch.qpos[:] = self.data.qpos
                    scratch.qpos[list(self.nodes.values())] = q
                    for amount in (.3, .4, .5, .6, .7, .8, .9, 1.):
                        for joint, value in self.plant.grip(amount, self.side).items():
                            scratch.joint(joint).qpos[0] = value
                        mujoco.mj_forward(self.model, scratch)
                        if self.forbidden(scratch, (name,)):
                            break
                        gaps = self.finger_distances(name, scratch)
                        if max(gaps) <= .0016 and min(gaps) > -.0055:
                            yield target, tool, amount, gaps
                            break
                    break

    def pad_name(self, index):
        if self.plant.goal == "xs205_weigh" and self.side == "r":
            return f"lab_extension_{index}"
        return f"pad_gripper_{self.side}_support_link{index}"

    def finger_distances(self, target, data):
        return [min(mujoco.mj_geomDistance(self.model,data,self.model.geom(self.pad_name(i)).id,int(geom),.2,None)
                    for geom in self.plant.object_geoms[target]) for i in (1,2)]

    def retract_lab(self):
        position, rotation = self.tcp()
        try:
            self.along(position + UP * .065, rotation)
        except StageFailure:
            self.along(position + np.array([-.040, -.060, .025]), rotation)
        self.park_right_arm()

    def grasp(self, name):
        in_basket = name == "cleaning_part" and self.plant.contact_between(name,"uc_basket")
        approach_distance = .048 if in_basket else .075
        if in_basket:
            self.tick(self.plant.grip(0.,self.side),repeat=16)
        if in_basket and self.basket_grasp is not None:
            old_object, old_tool, rotation, entry_joints, release_joints = self.basket_grasp
            center, _ = self.plant.pose(name)
            target = old_tool + (center - old_object)
            try:
                self.transfer_joints(entry_joints, (name,))
                self.along(target,rotation,allowed=(name,),distance_step=.008,position_tolerance=.006)
                self.close_grasp(name)
                return
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"recorded_basket_approach_rejected":str(exc)})
                self.tick(self.plant.grip(0.,self.side),repeat=10)
            for height in (.014,.022,.035):
                try:
                    prep = target + UP*height
                    self.plan_free_tool(prep,rotation,(name,),seed=release_joints)
                    try:
                        self.along(target,rotation,allowed=(name,),distance_step=.008,position_tolerance=.006)
                    except StageFailure:
                        self.plan_free_tool(target,rotation,(name,),seed=release_joints)
                    self.close_grasp(name)
                    return
                except StageFailure as exc:
                    self.events.append({"phase":self.stage,"reverse_basket_grasp_rejected":str(exc)})
                    self.tick(self.plant.grip(0.,self.side),repeat=10)
        for point, rotation, _, _ in self.grasp_options(name):
            try:
                approach = rotation[:,2]
                self.along(point-approach*approach_distance, rotation, direct=True)
                self.along(point, rotation, allowed=(name,), distance_step=.014, position_tolerance=.005)
                self.close_grasp(name)
                return
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"grasp_candidate_rejected":str(exc)})
                self.tick(self.plant.grip(0.,self.side),repeat=10)
        raise StageFailure(f"No contact grasp for {name}")

    def close_grasp(self,name):
        close_until_contact(lambda amount: self.tick(self.plant.grip(amount,self.side),repeat=4),
            self.grip_fraction,0.,1.,1.,n_steps=28,settle_s=0,stall_steps=5,hold_extra_frac=.23 if name=="cleaning_part" else .15,
            read_force_fn=lambda:float(self.plant.loaded_grip(name,self.side)),force_threshold=.5)
        self.tick(repeat=15)
        if not self.plant.loaded_grip(name,self.side):
            raise StageFailure(f"Object {name} did not sustain two-finger contact")
        self.hold_transform(name)

    def lift(self, name):
        if name != "cleaning_part" or self.basket_grasp is None:
            return super().lift(name)
        origin, _ = self.plant.pose(name)
        goal = origin.copy()
        goal[2] = self.plant.site("uc_loading_site").xpos[2] + .020
        self.track_workpiece(name,goal,("uc_basket",))
        if self.plant.contact_between(name,"uc_basket") or self.plant.pose(name)[0][2]-origin[2] < .025:
            raise StageFailure("Cleaning workpiece did not clear the basket under measured grip")

    def item_pose(self, name, center, rotation, *, allow=(), fine=False, tolerance=None):
        _, offset, relative = self.held[self.side]
        tool_rot = rotation @ relative.T
        self.precision = fine
        try:
            goal = center - tool_rot @ offset
            allowed = (name, *allow)
            try:
                self.along(goal, tool_rot, allowed=allowed, distance_step=.012 if fine else .023,
                           position_tolerance=tolerance if tolerance is not None else (.004 if fine else .010))
            except StageFailure:
                if fine:
                    raise
                self.plan_free_tool(goal, tool_rot, allowed)
        finally:
            self.precision = False

    def transfer_joints(self, candidate, allowed):
        start = self.curr_q()
        collision = self.passage_ok(candidate, candidate, allowed)
        if collision is not None:
            raise StageFailure(f"Joint target would collide: {collision}")
        if self.passage_ok(start, candidate, allowed) is None:
            path = [candidate]
        else:
            solution = _plan_birrt(start,candidate,self.low,self.high,.28,
                                   lambda a,b:self.passage_ok(a,b,allowed) is None,3000,2000,29)
            if not solution["solved"]:
                raise StageFailure("Joint route to the reachable target is obstructed")
            path = solution["waypoints"][1:]
        self.control_joint_path(path)

    def plan_free_tool(self, goal, rotation, allowed, *, seed=None):
        start = self.curr_q() if seed is None else seed
        for candidate, _ in self.ik(goal, rotation, start, 22):
            try:
                self.transfer_joints(candidate,allowed)
            except StageFailure:
                continue
            if np.linalg.norm(self.tcp()[0]-goal)<.013:
                return
        raise StageFailure(f"No collision-free joint transfer to {goal.round(4).tolist()}")

    def place_lab(self, name, target):
        current, rotation = self.plant.pose(name)
        if target == "basket":
            site = self.data.geom("cleaner_sample_insert")
            position = site.xpos.copy() + UP*.022
            high = position.copy()
            high[2] = self.plant.site("uc_loading_site").xpos[2] + .021
            self.track_workpiece(name, np.array([*current[:2],high[2]]), ())
            self.track_workpiece(name, high, ())
            entry_joints = self.curr_q().copy()
            self.track_workpiece(name, position, ("uc_basket",))
            self.basket_grasp = self.plant.pose(name)[0], *self.tcp(), entry_joints, self.curr_q().copy()
            self.release()
            if not self.plant.contact_between(name,"uc_basket"):
                raise StageFailure("Workpiece did not settle on the basket insert after release")
            return
        elif target == "handoff":
            self.handoff(name,current)
            return
        elif target == "pan":
            position = self.plant.site("balance_pan_site").xpos.copy() + UP * .029
            fixture = self.plant.data.xmat[self.model.body("balance").id].reshape(3,3)
            side = fixture[:, 0]
            position -= fixture[:,1] * .019
            outside = position + side * .165
            relative = self.held[self.side][2]
            entry = normalized(-side-UP*.25)
            directions = (np.cross(side, UP), UP, -np.cross(side, UP), -UP)
            for jaw in directions:
                tool = orientation(entry,jaw)
                rotation = tool @ relative
                try:
                    self.item_pose(name, outside, rotation)
                    self.item_pose(name, position, rotation, allow=("balance",))
                    break
                except StageFailure as exc:
                    if not self.plant.loaded_grip(name, self.side):
                        raise
                    self.events.append({"phase":self.stage,"pan_entry_rejected":str(exc)})
            else:
                raise StageFailure("No reachable collision-free side entry to the XS205 pan")
            self.release()
            self.along(self.tcp()[0] + side * .158, self.tcp()[1], allowed=("balance",))
            return
        else:
            pos, resting = self.initial["pipette"]
            # The installed tip extends below the original unloaded parking pose.
            target = np.array([.47, -.39, FLOOR + .025])
            self.item_pose(name, target + UP * .075, resting)
            self.item_pose(name, target, resting)
        self.release()

    def handoff(self,name,current):
        gate = self.initial[name][0].copy()
        gate[2] = max(current[2],self.plant.site("uc_loading_site").xpos[2]+.019)
        self.track_workpiece(name,gate,())
        try:
            self.track_workpiece(name,np.array([*gate[:2],FLOOR+.022]),())
        except StageFailure as exc:
            if self.plant.loaded_grip(name,self.side):
                raise
            self.events.append({"phase":self.stage,"staging_regrasp_reason":str(exc)})
        self.release()
        self.tick(repeat=35)
        center, _ = self.plant.pose(name)
        if not self.plant.contact_between("uc_block_core","tabletop",geoms=True) or np.linalg.norm(center[:2]-gate[:2])>.035:
            raise StageFailure("No stable workpiece on the handoff approach bench")
        # Regrasp from the reachable bench with the high-clearance part of the job complete.
        self.retract_lab()
        self.grasp(name)
        super().lift(name)
        self.track_workpiece(name,np.array([*CLEANER_HANDOFF,FLOOR+.080]),())
        self.release()

    def track_workpiece(self, name, target, allowed):
        for _ in range(15):
            if not self.plant.loaded_grip(name, self.side):
                raise StageFailure(f"Lost grasp on {name} while carrying it")
            center, _ = self.plant.pose(name)
            correction = target-center
            distance = np.linalg.norm(correction)
            if distance < .008:
                return
            p, rotation = self.tcp()
            self.hold_transform(name)
            goal = p+correction*min(1.,.023/distance)
            try:
                self.along(goal,rotation,allowed=(name,*allowed),distance_step=.010,position_tolerance=.009)
            except StageFailure:
                self.plan_free_tool(goal,rotation,(name,*allowed))
        raise StageFailure(f"Measured workpiece {name} did not reach {target.round(4).tolist()}")

    def pad_clouds(self, closure, pad_names=None):
        if pad_names is None and self.side == "r" and self.plant.goal != "xs205_weigh":
            return finger_vertices(self, closure)
        scratch = self.plant.scratch
        scratch.qpos[:] = self.data.qpos
        for key, value in self.plant.grip(closure, self.side).items():
            scratch.joint(key).qpos[0] = value
        mujoco.mj_forward(self.model, scratch)
        tool = scratch.site(f"tcp_{self.side}")
        clouds = []
        for name in pad_names or (self.pad_name(1),self.pad_name(2)):
            geom = self.model.geom(name)
            if geom.type[0] == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                radius, half_len = geom.size[:2]
                directions = np.asarray([(x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if (x,y,z)!=(0,0,0)])
                sphere = directions / np.linalg.norm(directions,axis=1)[:,None] * radius
                vertices = np.concatenate((sphere+[0,0,half_len],sphere-[0,0,half_len]))
            elif geom.type[0] == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                radius,half_len = geom.size[:2]
                phi = np.linspace(0,2*np.pi,16,endpoint=False)
                xy = radius*np.column_stack((np.cos(phi),np.sin(phi)))
                vertices = np.vstack([np.column_stack((xy,np.full(len(xy),z))) for z in (-half_len,half_len)])
            else:
                mesh = self.model.mesh(int(geom.dataid[0]))
                pos = int(mesh.vertadr[0])
                vertices = self.model.mesh_vert[pos:pos+int(mesh.vertnum[0])]
            world = vertices @ scratch.geom(geom.id).xmat.reshape(3,3).T + scratch.geom(geom.id).xpos
            clouds.append((world-tool.xpos) @ tool.xmat.reshape(3,3))
        return clouds

    def engage(self, name, sites, push, fronts, closure=.86, *, stand_off=.0025, max_gap=None, pad_names=None):
        """Reach a position a few mm before the control surface, using actual pad hulls."""
        self.tick(self.plant.grip(closure, self.side), repeat=12)
        supports = self.pad_clouds(closure,pad_names)
        pad_names = pad_names or (self.pad_name(1),self.pad_name(2))
        geom = self.model.geom(name)
        body = self.model.body(self.model.geom_bodyid[geom.id]).name
        gap_limit = max_gap if max_gap is not None else (.0065 if self.plant.goal == "ultrasonic_clean" else .0055)
        ik_candidates = gap_candidates = clear_candidates = 0
        rejected = None
        for facing in fronts:
            across = np.cross(facing, UP)
            for roll in (0., np.pi/2, -np.pi/2, np.pi, np.pi/4, -np.pi/4):
                jaw = np.cos(roll) * UP + np.sin(roll) * across
                if np.linalg.norm(np.cross(jaw, facing)) < .3:
                    jaw = np.array([0.,1.,0.])
                rotation = orientation(facing, jaw)
                for pad_name, support in zip(pad_names,supports,strict=True):
                    cloud = support @ rotation.T
                    projected = cloud @ push
                    offset = cloud[projected > projected.max() - .0017].mean(axis=0)
                    for contact in sites:
                        point = np.asarray(contact) - offset - push * stand_off
                        for q, _ in self.ik(point, rotation, self.curr_q(), 3):
                            ik_candidates += 1
                            scratch = self.plant.scratch
                            scratch.qpos[:] = self.data.qpos
                            scratch.qpos[list(self.nodes.values())] = q
                            for key, value in self.plant.grip(closure, self.side).items():
                                scratch.joint(key).qpos[0] = value
                            mujoco.mj_forward(self.model, scratch)
                            gap = mujoco.mj_geomDistance(self.model, scratch,
                                self.model.geom(pad_name).id, geom.id, .1, None)
                            if not -.0009 < gap < gap_limit:
                                continue
                            gap_candidates += 1
                            collision = self.forbidden(scratch,(body,))
                            if collision:
                                rejected = collision
                                continue
                            clear_candidates += 1
                            try:
                                self.along(point - facing * .045 + UP * .006, rotation, direct=True)
                                self.along(point, rotation, allowed=(body,), distance_step=.01)
                                return point, rotation, body, facing
                            except StageFailure as exc:
                                self.events.append({"phase": self.stage, "engage_candidate_rejected": str(exc)})
                                break
        raise StageFailure(f"No reachable fingertip contact frame for {name} ({ik_candidates} IK, {gap_candidates} surface gaps, "
                           f"{clear_candidates} clear, last collision {rejected})")

    def slide(self, target):
        opening = target == "open"
        geom = "xs205_gripper_handle"
        handle = self.data.geom(geom).xpos.copy()
        axis = self.data.xaxis[self.model.joint("balance_right_door_slide").id].copy()
        axis = axis if opening else -axis
        outward = self.data.body("balance").xmat.reshape(3,3)[:,0]
        stroke_start = self.plant.q("balance_right_door_slide")
        targets = [handle - axis*.012 + outward * dy + UP * dz for dy in (.010,.004,.015) for dz in (.003,.007,-.002)]
        facings = (-outward, normalized(axis*.45 - outward), normalized(axis*.75 - outward), axis)
        origin, rotation, body, facing = self.engage(geom, targets, axis, facings)
        for _ in range(42):
            position = self.plant.q("balance_right_door_slide")
            reached = position >= .108 if opening else position <= .006
            if reached:
                break
            point = origin + axis * (abs(position - stroke_start) + .0055)
            self.along(point, rotation, allowed=(body,), distance_step=.009)
        else:
            raise StageFailure(f"XS205 door did not reach the {target} limit")
        self.along(self.tcp()[0] - facing * .055 + UP * .012, rotation, allowed=(body,))
        self.tick(self.plant.grip(0.,self.side),repeat=10)
        self.park_right_arm()

    def clean_control(self, action):
        if action == "start_cleaner" and not self.plant.contact_between("cleaning_part","uc_basket"):
            raise StageFailure("Ultrasound start requires the workpiece to be supported by the basket")
        dial = self.plant.cleaner.references()["knobs"]["right"]
        axis = dial["press_direction"]
        if action == "set_timer":
            geom = "cleaner_timer_lever_tip"
            center = self.data.geom(geom).xpos.copy()
            radial = normalized(center-dial["center"] - (axis @ (center-dial["center"])) * axis)
            tangent = -np.cross(axis, radial)
            locations = [center-tangent*.007+UP*height-axis*.001 for height in (0.,.003,-.003)]
            point, rotation, body, _ = self.engage(geom,locations,tangent,(axis,normalized(axis+tangent*.35),normalized(axis+tangent*.65)))
            for offset in (.004,.007,.010,.013,.016,.019):
                self.along(point+tangent*offset,rotation,allowed=(body,),distance_step=.005)
                if self.plant.cleaner.state()["pending_time_min"] == self.plant.timer:
                    self.along(self.tcp()[0]-axis*.042,rotation,allowed=(body,))
                    return
            raise StageFailure("The dial turn did not settle on the requested timer")
        geom = "cleaner_timer_lever_tip"
        focus = self.data.geom(geom).xpos.copy() - axis*.004
        lateral = np.cross(UP,axis)
        locations = [focus+UP*z+lateral*y for z,y in ((0,0),(.004,0),(-.004,0),(0,.004),(0,-.004))]
        point, rotation, body, facing = self.engage(geom,locations,axis,
            (axis,normalized(axis+UP*.45),normalized(axis-UP*.35),normalized(axis+lateral*.55),normalized(axis-lateral*.55)),
            closure=.95,stand_off=.007,max_gap=.011)
        before = self.plant.events.count("right.press")
        for travel in (.007,.009,.012,.014,.017,.019):
            self.along(point+axis*travel, rotation, allowed=(body,), distance_step=.006)
            self.tick(repeat=6)
            if self.plant.events.count("right.press") > before:
                break
        else:
            raise StageFailure("The physical timer button did not register a press")
        self.along(point-facing*.055, rotation, allowed=(body,))
        self.tick(repeat=8)
        state = self.plant.cleaner.state()
        if state["time_setting_min"] != self.plant.timer or state["running"] != (action == "start_cleaner"):
            raise StageFailure("Cleaner panel state did not match the requested operation")

    def wait_cleaner(self):
        if not self.plant.contact_between("cleaning_part","uc_basket"):
            raise StageFailure("Cleaning cycle requires a workpiece supported by the basket")
        self.park_right_arm()
        duration = self.plant.cleaner.state()["remaining_s"]
        self.tick(repeat=int(np.ceil(duration/.02))+5)
        if not self.plant.cleaner.state()["finished"]:
            raise StageFailure("Cleaner did not reach FINISHED in simulation time")

    def install_tip(self):
        name = "pipette"
        rotation = Rotation.from_euler("z", -90, degrees=True).as_matrix()
        tip = self.plant.body("pipette_tip").xpos.copy()
        self.item_pose(name, tip + UP*.068, rotation)
        self.item_pose(name, tip + UP*.009, rotation, fine=True)
        for z in (.006,.004,.002,0.,-.002,-.004):
            self.hold_transform(name)
            self.item_pose(name, tip + UP*z, rotation, allow=("pipette_tip",), fine=True)
            fit = self.plant.tip_fit()
            self.events.append({"phase":self.stage,"seating":fit})
            if fit["fitted"] and fit["axial_m"] > .0015:
                break
        self.item_pose(name, tip + UP*.025, rotation, allow=("pipette_tip",), fine=True)
        if not self.plant.tip_fit()["fitted"]:
            raise StageFailure("The detachable tip lost its contact fit during the initial 25 mm lift")
        for height in (.038,.052,.064):
            self.item_pose(name, tip + UP*height, rotation, allow=("pipette_tip",), fine=True)
            if not self.plant.tip_fit()["fitted"]:
                raise StageFailure(f"The detached tip lost its fit during the {height*1000:.0f} mm lift")
        if self.plant.body("pipette_tip").xpos[2] < tip[2]+.040:
            raise StageFailure("The detached tip did not leave its rack with the pipette")

    def move_pipette_to(self, port):
        target = self.plant.site(port+"_port").xpos.copy()
        present = self.plant.site("pipette_tip_site").xpos.copy()
        clear_z = max(target[2]+.050, present[2]+.012, FLOOR+.091)
        # A closed loop on the tip accounts for small right-gripper slip and
        # shaft tilt that a fixed tool-to-tip transform would miss.
        self.track_tip(np.array([*present[:2],clear_z]),.006,True)
        self.track_tip(np.array([*target[:2],clear_z]),.006,True)
        self.track_tip(target,.004,False)
        return target

    def track_tip(self, target, tolerance, free):
        for _ in range(10):
            if not self.plant.tip_fit()["fitted"] or not self.plant.loaded_grip("pipette","r"):
                raise StageFailure("Pipette or tip lost contact during the port approach")
            position = self.plant.site("pipette_tip_site").xpos.copy()
            error = target-position
            distance = np.linalg.norm(error)
            if distance < tolerance:
                return
            p, rotation = self.tcp()
            goal = p+error*min(1.,.035/distance)
            self.hold_transform("pipette")
            try:
                self.along(goal,rotation,allowed=("pipette","pipette_tip"),distance_step=.012,position_tolerance=.007)
            except StageFailure:
                if not free:
                    raise
                self.plan_free_tool(goal,rotation,("pipette","pipette_tip"))
        raise StageFailure(f"Measured tip cannot align to port at {target.round(4).tolist()}")

    def plunger(self, port, volume, take):
        before = self.move_pipette_to(port)
        self.select("l")
        site = self.plant.site("pipette_plunger_tab_site").xpos.copy()
        axis = -self.data.xaxis[self.model.joint("pipette_plunger_slide").id].copy()
        candidates = (normalized([.18,-.15,-1.]), normalized([.28,-.30,-1.]), axis)
        point, rotation, body, facing = self.engage("pipette_plunger_tab", [site,site+np.array([.004,0,0])], axis, candidates)
        first = len(self.rows)
        for travel in (.005,.008,.0105,.013,.0155,.018):
            self.along(point + axis * travel, rotation, allowed=(body,), distance_step=.004)
            if self.plant.q("pipette_plunger_slide") < -.0029 and self.plant.force_on(body) > .05:
                break
        else:
            raise StageFailure("No effective contact stroke on the pipette plunger")
        if not take:
            self.update_volume(before, volume, take)
        self.along(point-facing*.060,rotation,allowed=(body,))
        self.tick(repeat=8)
        if take:
            if self.plant.q("pipette_plunger_slide") < -.0008 or not any(r["plunger_m"] < -.0029 for r in self.rows[first:]):
                raise StageFailure("Pipette did not complete its aspiration stroke")
            self.update_volume(before, volume, take)
        self.park_right_arm()
        self.select("r")
        self.tick(repeat=2)

    def update_volume(self, target, amount, take):
        position = self.plant.site("pipette_tip_site").xpos
        if np.linalg.norm(position-target) > .012 or not self.plant.tip_fit()["fitted"]:
            raise StageFailure("The fitted tip was outside the container transfer zone")
        state = self.plant.physiology()
        if not state["source_immersed" if take else "over_target"]:
            raise StageFailure("The tip did not enter the specified fluid or receiving zone")
        if take:
            self.plant.source_ul -= amount
            self.plant.tip_ul += amount
        else:
            if self.plant.tip_ul != amount:
                raise StageFailure("Pipette does not contain the requested volume")
            self.plant.tip_ul -= amount
            self.plant.target_ul += amount
        self.tick(repeat=2)

    def execute_plan(self, plan, trace):
        self.tick(repeat=65)
        self.parked = {side: np.array([self.plant.q(n) for n in self.plant.actuator_names if f"_arm_{side}_" in n])
                       for side in "rl"}
        self.initial = {name: self.plant.pose(name) for name in self.plant.objects}
        for i, step in enumerate(plan["steps"]):
            self.select(step.get("arm","right")[0])
            name = step["skill"]
            self.mark(f"{i:02d}_{name}")
            trace.append({"step":step,"phase":self.stage,"start_tick":len(self.rows),"completed":False})
            if name in {"grasp","lift"}:
                getattr(self,name)(step["object"])
            elif name == "place_held":
                self.place_lab(step["object"],step["target"])
            elif name == "retreat":
                self.retract_lab()
            elif name == "slide_door":
                self.slide(step["target"])
            elif name in {"set_timer","confirm_timer","start_cleaner"}:
                self.clean_control(name)
            elif name == "wait_cleaner":
                self.wait_cleaner()
            elif name == "read_balance":
                self.tick(repeat=80)
            elif name == "install_tip":
                self.install_tip()
            else:
                self.plunger("water_source" if name == "aspirate" else "transfer_target",plan["volume_ul"],name=="aspirate")
            trace[-1].update(end_tick=len(self.rows),completed=True)
        self.mark("settled")
        self.tick(repeat=50)


def normalized(value):
    return np.asarray(value)/np.linalg.norm(value)
