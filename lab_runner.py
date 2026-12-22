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
from lab_scene import FLOOR
from lab_vacuum import VacuumPlant, vacuum_grasp
from motion_planner import _plan_birrt
from o6_hand import is_o6_hand_body, is_o6_model, o6_coupled_qpos, o6_finger_loads, o6_pad_geom_names
from push_candidates import finger_vertices

OBJECTS = {"ultrasonic_clean": ["cleaning_part"], "xs205_weigh": ["weighing_part"],
           "pipette_transfer": ["pipette", "pipette_tip"]}
UP = np.array([0., 0., 1.])


class LabPlant(VacuumPlant, ManipulationPlant):
    def bind_workcell(self, scene, simulation):
        self.simulation = simulation
        if simulation is None:
            self.load_scene(scene)
        else:
            for name in ("scene", "model", "data", "scratch", "actuator_names", "joint_names", "names", "wheel_names"):
                setattr(self, name, getattr(simulation, name))

    def __init__(self, scene, goal, plan, *, simulation=None):
        self.goal = goal
        self.bind_workcell(scene, simulation)
        self.objects = OBJECTS[goal]
        self.geometry = {"task": goal, "table_z": FLOOR}
        self.object_geoms = {name: np.where((self.model.geom_bodyid == self.model.body(name).id)
                                            & (self.model.geom_contype != 0))[0] for name in self.objects}
        self.cleaner = None
        self.events = []
        self.setup_vacuum()
        self.source_ul, self.tip_ul, self.target_ul = 1000., 0., 0.
        self.timer = plan.get("timer_minutes", 1)
        self.load_kg = None
        if simulation is None:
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
        if self.simulation is not None:
            return self.simulation.step(targets)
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

    def loaded_grip(self, object_body, side):
        if self.simulation is None or self.goal != "xs205_weigh" or side != "r":
            return super().loaded_grip(object_body, side)
        return min(self.finger_loads(object_body, side)) >= .05

    def holds(self, name, side):
        return (side == "r" and self.suction is not None and self.suction[0] == name) or self.loaded_grip(name, side)

    def finger_loads(self, object_body, side):
        if is_o6_model(self.actuator_names):
            return o6_finger_loads(self, object_body, side)
        force = np.empty(6)
        fingers = [0., 0.]
        for i, contact, names, bodies in self.contacts():
            if object_body in bodies and contact.efc_address >= 0:
                mujoco.mj_contactForce(self.model, self.data, i, force)
                for f in (1, 2):
                    if f"gripper_{side}_support_link{f}" in bodies or (side == "r" and f"lab_extension_{f}" in names):
                        fingers[f-1] += float(force[0])
        return fingers

    def force_on(self, body):
        force = np.zeros(6)
        total = 0.
        for i, contact, _, bodies in self.contacts():
            if body in bodies and any(name.startswith("gripper_") or is_o6_hand_body(name) for name in bodies) and contact.efc_address >= 0:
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

    def pipette_dock_force(self, port):
        wrench = np.zeros(6)
        total = 0.
        for index, c, names, bodies in self.contacts():
            if c.efc_address >= 0 and "pipette_dock_flange" in names and port+"_dock" in bodies:
                mujoco.mj_contactForce(self.model,self.data,index,wrench)
                total += float(wrench[0])
        return total

    def physiology(self):
        if self.goal == "ultrasonic_clean":
            return {"cleaner": self.cleaner.state(), "panel_events": list(self.events),
                    "dial_hand_force_n": self.force_on("uc_cap_right"),
                    "handoff_xyz": self.data.geom("cleaner_handoff_pad").xpos.tolist()}
        if self.goal == "xs205_weigh":
            sample_geom = self.model.geom(int(self.object_geoms["weighing_part"][0])).name
            return {"door_m": self.q("balance_right_door_slide"), "door_hand_force_n": self.force_on("balance_right_door"),
                    "pan_g": self.load_kg(self.model, self.data) * 1000.,
                    "sample_on_pan": self.contact_between(sample_geom, "balance_pan", geoms=True)}
        p = self.site("pipette_tip_site").xpos.copy()
        source = self.data.geom("water_source_liquid").xpos
        source_floor = self.data.geom("water_source_floor")
        source_bottom = float(source_floor.xpos[2] + self.model.geom(source_floor.id).size[1])
        target = self.site("transfer_target_port").xpos
        rim = self.data.geom("transfer_target_wall_0")
        rim_top = float(rim.xpos[2] + self.model.geom(rim.id).size[2])
        return {"tip_fit": self.tip_fit(), "tip_xyz": p.tolist(), "plunger_m": self.q("pipette_plunger_slide"),
                "plunger_hand_force_n": self.force_on("pipette_plunger"), "water_source_ul": self.source_ul,
                "source_dock_n": self.pipette_dock_force("water_source"),
                "target_dock_n": self.pipette_dock_force("transfer_target"),
                "pipette_vacuum_active": self.suction is not None,
                "pipette_vacuum_seals": list(self.suction_seals),
                "pipette_vacuum_breaks": list(self.suction_breaks),
                "tip_ul": self.tip_ul, "target_ul": self.target_ul,
                "source_immersed": bool(np.linalg.norm(p[:2] - source[:2]) < .018
                                        and source_bottom+.005 < p[2] < source[2]),
                "over_target": bool(np.linalg.norm(p[:2] - target[:2]) < .018
                                    and FLOOR+.015 < p[2] < rim_top+.035)}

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
        self._o6_active_profile = None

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
                        self._set_scratch_grip(scratch, amount)
                        mujoco.mj_forward(self.model, scratch)
                        if self.forbidden(scratch, (name,)):
                            break
                        gaps = self.finger_distances(name, scratch)
                        if max(gaps) <= .0016 and min(gaps) > -.0055:
                            yield target, tool, amount, gaps
                            break
                    break

    def pad_name(self, index):
        if is_o6_model(self.plant.actuator_names):
            return o6_pad_geom_names(self.side)[index - 1]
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
            if is_o6_model(self.plant.actuator_names):
                # Fully widen thumb + index + middle (keeping ring/pinky tucked above the rack plate)
                # so no fingertip snags the 2.5 mm overhanging cap lip while lifting straight off the seated tube.
                from o6_hand import side_prefix
                pfx = side_prefix(self.side)
                cur_yaw = float(self.plant.q(f"{pfx}thumb_cmc_yaw"))
                cur_tp = float(self.plant.q(f"{pfx}thumb_cmc_pitch"))
                cur_ix = float(self.plant.q(f"{pfx}index_mcp_pitch"))
                cur_mi = float(self.plant.q(f"{pfx}middle_mcp_pitch"))
                for frac in np.linspace(0.0, 1.0, 6)[1:]:
                    self.tick({
                        f"{pfx}thumb_cmc_yaw": cur_yaw * (1.0 - frac),
                        f"{pfx}thumb_cmc_pitch": cur_tp * (1.0 - frac),
                        f"{pfx}index_mcp_pitch": cur_ix * (1.0 - frac),
                        f"{pfx}middle_mcp_pitch": cur_mi * (1.0 - frac),
                    }, repeat=3)
                self.tick(repeat=8)
                for delta, allow in (
                    (np.array([0., -.045 if self.side == "r" else .045, .020]), ("sample_tube",)),
                    (UP * .095, ("sample_tube",)),
                    (np.array([-.040, -.060 if self.side == "r" else .060, .055]), ("sample_tube",)),
                ):
                    try:
                        self.along(position + delta, rotation, allowed=allow, distance_step=.012, position_tolerance=.012)
                        break
                    except StageFailure:
                        continue
                p_after, r_after = self.tcp()
                try:
                    self.along(p_after + UP * .085, r_after, allowed=("sample_tube",), distance_step=.014, position_tolerance=.014)
                except StageFailure:
                    pass
                self.tick(self.plant.grip(0.0, self.side), repeat=12)
            else:
                self.along(position + np.array([-.040, -.060 if self.side == "r" else .060, .025]), rotation)
        self.park_right_arm()

    def grasp(self, name):
        if name == "pipette" and self.plant.simulation is not None:
            self.tick({"press_tool_slide": 0.},repeat=35)
            pad = self.data.geom("pipette_grip_clip")
            normal = -pad.xmat.reshape(3,3)[:,1].copy()
            face = pad.xpos + normal*self.model.geom(pad.id).size[1]
            vacuum_grasp(self,name,face,normal)
            return
        in_basket = name == "cleaning_part" and self.plant.contact_between(name,"uc_basket")
        approach_distance = .048 if in_basket else .075
        if in_basket and self.plant.simulation is not None:
            self.tick({"press_tool_slide": 0.},repeat=35)
            if self.grasp_cleaning_suction(from_basket=True):
                return
            self.retract_lab()
            self.tick({"press_tool_slide": -.078},repeat=35)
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
            # A fully open jaw can catch a basket lip even though the grasp
            # itself fits. Narrow before descent and close from that opening.
            for opening in (.24, .40, .54):
                for height in (.003, .001, .006):
                    self.tick(self.plant.grip(opening,self.side),repeat=16)
                    point = target + UP*height
                    try:
                        self.plan_free_tool(point+UP*.029,rotation,(name,),seed=release_joints)
                        self.along(point,rotation,allowed=(name,),distance_step=.005,position_tolerance=.004)
                        self.close_grasp(name, starting_closure=opening)
                        return
                    except StageFailure as exc:
                        self.events.append({"phase":self.stage,"narrow_basket_grasp_rejected":str(exc),
                                            "closure":opening,"height_m":height})
                        self.tick(self.plant.grip(0.,self.side),repeat=10)
        for point, rotation, _, _ in self.grasp_options(name):
            try:
                approach = -UP if (is_o6_model(self.plant.actuator_names) and name == "sample_tube") else rotation[:,2]
                if is_o6_model(self.plant.actuator_names) and name == "sample_tube" and getattr(self, "_o6_grasp_seed", None) is not None:
                    self.plan_free_tool(point - approach * approach_distance, rotation, (), seed=self._o6_grasp_seed)
                else:
                    self.along(point-approach*approach_distance, rotation, direct=True)
                pos_tol = .010 if (is_o6_model(self.plant.actuator_names) and name == "sample_tube") else .005
                self.along(point, rotation, allowed=(name,), distance_step=.014, position_tolerance=pos_tol)
                self.close_grasp(name)
                return
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"grasp_candidate_rejected":str(exc)})
                open_c = 0.15 if (is_o6_model(self.plant.actuator_names) and name == "sample_tube") else (0.05 if is_o6_model(self.plant.actuator_names) else 0.)
                self.tick(self._grip_targets(open_c, profile=self._o6_grasp_profile(name)),repeat=15)
        if name=="cleaning_part" and self.plant.simulation is not None:
            self.held.pop(self.side,None)
            self.retract_lab()
            self.tick({"press_tool_slide": 0.},repeat=35)
            if self.grasp_cleaning_suction():
                return
        raise StageFailure(f"No contact grasp for {name}")

    def grasp_cleaning_suction(self, *, from_basket=False):
        geom = self.data.geom("uc_block_core")
        axes = geom.xmat.reshape(3,3)
        face_index = int(np.argmax(np.abs(axes[2])))
        axis = axes[:,face_index]*np.sign(axes[2,face_index])
        face = geom.xpos + axis*self.model.geom(geom.id).size[face_index]
        retreat = None
        approaches = (axis, normalized(axis-[.36,0.,0.]))
        if from_basket:
            height = self.plant.site("uc_loading_site").xpos[2] + .026 - geom.xpos[2]
            retreat = UP*height
            approaches = tuple(normalized(axis-[pitch,0.,0.]) for pitch in (.16,.28,.36,.48,0.))
        for direction in approaches:
            try:
                vacuum_grasp(self,"cleaning_part",face,direction,preferred_jaw=(0.,1.,0.),departure=retreat)
                return True
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"workpiece_suction_rejected":str(exc)})
        return False

    def close_grasp(self,name,starting_closure=0.,*,profile=None):
        profile = profile or self._o6_grasp_profile(name)
        read_grip = self.grip_fraction
        if is_o6_model(self.plant.actuator_names):
            self._o6_active_profile = profile
            # Verified O6 centrifuge grasps:
            # - tube_wrap (rack pick): trigger at 2.5 N bilateral load + 0.16 hold margin (~0.86-0.90)
            # - well_pinch (vertical top-down well extract): trigger at 2.5 N + 0.24 hold margin (~0.77)
            if profile in ("well_pinch", "well_pinch_tucked"):
                from o6_hand import O6_PRIMITIVES, side_prefix
                idx_j = f"{side_prefix(self.side)}index_mcp_pitch"
                lo_i, hi_i = O6_PRIMITIVES["well_pinch_open"][2], O6_PRIMITIVES["well_pinch_close"][2]
                read_grip = lambda: float(np.clip((self.plant.q(idx_j) - lo_i) / (hi_i - lo_i), 0.0, 1.0))
                hold_margin = 0.24
                threshold = 2.5
            else:
                hold_margin = {"cleaning_part": .22, "sample_tube": .16}.get(name, .20)
                threshold = 2.5
            starting_closure = max(starting_closure, 0.15 if profile in ("well_pinch", "well_pinch_tucked") else 0.05)
            read_force = lambda: float(min(self.plant.finger_loads(name, self.side)))
        else:
            hold_margin = {"cleaning_part": .23, "sample_tube": .28}.get(name, .15)
            read_force = lambda: float(self.plant.loaded_grip(name, self.side))
            threshold = .5
        close_until_contact(lambda amount: self.tick(self._grip_targets(amount, profile=profile),repeat=4),
            read_grip,starting_closure,1.,1.,n_steps=28,settle_s=0,stall_steps=5,
            hold_extra_frac=hold_margin,
            read_force_fn=read_force,force_threshold=threshold)
        self.tick(repeat=15)
        if is_o6_model(self.plant.actuator_names) and profile in ("well_pinch", "well_pinch_tucked"):
            from o6_hand import o6_grip_targets
            t85 = o6_grip_targets(0.85, side=self.side, profile=profile)
            c0 = {k: float(self.plant.data.ctrl[self.plant.names[k]]) for k in t85}
            for alpha in np.linspace(0.0, 1.0, 6)[1:]:
                self.tick({k: max(c0[k], c0[k] * (1.0 - alpha) + t85[k] * alpha) for k in t85}, repeat=3)
        if not self.plant.loaded_grip(name,self.side):
            raise StageFailure(f"Object {name} did not sustain two-finger contact")
        self.hold_transform(name)

    def stabilize_grasp(self, name):
        """Use the existing finger drives to correct shallow contact loss."""
        if self.plant.holds(name,self.side):
            return True
        center, _ = self.plant.pose(name)
        profile = self._o6_active_profile or self._o6_grasp_profile(name)
        steps = (.06, .12, .18) if is_o6_model(self.plant.actuator_names) else (.035, .075, .12)
        base = self.grip_fraction()
        if is_o6_model(self.plant.actuator_names):
            from o6_hand import O6_PRIMITIVES, side_prefix
            idx_act = f"{side_prefix(self.side)}index_mcp_pitch"
            if profile in ("well_pinch", "well_pinch_tucked"):
                lo_i, hi_i = O6_PRIMITIVES["well_pinch_open"][2], O6_PRIMITIVES["well_pinch_close"][2]
                cmd_frac = float(np.clip((self.plant.data.ctrl[self.plant.names[idx_act]] - lo_i) / (hi_i - lo_i), 0.0, 1.0))
                meas_frac = float(np.clip((self.plant.q(idx_act) - lo_i) / (hi_i - lo_i), 0.0, 1.0))
                base = max(meas_frac, cmd_frac)
            else:
                hi = O6_PRIMITIVES["pinch_close"][2]
                cmd_frac = float(np.clip(self.plant.data.ctrl[self.plant.names[idx_act]] / hi, 0.0, 1.0))
                base = max(base, cmd_frac)
        max_shift = .018 if is_o6_model(self.plant.actuator_names) else .004
        for fraction in steps:
            self.tick(self._grip_targets(min(1.0, base + fraction), profile=profile), repeat=5)
            if np.linalg.norm(self.plant.body(name).xpos-center) > max_shift:
                return False
            if self.plant.loaded_grip(name,self.side):
                self.hold_transform(name)
                return True
        return False

    def lift(self, name):
        seal = self.plant.suction
        if seal is not None and seal[0] == name and (name == "pipette" or self.basket_grasp is None):
            self.lift_suction(name)
            return
        if name != "cleaning_part" or self.basket_grasp is None:
            return super().lift(name)
        origin, _ = self.plant.pose(name)
        goal = origin.copy()
        goal[2] = self.plant.site("uc_loading_site").xpos[2] + .020
        self.track_workpiece(name,goal,("uc_basket",))
        if self.plant.contact_between(name,"uc_basket") or self.plant.pose(name)[0][2]-origin[2] < .025:
            raise StageFailure("Cleaning workpiece did not clear the basket under measured grip")

    def lift_suction(self, name):
        position, rotation = self.plant.pose(name)
        self.item_pose(name, position+UP*.090, rotation)
        if not self.plant.holds(name,self.side) or self.plant.body(name).xpos[2] < position[2]+.065:
            raise StageFailure(f"{name} did not lift under measured vacuum contact")
        self.hold_transform(name)

    def release(self):
        if self.plant.suction is None:
            if is_o6_model(self.plant.actuator_names):
                held = self.held.get(self.side)
                profile = self._o6_active_profile or self._o6_grasp_profile(held[0] if held else None)
                from o6_hand import O6_PRIMITIVES, side_prefix
                idx_act = f"{side_prefix(self.side)}index_mcp_pitch"
                if profile in ("well_pinch", "well_pinch_tucked"):
                    lo_i, hi_i = O6_PRIMITIVES["well_pinch_open"][2], O6_PRIMITIVES["well_pinch_close"][2]
                    cmd_frac = float(np.clip((self.plant.data.ctrl[self.plant.names[idx_act]] - lo_i) / (hi_i - lo_i), 0.0, 1.0))
                    meas_frac = float(np.clip((self.plant.q(idx_act) - lo_i) / (hi_i - lo_i), 0.0, 1.0))
                    start = max(0.05, min(1.0, max(meas_frac, cmd_frac)))
                else:
                    hi = O6_PRIMITIVES["pinch_close"][2]
                    cmd_frac = float(np.clip(self.plant.data.ctrl[self.plant.names[idx_act]] / hi, 0.0, 1.0))
                    start = max(0.05, min(1.0, max(self.grip_fraction(), cmd_frac)))
                end = 0.02 if profile in ("tube_wrap", "well_pinch", "well_pinch_tucked") else 0.0
                for amount in np.linspace(start, end, 10):
                    self.tick(self._grip_targets(amount, profile=profile), repeat=3)
                if profile in ("well_pinch", "well_pinch_tucked"):
                    # Uncurl ring/pinky and relax thumb yaw smoothly (natural open hand release) so no finger
                    # hooks the 34 mm overhanging cap rim and the tube settles cleanly onto the seat.
                    pfx = side_prefix(self.side)
                    t_open = self.plant.grip(0.0, self.side, profile="open")
                    c_cur = {k: float(self.plant.data.ctrl[self.plant.names[k]]) for k in t_open}
                    for alpha in np.linspace(0.0, 1.0, 8)[1:]:
                        self.tick({k: c_cur[k] * (1.0 - alpha) + t_open[k] * alpha for k in t_open}, repeat=2)
                self.held.pop(self.side, None)
                self._o6_active_profile = None
                self.tick(repeat=18)
                return
            return super().release()
        self.plant.stop_suction()
        self.held.pop(self.side,None)
        self.tick({"press_tool_slide": -.078} if self.plant.goal=="ultrasonic_clean" else None, repeat=24)

    def item_pose(self, name, center, rotation, *, allow=(), fine=False, tolerance=None):
        _, offset, relative = self.held[self.side]
        tool_rot = rotation @ relative.T
        stop_when = self.vacuum_loss_guard(name)
        self.precision = fine
        try:
            goal = center - tool_rot @ offset
            allowed = (name, *allow)
            try:
                self.along(goal, tool_rot, allowed=allowed, distance_step=.012 if fine else .023,
                           position_tolerance=tolerance if tolerance is not None else (.004 if fine else .010),
                           max_joint_step=.005 if name in {"pipette", "sample_tube"} and stop_when is not None else .018,
                           stop_when=stop_when)
            except StageFailure:
                if fine:
                    raise
                self.plan_free_tool(goal, tool_rot, allowed, stop_when=stop_when)
        finally:
            self.precision = False
        if stop_when is not None and stop_when():
            raise StageFailure(f"Vacuum contact lost while moving {name}")

    def vacuum_loss_guard(self, name):
        if self.plant.suction is None or self.plant.suction[0] != name:
            return None
        return lambda: self.plant.suction is None or self.plant.suction[0] != name

    def transfer_joints(self, candidate, allowed, *, stop_when=None):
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
        slow = stop_when is not None or (self.plant.goal=="pipette_transfer" and self.plant.suction is not None)
        return self.control_joint_path(path, max_increment=.005 if slow else .013, stop_when=stop_when)

    def plan_free_tool(self, goal, rotation, allowed, *, seed=None, stop_when=None, max_joint_delta=None):
        start = self.curr_q() if seed is None else seed
        for candidate, _ in self.ik(goal, rotation, start, 22):
            if max_joint_delta is not None:
                if float(np.max(np.abs(candidate - start))) > max_joint_delta:
                    continue
                if self.passage_ok(start, candidate, allowed) is not None:
                    continue
            try:
                if self.transfer_joints(candidate,allowed,stop_when=stop_when):
                    return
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
            target = pos.copy()
            target[:2] += [.010, -.010]
            target[2] = FLOOR + .025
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
            if self.plant.holds(name,self.side):
                raise
            self.events.append({"phase":self.stage,"staging_regrasp_reason":str(exc)})
        self.release()
        self.tick(repeat=35)
        center, _ = self.plant.pose(name)
        surface = "table_surface" if self.plant.simulation is not None else "tabletop"
        if not self.plant.contact_between("uc_block_core",surface,geoms=True) or np.linalg.norm(center[:2]-gate[:2])>.035:
            raise StageFailure("No stable workpiece on the handoff approach bench")
        # Regrasp from the reachable bench with the high-clearance part of the job complete.
        self.retract_lab()
        self.grasp(name)
        if self.plant.suction is not None:
            self.lift_suction(name)
        else:
            super().lift(name)
        handoff = self.data.geom("cleaner_handoff_pad").xpos
        self.track_workpiece(name,np.array([*handoff[:2],FLOOR+.080]),())
        self.release()

    def track_workpiece(self, name, target, allowed):
        for _ in range(15):
            if not self.plant.holds(name, self.side):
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

    def _o6_grasp_profile(self, name=None):
        if name == "sample_tube" or (name is None and self.plant.goal == "centrifuge_tube"):
            return "well_pinch_tucked"
        return "pinch_3finger"

    def _grip_targets(self, closure, *, profile=None):
        if is_o6_model(self.plant.actuator_names):
            return self.plant.grip(closure, self.side, profile=profile or self._o6_grasp_profile())
        return self.plant.grip(closure, self.side)

    def _set_scratch_grip(self, scratch, closure, *, profile=None):
        targets = self._grip_targets(closure, profile=profile)
        if is_o6_model(self.plant.actuator_names):
            targets = o6_coupled_qpos(targets, self.side)
        present = set(self.plant.joint_names)
        for key, value in targets.items():
            if key in present:
                scratch.joint(key).qpos[0] = value

    def pad_clouds(self, closure, pad_names=None, *, profile=None):
        if (not is_o6_model(self.plant.actuator_names)
                and pad_names is None and self.side == "r" and self.plant.goal != "xs205_weigh"):
            return finger_vertices(self, closure)
        scratch = self.plant.scratch
        scratch.qpos[:] = self.data.qpos
        self._set_scratch_grip(scratch, closure, profile=profile)
        mujoco.mj_forward(self.model, scratch)
        tool = scratch.site(f"tcp_{self.side}")
        clouds = []
        for name in pad_names or (self.pad_name(1), self.pad_name(2)):
            geom = self.model.geom(name)
            gtype = int(geom.type[0])
            if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                radius, half_len = geom.size[:2]
                directions = np.asarray([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
                sphere = directions / np.linalg.norm(directions, axis=1)[:, None] * radius
                vertices = np.concatenate((sphere + [0, 0, half_len], sphere - [0, 0, half_len]))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                radius, half_len = geom.size[:2]
                phi = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                xy = radius * np.column_stack((np.cos(phi), np.sin(phi)))
                vertices = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in (-half_len, half_len)])
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                hx, hy, hz = geom.size[:3]
                vertices = np.asarray([(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh = self.model.mesh(int(geom.dataid[0]))
                pos = int(mesh.vertadr[0])
                vertices = self.model.mesh_vert[pos:pos + int(mesh.vertnum[0])]
            else:
                raise ValueError(f"Unsupported pad geom type {gtype} for {name}")
            world = vertices @ scratch.geom(geom.id).xmat.reshape(3, 3).T + scratch.geom(geom.id).xpos
            clouds.append((world - tool.xpos) @ tool.xmat.reshape(3, 3))
        return clouds

    def engage(self, name, sites, push, fronts, closure=.86, *, stand_off=.0025, max_gap=None, pad_names=None,
               stop_when=None, rolls=(0., np.pi/2, -np.pi/2, np.pi, np.pi/4, -np.pi/4), profile=None,
               approach_distance=.045):
        """Reach a position a few mm before the control surface, using actual pad hulls."""
        self.tick(self._grip_targets(closure, profile=profile), repeat=12)
        supports = self.pad_clouds(closure, pad_names, profile=profile)
        pad_names = pad_names or (self.pad_name(1), self.pad_name(2))
        geom = self.model.geom(name)
        body = self.model.body(self.model.geom_bodyid[geom.id]).name
        gap_limit = max_gap if max_gap is not None else (.0065 if self.plant.goal == "ultrasonic_clean" else .0055)
        ik_seed = (
            self.parked[self.side]
            if is_o6_model(self.plant.actuator_names) and hasattr(self, "parked") and self.side in self.parked
            else self.curr_q()
        )
        ik_candidates = gap_candidates = clear_candidates = 0
        rejected = None
        for facing in fronts:
            across = np.cross(facing, UP)
            for roll in rolls:
                jaw = np.cos(roll) * UP + np.sin(roll) * across
                if np.linalg.norm(np.cross(jaw, facing)) < .3:
                    jaw = np.array([0.,1.,0.])
                rotation = orientation(facing, jaw)
                for pad_name, support in zip(pad_names, supports, strict=True):
                    cloud = support @ rotation.T
                    projected = cloud @ push
                    offset = cloud[projected > projected.max() - .0017].mean(axis=0)
                    for contact in sites:
                        point = np.asarray(contact) - offset - push * stand_off
                        for q, _ in self.ik(point, rotation, ik_seed, 3):
                            ik_candidates += 1
                            scratch = self.plant.scratch
                            scratch.qpos[:] = self.data.qpos
                            scratch.qpos[list(self.nodes.values())] = q
                            self._set_scratch_grip(scratch, closure, profile=profile)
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
                                approach = point - facing * approach_distance + UP * .006
                                try:
                                    self.along(approach, rotation, direct=True,
                                               max_joint_step=.004 if stop_when is not None else .018,
                                               stop_when=stop_when)
                                except StageFailure:
                                    self.plan_free_tool(approach, rotation, (), seed=q, stop_when=stop_when)
                                if stop_when is not None and stop_when():
                                    return self.tcp()[0], self.tcp()[1], body, facing
                                self.along(point, rotation, allowed=(body,), distance_step=.01,
                                           max_joint_step=.003 if stop_when is not None else .018,
                                           stop_when=stop_when)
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
        opening_frame = None
        if opening and self.plant.simulation is not None:
            try:
                opening_frame = self.align_balance_opening(handle, axis, outward)
            except StageFailure as exc:
                self.events.append({"phase": self.stage, "calibrated_door_approach_rejected": str(exc)})
        origin, rotation, body, facing = opening_frame or self.engage(geom, targets, axis, facings)
        for _ in range(56):
            position = self.plant.q("balance_right_door_slide")
            reached = position >= .108 if opening else position <= .006
            if reached:
                break
            for lead in (.0055, .003, .0015):
                point = origin + axis * (abs(position - stroke_start) + lead)
                try:
                    self.along(point, rotation, allowed=(body,), distance_step=.009,
                               max_joint_step=.008 if lead < .0055 else .018)
                    break
                except StageFailure as exc:
                    if lead == .0015:
                        raise
                    self.events.append({"phase": self.stage, "door_shorter_stroke": str(exc)})
        else:
            raise StageFailure(f"XS205 door did not reach the {target} limit")
        self.along(self.tcp()[0] - facing * .055 + UP * .012, rotation, allowed=(body,))
        self.tick(self.plant.grip(0.,self.side),repeat=10)
        self.park_right_arm()

    def align_balance_opening(self, handle, axis, outward):
        # The extension approaches the handle diagonally with its jaw upright.
        body = "balance_right_door"
        facing = normalized(axis-outward)
        rotation = orientation(facing, UP)
        origin = handle + outward*.065 - axis*.044 - UP*.0045
        approach = origin - facing*.048 + UP*.006
        self.tick(self.plant.grip(.86,self.side),repeat=12)
        try:
            self.along(approach, rotation, direct=True, position_tolerance=.007)
        except StageFailure:
            self.plan_free_tool(approach, rotation, ())
        self.along(origin, rotation, allowed=(body,), distance_step=.007,
                   position_tolerance=.008, max_joint_step=.006)
        return origin, rotation, body, facing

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
            if self.plant.simulation is not None:
                self.turn_shared_cleaner_dial(center, axis, tangent)
                return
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

    def turn_shared_cleaner_dial(self, center, axis, tangent):
        """Use an upright jaw and a lateral stroke so the dial can turn without pressing."""
        body = "uc_cap_right"
        frame = orientation(normalized(axis+tangent*.35), UP)
        target = center - axis*.036 - tangent*.040 - UP*.0085
        approach = target - axis*.040 - tangent*.009
        self.tick(self.plant.grip(.86,self.side),repeat=12)
        try:
            self.along(approach,frame,direct=True,position_tolerance=.008)
        except StageFailure:
            self.plan_free_tool(approach,frame,())

        def stop_turn():
            state = self.plant.cleaner.state()
            return state["pending_time_min"] == self.plant.timer or state["knobs"]["right"]["travel_m"] >= .0018

        self.along(target,frame,allowed=(body,),distance_step=.007,max_joint_step=.003,
                   position_tolerance=.006,stop_when=stop_turn)
        for advance in np.arange(.002,.028,.002):
            if stop_turn():
                break
            self.along(target+tangent*advance,frame,allowed=(body,),distance_step=.004,max_joint_step=.003,
                       position_tolerance=.006,stop_when=stop_turn)
        self.along(self.tcp()[0]-axis*.052,frame,allowed=(body,),max_joint_step=.005)
        state = self.plant.cleaner.state()
        if state["pending_time_min"] != self.plant.timer or state["running"]:
            raise StageFailure("The lateral turn did not set the timer without a button press")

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
        tip = self.plant.body("pipette_tip").xpos.copy()
        orientations = (-90,-81,-99,-72,-108) if self.plant.simulation is not None else (-90,)
        for yaw in orientations:
            rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
            try:
                if self.plant.simulation is not None:
                    self.orient_pipette_at_rack_entry(tip, rotation)
                self.hold_transform(name)
                self.item_pose(name, tip + UP*.068, rotation)
                if not self.stabilize_grasp(name):
                    raise StageFailure("Pipette grip lost while approaching the tip rack")
                self.hold_transform(name)
                self.item_pose(name, tip + UP*.009, rotation, fine=True)
                break
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"tip_approach_rejected":str(exc),"yaw_deg":yaw})
                if not self.plant.holds(name,"r"):
                    raise
        else:
            raise StageFailure("No feasible orientation to install the pipette tip")
        if self.plant.simulation is None:
            for z in (.006,.004,.002,0.,-.002,-.004):
                self.hold_transform(name)
                self.item_pose(name, tip + UP*z, rotation, allow=("pipette_tip",), fine=True)
                fit = self.plant.tip_fit()
                self.events.append({"phase":self.stage,"seating":fit})
                if fit["fitted"] and fit["axial_m"] > .0015:
                    break
        else:
            self.seat_tip(rotation)
        self.item_pose(name, tip + UP*.025, rotation, allow=("pipette_tip",), fine=True)
        if not self.plant.tip_fit()["fitted"]:
            raise StageFailure("The detachable tip lost its contact fit during the initial 25 mm lift")
        for height in (.038,.052,.064):
            self.item_pose(name, tip + UP*height, rotation, allow=("pipette_tip",), fine=True)
            if not self.plant.tip_fit()["fitted"]:
                raise StageFailure(f"The detached tip lost its fit during the {height*1000:.0f} mm lift")
        if self.plant.body("pipette_tip").xpos[2] < tip[2]+.040:
            raise StageFailure("The detached tip did not leave its rack with the pipette")
        self.update_tip_payload()

    def orient_pipette_at_rack_entry(self, tip, upright):
        """Turn the long tool in front of the nearby fixtures before crossing them."""
        center, rotation = self.plant.pose("pipette")
        if rotation[2, 2] > .98:
            return
        forks = [self.data.geom(f"water_source_fork_{sign}") for sign in (-1, 1)]
        front_edge = min(geom.xpos[0] - abs(geom.xmat.reshape(3, 3)[0]) @ self.model.geom(geom.id).size
                         for geom in forks)
        entry = center.copy()
        entry[0] = min(entry[0], front_edge - .072)
        self.hold_transform("pipette")
        self.item_pose("pipette", entry, rotation)
        entry[2] = max(entry[2] + .026, tip[2] + .100)
        self.hold_transform("pipette")
        self.item_pose("pipette", entry, rotation)
        self.hold_transform("pipette")
        self.item_pose("pipette", entry, upright)

    def seat_tip(self, rotation):
        """Center on the measured socket before committing a short press-fit stroke."""
        for _ in range(21):
            fit = self.plant.tip_fit()
            self.events.append({"phase":self.stage,"seating":fit})
            if fit["fitted"] and fit["axial_m"] > .0012 and fit["radial_m"] < .0008:
                return
            if not self.stabilize_grasp("pipette"):
                raise StageFailure("Grip slipped during the tip press-fit")
            socket, _ = self.plant.pose("pipette_tip")
            nozzle = self.plant.site("pipette_nozzle_site").xpos
            correction = socket-nozzle
            correction[2] = .0015 if fit["radial_m"] > .0009 else np.clip(correction[2]-.002, -.0015, .002)
            center, _ = self.plant.pose("pipette")
            self.hold_transform("pipette")
            self.item_pose("pipette", center+correction, rotation, allow=("pipette_tip",), fine=True, tolerance=.007)
        raise StageFailure(f"Could not achieve stable socket seating: {self.plant.tip_fit()}")

    def update_tip_payload(self):
        position, rotation = self.plant.pose("pipette")
        tip, basis = self.plant.pose("pipette_tip")
        self.payload_components["pipette"] = {"pipette_tip": (rotation.T @ (tip-position), rotation.T @ basis)}

    def move_pipette_to(self, port):
        target = self.plant.site(port+"_port").xpos.copy()
        present = self.plant.site("pipette_tip_site").xpos.copy()
        clear_z = max(target[2]+.050, present[2]+.012, FLOOR+.091)
        if self.plant.simulation is not None:
            wall = self.data.geom(port+"_wall_0")
            rim = wall.xpos[2] + self.model.geom(wall.id).size[2]
            clear_z = max(target[2]+.010, rim+.021, present[2])
        # A closed loop on the tip accounts for small right-gripper slip and
        # shaft tilt that a fixed tool-to-tip transform would miss.
        self.track_tip(np.array([*present[:2],clear_z]),.006,True)
        if self.plant.simulation is not None:
            center, frame = self.plant.pose("pipette")
            tip_local = frame.T @ (self.plant.site("pipette_tip_site").xpos-center)
            # Roll about the upright tip axis so the wrist has elbow clearance
            # along the front edge of the benchtop.
            orientation_at_ports = Rotation.from_euler("z",-50,degrees=True).as_matrix()
            tip = self.plant.site("pipette_tip_site").xpos.copy()
            self.hold_transform("pipette")
            self.update_tip_payload()
            self.item_pose("pipette",tip-orientation_at_ports@tip_local,orientation_at_ports,
                           allow=("pipette_tip","water_source_dock","transfer_target_dock"))
            # Enter the fork along its open side. Traversing over a prong
            # checks clear at the nozzle but can catch the higher ejector.
            fork = self.data.geom(port+"_fork_1")
            front = fork.xpos[0] - self.model.geom(fork.id).size[0] - .036
            self.track_tip(np.array([front,present[1],clear_z]),.004,True)
            self.track_tip(np.array([front,target[1],clear_z]),.004,True)
        self.track_tip(np.array([*target[:2],clear_z]),.006,True)
        shared = self.plant.simulation is not None
        self.track_tip(target + (UP*.004 if shared else 0.),.003 if shared else .004,False,
                       allowed=(port+"_dock",) if shared else ())
        return target

    def track_tip(self, target, tolerance, free, *, allowed=()):
        limit = .018 if self.plant.simulation is not None else .035
        for _ in range(20):
            if not self.plant.tip_fit()["fitted"] or not self.stabilize_grasp("pipette"):
                raise StageFailure("Pipette or tip lost contact during the port approach")
            self.update_tip_payload()
            position = self.plant.site("pipette_tip_site").xpos.copy()
            error = target-position
            distance = np.linalg.norm(error)
            if distance < tolerance:
                return
            p, rotation = self.tcp()
            goal = p+error*min(1.,limit/distance)
            self.hold_transform("pipette")
            try:
                self.along(goal,rotation,allowed=("pipette","pipette_tip",*allowed),distance_step=.012,position_tolerance=.007,
                           max_joint_step=.004 if self.plant.simulation is not None else .018)
            except StageFailure:
                if not free:
                    raise
                self.plan_free_tool(goal,rotation,("pipette","pipette_tip"))
        raise StageFailure(f"Measured tip cannot align to port at {target.round(4).tolist()}")

    def plunger(self, port, volume, take):
        self.move_pipette_to(port)
        self.operate_plunger(port, volume, take)

    def park_in_dock(self, port):
        def flange_contact():
            return self.plant.pipette_dock_force(port) >= .08

        position, rotation = self.tcp()
        for depth in np.arange(.001,.009,.001):
            if flange_contact():
                break
            self.hold_transform("pipette")
            self.update_tip_payload()
            self.along(position-UP*depth,rotation,allowed=("pipette","pipette_tip",port+"_dock"),
                       distance_step=.002,max_joint_step=.002,position_tolerance=.008,stop_when=flange_contact)
        if not flange_contact():
            raise StageFailure("Pipette flange did not touch the fixture before release")
        _, tube_frame = self.plant.pose("pipette")
        wrist, wrist_frame = self.tcp()
        relative_rotation = tube_frame.T @ wrist_frame
        self.release()
        self.along(wrist-wrist_frame[:,2]*.05,wrist_frame,allowed=("pipette",),position_tolerance=.010)
        exit_joints = self.curr_q().copy()
        # Keep the empty arm outside the fixture without sweeping it back
        # across the docked tool. The other arm plans against this measured pose.
        self.tick(repeat=24)
        if self.plant.pipette_dock_force(port) < .3 or not self.plant.tip_fit()["fitted"]:
            raise StageFailure("Pipette could not stay supported in the fixture during the thumb stroke")
        observation = self.plant.physiology()
        zone = "source_immersed" if port == "water_source" else "over_target"
        if not observation[zone]:
            raise StageFailure(f"Supported tip has not reached the vessel at {observation['tip_xyz']}")
        return relative_rotation, exit_joints

    def resume_from_dock(self, port, approach):
        self.select("r")
        relative_rotation, exit_joints = approach
        _, frame = self.plant.pose("pipette")
        pad = self.data.geom("pipette_grip_clip")
        outward = -pad.xmat.reshape(3,3)[:,1].copy()
        face = pad.xpos + outward*self.model.geom(pad.id).size[1]
        rotation = orientation(-outward,(frame@relative_rotation)[:,1])
        normal = rotation[:,2]
        tcp, tcp_frame = self.tcp()
        offset = tcp_frame.T @ (self.plant.site("press_suction_site").xpos-tcp)
        wrist = face - rotation@offset
        try:
            self.transfer_joints(exit_joints,())
            self.plan_free_tool(wrist-normal*.018,rotation,(),seed=exit_joints)
            self.plant.suction_request = "pipette"
            for depth in (-.012,-.007,-.003,0.,.001,.002,.003,.004):
                self.along(wrist+normal*depth,rotation,allowed=("pipette",),
                           distance_step=.003,max_joint_step=.002,position_tolerance=.008,
                           stop_when=lambda:self.plant.suction is not None)
                if self.plant.suction is not None:
                    self.hold_transform("pipette")
                    break
            else:
                raise StageFailure("Pipette seal did not form along the release approach")
        except StageFailure as exc:
            self.events.append({"phase":self.stage,"dock_reacquire_rejected":str(exc)})
            self.plant.stop_suction()
            self.held.pop(self.side,None)
            pad = self.data.geom("pipette_grip_clip")
            outward = -pad.xmat.reshape(3,3)[:,1].copy()
            face = pad.xpos + outward*self.model.geom(pad.id).size[1]
            vacuum_grasp(self,"pipette",face,outward,preferred_jaw=rotation[:,1])
        finally:
            self.plant.suction_request = None
        self.update_tip_payload()
        tip = self.plant.site("pipette_tip_site").xpos.copy()
        rim = self.data.geom(port+"_wall_0")
        tip[2] = max(tip[2]+.010, rim.xpos[2]+self.model.geom(rim.id).size[2]+.021)
        self.track_tip(tip,.004,False,allowed=(port+"_dock",))
        tip = self.plant.site("pipette_tip_site").xpos.copy()
        fork = self.data.geom(port+"_fork_1")
        tip[0] = fork.xpos[0] - self.model.geom(fork.id).size[0] - .036
        self.track_tip(tip,.004,False,allowed=(port+"_dock",))

    def operate_plunger(self, port, volume, take):
        shared_dock = self.plant.simulation is not None
        approach = self.park_in_dock(port) if shared_dock else None
        self.select("l")
        site = self.plant.site("pipette_plunger_tab_site").xpos.copy()
        axis = -self.data.xaxis[self.model.joint("pipette_plunger_slide").id].copy()
        candidates = (normalized([.18,-.15,-1.]), normalized([.28,-.30,-1.]), axis)
        first = len(self.rows)

        def effective_stroke():
            if self.plant.q("pipette_plunger_slide") >= -.0029 or self.plant.force_on("pipette_plunger") <= .05:
                return False
            if not shared_dock:
                return True
            state = self.plant.physiology()
            return state["tip_fit"]["fitted"] and state["source_immersed" if take else "over_target"] \
                and self.plant.pipette_dock_force(port) > .05

        point, rotation, body, facing = self.engage(
            "pipette_plunger_tab", [site,site+np.array([.004,0,0])], axis, candidates,
            stop_when=effective_stroke if shared_dock else None)
        for travel in np.arange(.002, .020, .0014):
            if effective_stroke():
                break
            self.along(point + axis * travel, rotation, allowed=(body,), distance_step=.003,
                       max_joint_step=.004, stop_when=effective_stroke)
            supported = self.plant.pipette_dock_force(port) > .05 if shared_dock else self.plant.holds("pipette","r")
            if not supported:
                raise StageFailure("Pipette lost physical support during the plunger stroke")
            if effective_stroke():
                break
        else:
            raise StageFailure("No effective contact stroke on the pipette plunger")
        if not take:
            self.update_volume(volume, take)
        current, current_rotation = self.tcp()
        away = current-axis*.018 if shared_dock else point-facing*.060
        self.along(away,current_rotation if shared_dock else rotation,allowed=(body,),
                   max_joint_step=.004 if shared_dock else .018)
        self.tick(repeat=8)
        if take:
            if self.plant.q("pipette_plunger_slide") < -.0008 or not any(r["plunger_m"] < -.0029 for r in self.rows[first:]):
                raise StageFailure("Pipette did not complete its aspiration stroke")
            self.update_volume(volume, take)
        self.park_right_arm()
        self.select("r")
        if shared_dock:
            self.resume_from_dock(port,approach)
        self.tick(repeat=2)

    def update_volume(self, amount, take):
        state = self.plant.physiology()
        if not state["tip_fit"]["fitted"]:
            raise StageFailure("The tip lost its contact fit during the plunger stroke")
        if not state["source_immersed" if take else "over_target"]:
            raise StageFailure(f"The tip at {state['tip_xyz']} left the measured vessel transfer zone")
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
