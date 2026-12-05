"""Physical robot skills and instrument interlocks for the two advanced lab fixtures."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from advanced_lab_scene import CENTRIFUGE, CRIMP, PART_DIMENSIONS, ROTOR_WELL_RADIUS, TUBE_LENGTH
from controller import StageFailure, orientation
from lab_runner import LabPlant, LabSkills, UP, normalized
from lab_vacuum import vacuum_grasp


ROTOR_OPEN = 1.34
ROTOR_CLOSED = .045
ROTOR_PERIOD = 9.
PRESS_MIN_N = 8.
PRESS_STROKE_LIMIT_M = .041


class AdvancedLabPlant(LabPlant):
    def __init__(self, scene, goal, plan, *, simulation=None):
        self.goal = goal
        self.bind_workcell(scene, simulation)
        self.objects = ["sample_tube"] if goal == CENTRIFUGE else list(PART_DIMENSIONS)
        self.object_geoms = {name: np.flatnonzero((self.model.geom_bodyid == self.model.body(name).id) &
                                                 (self.model.geom_contype != 0)) for name in self.objects}
        self.geometry = {"task":goal}
        self.events = []
        self.well = plan.get("tube_slot")
        self.lid_request = 0.
        self.rotor_t0 = None
        self.rotor_finished = False
        self.rotor_canceled = False
        self.buttons = {k: False for k in ("lid", "start")}
        self.press_request = 0.
        self.press_started_at = None
        self.pump_latched = False
        self.shuttle_latched = False
        self.setup_vacuum()
        self.physics_steps = round(.02/self.model.opt.timestep)
        from component_probe import HOME

        if simulation is None:
            self.reset(HOME)

    def well_sample_state(self):
        frame = self.site(f"z32_well_{self.well}")
        tube = self.body("sample_tube")
        basis = frame.xmat.reshape(3,3)
        direction = basis.T @ tube.xmat.reshape(3,3)[:,2]
        tip = basis.T @ (tube.xpos-frame.xpos) - direction*TUBE_LENGTH
        tip[2] += TUBE_LENGTH
        guide = self.data.geom(f"z32_well_{self.well}_wall_00")
        guide_height = (guide.xpos-frame.xpos)@basis[:,2]+TUBE_LENGTH+self.model.geom(guide.id).size[2]-.005
        guide_xy = tip[:2]+direction[:2]*(guide_height-tip[2])/max(.1,direction[2])
        radial = float(np.linalg.norm(guide_xy))
        bore_limit = ROTOR_WELL_RADIUS-self.model.geom("ot_tube_barrel_collision").size[0]+.002
        seat_load = self.contact_load("sample_tube",f"z32_well_{self.well}_seat")
        seated = bool(radial < bore_limit and abs(tip[2]) < .006 and direction[2]>.965 and seat_load>.008)
        return {"tube_seated":seated,"well_radial_m":radial,"well_tip_height_m":float(tip[2]),
                "well_axis_cosine":float(direction[2]),"well_seat_load_n":seat_load}

    def well_sample_seated(self):
        return self.well_sample_state()["tube_seated"]

    def bench_sample_seated(self):
        frame = self.site("sample_rack_seat")
        tube = self.body("sample_tube")
        offset = tube.xpos-frame.xpos
        return (np.linalg.norm(offset[:2]) < .012 and abs(offset[2]) < .044 and tube.xmat.reshape(3,3)[2,2]>.95
                and (self.contact_between("sample_tube","ot_50ml_top_plate")
                     or self.contact_between("sample_tube","ot_50ml_rack")))

    def update_centrifuge(self):
        speed = self.data.joint("z32_rotor_hinge").qvel[0]
        turning = self.rotor_t0 is not None and not self.rotor_finished and not self.rotor_canceled
        for key in self.buttons:
            travel = self.q(f"key_{key}_slide")
            if travel < .00025:
                self.buttons[key] = False
            elif travel > .0012 and not self.buttons[key] and self.force_on(f"key_{key}")>.05:
                self.buttons[key] = True
                if key == "lid" and not turning and abs(speed)<.08:
                    self.lid_request = 0. if self.lid_request > .5 else 1.40
                    self.events.append("lid_open_requested" if self.lid_request else "lid_close_requested")
                if (key == "start" and self.rotor_t0 is None and self.q("z32_lid_hinge") <= ROTOR_CLOSED
                        and self.well_sample_seated() and not self.loaded_grip("sample_tube","r")):
                    self.rotor_t0 = float(self.data.time)
                    turning = True
                    self.events.append("rotor_started")
        self.data.ctrl[self.names["z32_lid_hinge"]] = self.lid_request
        if not turning:
            return
        if self.q("z32_lid_hinge") > ROTOR_CLOSED:
            self.rotor_canceled = True
            self.data.ctrl[self.names["z32_rotor_hinge"]] = self.q("z32_rotor_hinge")
            self.events.append("rotor_lid_interlock")
            return
        progress = min(1.,(self.data.time-self.rotor_t0)/ROTOR_PERIOD)
        self.data.ctrl[self.names["z32_rotor_hinge"]] = 2*np.pi*(1-np.cos(np.pi*progress))
        if progress == 1. and abs(speed)<.08 and abs(self.q("z32_rotor_hinge")-4*np.pi)<.018:
            self.rotor_finished = True
            self.events.append("rotor_stopped")

    def stack_on_fixture(self):
        center = self.site("press_assembly_nest").xpos
        return all(np.linalg.norm(self.body(p).xpos[:2]-center[:2]) < .008 and
                   abs(self.body(p).xpos[2]-center[2]) < .022 for p in self.objects)

    def update_press(self):
        self.update_vacuum_tool()
        shuttle = self.data.joint("press_shuttle_slide")
        travel = float(shuttle.qpos[0])
        if not self.shuttle_latched and travel >= .130 and self.force_on("press_shuttle")>.1:
            self.shuttle_latched = True
            self.events.append("shuttle_detent_engaged")
        force = 1700*(.1315-travel)-14*shuttle.qvel[0] if self.shuttle_latched else 0.
        self.data.qfrc_applied[self.model.joint(shuttle.id).dofadr[0]] = np.clip(force,-25.,25.)
        if (not self.pump_latched and self.q("press_pump_hinge")>.23 and self.force_on("press_handle")>.08
                and self.shuttle_latched and travel>.127 and self.stack_on_fixture() and self.suction is None):
            self.pump_latched = True
            self.press_started_at = float(self.data.time)
            self.events.append("pump_stroke_engaged_ram")
        if self.press_started_at is not None:
            self.press_request = min(PRESS_STROKE_LIMIT_M,(self.data.time-self.press_started_at)*.011)
        self.data.ctrl[self.names["press_ram_slide"]] = self.press_request

    def step(self,targets=None,ticks=None):
        if self.simulation is not None:
            return self.simulation.step(targets)
        for name,value in (targets or {}).items():
            index = self.names[name]
            self.data.ctrl[index] = np.clip(value,*self.model.actuator_ctrlrange[index])
        update = self.update_centrifuge if self.goal == CENTRIFUGE else self.update_press
        for _ in range(self.physics_steps if ticks is None else ticks):
            update()
            mujoco.mj_step(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)

    def physiology(self):
        if self.goal == CENTRIFUGE:
            rotor = self.data.joint("z32_rotor_hinge")
            return {"tube_slot":self.well,**self.well_sample_state(),
                    "tube_in_rack":bool(self.bench_sample_seated()),"lid_rad":self.q("z32_lid_hinge"),
                    "rotor_rad":float(rotor.qpos[0]),"rotor_speed_rad_s":float(rotor.qvel[0]),
                    "rotor_running":self.rotor_t0 is not None and not self.rotor_finished and not self.rotor_canceled,
                    "rotor_finished":self.rotor_finished,"device_events":list(self.events),
                    "start_key_n":self.force_on("key_start"),"lid_key_n":self.force_on("key_lid"),
                    "start_key_m":self.q("key_start_slide"),"lid_key_m":self.q("key_lid_slide"),
                    "tube_vacuum_active":self.suction is not None,
                    "tube_vacuum_seals":list(self.suction_seals)}
        return {"nest_xyz":self.site("press_assembly_nest").xpos.tolist(),"stack_on_fixture":bool(self.stack_on_fixture()),
                "shuttle_m":self.q("press_shuttle_slide"),"shuttle_hand_n":self.force_on("press_shuttle"),
                "shuttle_latched":self.shuttle_latched,
                "pump_rad":self.q("press_pump_hinge"),
                "ram_m":self.q("press_ram_slide"),"pump_n":self.force_on("press_handle"),
                "device_events":list(self.events),"press_n":sum(self.contact_load(part,"press_upper_face") for part in self.objects),
                "press_touch_n":float(self.data.sensor("press_contact").data[0]),
                "suction_part":self.suction[0] if self.suction is not None else None,
                "vacuum_enabled":self.suction is not None or self.suction_request is not None,
                "suction_seals":list(self.suction_seals)}

    def render_state(self,row):
        if self.goal == CENTRIFUGE:
            indicator = self.model.geom("z32_indicator").id
            color = (.16,.7,.26,1) if row["rotor_running"] else (.31,.33,.33,1)
            self.model.geom_rgba[indicator] = color


class AdvancedLabSkills(LabSkills):
    def __init__(self,plant,seed):
        super().__init__(plant,seed)
        self.placed = []
        self.well_pick_frame = None

    def grasp_options(self,name):
        if name!="sample_tube":
            yield from super().grasp_options(name)
            return
        center,rotation = self.plant.pose(name)
        center = center-rotation[:,2]*.009
        approaches = (-UP,normalized((.34,0.,-.94)),-rotation[:,2]) if self.well_pick_frame is not None else (-UP,)
        for approach in approaches:
            for jaw in ((1.,0.,0.),(0.,1.,0.),(-1.,0.,0.),(0.,-1.,0.)):
                tool = orientation(approach,jaw)
                yield from self.tube_grasp_depths(name,center,tool)

    def tube_grasp_depths(self,name,center,tool):
        for offset in (.041,.038,.045,.050,.033):
            point = center-tool[:,2]*offset
            for q,_ in self.ik(point,tool,self.curr_q(),5):
                scratch = self.plant.scratch
                scratch.qpos[:] = self.data.qpos
                scratch.qpos[list(self.nodes.values())] = q
                for closure in (.32,.40,.47,.54,.63,.71):
                    for joint,target in self.plant.grip(closure,self.side).items():
                        scratch.joint(joint).qpos[0] = target
                    mujoco.mj_forward(self.model,scratch)
                    gaps = self.finger_distances(name,scratch)
                    if -.004 < min(gaps) <= max(gaps) < .003 and not self.forbidden(scratch,(name,)):
                        yield point,tool,closure,gaps
                        break
                break

    def grasp(self,name):
        if self.plant.goal == CENTRIFUGE:
            if self.well_pick_frame is not None:
                if self.plant.simulation is not None:
                    self.tick({"press_tool_slide": 0.},repeat=35)
                    cap = self.data.geom("ot_cap_collision")
                    axis = cap.xmat.reshape(3,3)[:,2]
                    center = cap.xpos + axis*self.model.geom(cap.id).size[1]
                    for direction in (normalized(axis-[.51,0.,0.]), normalized(axis-[.38,.22,0.]), axis):
                        try:
                            vacuum_grasp(self, name, center, direction)
                            return
                        except StageFailure as exc:
                            self.events.append({"phase":self.stage,"cap_seal_approach_rejected":str(exc)})
                    self.tick({"press_tool_slide": -.078},repeat=35)
                self.tick(self.plant.grip(0.,self.side),repeat=15)
                center,point,rotation,entry,release = self.well_pick_frame
                offset = rotation.T@(point-center)
                tilted = tuple(orientation(normalized((pitch,0.,-1.)),rotation[:,1]) for pitch in (.34,.52))
                orientations = (rotation,*tilted)
                for frame in orientations:
                    tool = self.data.geom("ot_cap_collision").xpos+frame@offset
                    try:
                        self.transfer_joints(entry,(name,))
                        self.plan_free_tool(tool-frame[:,2]*.028,frame,(name,),seed=release)
                        self.along(tool,frame,allowed=(name,),distance_step=.007,position_tolerance=.005)
                        self.close_grasp(name)
                        return
                    except StageFailure as exc:
                        self.events.append({"phase":self.stage,"recorded_well_approach_rejected":str(exc)})
                        self.held.pop(self.side,None)
                        self.tick(self.plant.grip(0.,self.side),repeat=12)
            return super().grasp(name)
        vacuum_grasp(self, name, self.plant.body(name).xpos+UP*PART_DIMENSIONS[name][1], UP)

    def ready_pick(self,name):
        if self.plant.suction is not None:
            return self.plant.suction[0] == name
        return self.plant.goal != CRIMP and self.plant.loaded_grip(name,self.side)

    def tracked(self,name,goal,*,allow=(),tol=.005,max_move=.031):
        for _ in range(16):
            if not self.ready_pick(name):
                if self.plant.goal != CENTRIFUGE or name not in {item[0] for item in self.held.values()}:
                    raise StageFailure(f"Lost tool contact on {name}")
                if not self.stabilize_grasp(name):
                    raise StageFailure(f"Could not recover bilateral grip on {name}")
            center,_ = self.plant.pose(name)
            delta = goal-center
            distance = np.linalg.norm(delta)
            if distance <= tol:
                return
            p,rotation = self.tcp()
            self.hold_transform(name)
            target = p+delta*min(1.,max_move/distance)
            stop_when = self.vacuum_loss_guard(name)
            slow = self.plant.goal == CENTRIFUGE and (stop_when is not None or max_move < .01)
            try:
                self.along(target,rotation,allowed=(name,*allow),distance_step=.012,position_tolerance=.010,
                           max_joint_step=.005 if slow else .018,
                           stop_when=stop_when if self.plant.goal == CENTRIFUGE else None)
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"cartesian_carry_rejected":str(exc)})
                self.plan_free_tool(target,rotation,(name,*allow),
                                    stop_when=stop_when if self.plant.goal == CENTRIFUGE else None)
            if stop_when is not None and stop_when():
                raise StageFailure(f"Vacuum contact lost while carrying {name}")
        raise StageFailure(f"{name} could not reach the placement waypoint at {goal.round(4).tolist()}")

    def lift(self,name):
        first = self.plant.body(name).xpos.copy()
        height = .083 if self.plant.goal == CENTRIFUGE else .043
        from_well = self.plant.goal == CENTRIFUGE and self.well_pick_frame is not None
        if from_well:
            guide = self.data.geom(f"z32_well_{self.plant.well}_wall_00")
            lip = guide.xpos[2]+self.model.geom(guide.id).size[2]
            well = self.plant.site(f"z32_well_{self.plant.well}").xpos
            exit_height = lip + TUBE_LENGTH + .006
            # Keep the measured shaft/guide intersection centered until its
            # lower end clears the lip. Reorienting inside the bore can jam it.
            for _ in range(30):
                center, rotation = self.plant.pose(name)
                if center[2] >= exit_height - .002:
                    break
                slope = rotation[:2,2] / max(.8, rotation[2,2])
                entry = center[:2] + (lip-center[2])*slope
                correction = well[:2]-entry
                rise = min(.007, exit_height-center[2])
                target = center + UP*rise
                target[:2] += rise*slope + np.clip(.40*correction, -.0013, .0013)
                try:
                    self.tracked(name,target,allow=("z32_rotor",),tol=.0018,max_move=.006)
                except StageFailure:
                    if not self.ready_pick(name):
                        raise
                    self.recenter_in_well(name, well, lip)
            else:
                raise StageFailure("Tube could not clear the measured rotor guide")
            center, _ = self.plant.pose(name)
            self.align_tube_upright(name,center,allow=("z32_rotor",))
            center[2] = max(exit_height, first[2]+height)
            self.tracked(name,center,allow=("z32_rotor",),tol=.003,max_move=.012)
        else:
            self.tracked(name,first+UP*height)
        if self.plant.body(name).xpos[2]-first[2] < height-.012:
            raise StageFailure(f"{name} did not lift under contact")

    def recenter_in_well(self, name, well, lip):
        center, rotation = self.plant.pose(name)
        slope = rotation[:2,2]/max(.8, rotation[2,2])
        correction = well[:2]-center[:2]-(lip-center[2])*slope
        limit = np.linalg.norm(correction)
        if limit < .0008:
            raise StageFailure("The centered tube has no feasible extraction path")
        for fraction, rise in ((1.,0.),(.65,0.),(.8,.001),(.55,.002)):
            target = center+UP*rise
            target[:2] += correction*min(fraction,.0045/limit)
            try:
                self.tracked(name,target,allow=("z32_rotor",),tol=.0008,max_move=.004)
                return
            except StageFailure:
                if not self.ready_pick(name):
                    raise
        raise StageFailure("The tube could not recenter inside the rotor guide")

    def align_tube_upright(self,name,goal_center,*,allow=()):
        center,rotation = self.plant.pose(name)
        if rotation[2,2] >= .9997:
            return
        correction = Rotation.align_vectors([UP],[rotation[:,2]])[0].as_matrix()
        tool,frame = self.tcp()
        self.along(goal_center+correction@(tool-center),correction@frame,
                   allowed=(name,*allow),distance_step=.007,position_tolerance=.008,
                   max_joint_step=.005 if self.plant.suction is not None else .018)
        if not self.ready_pick(name):
            raise StageFailure("Tube slipped while the gripper corrected its alignment")

    def place_lab(self,name,target):
        if self.plant.goal == CENTRIFUGE:
            to_well = target == "rotor_well"
            if self.plant.q("z32_lid_hinge")<ROTOR_OPEN:
                raise StageFailure("Tube insertion requires the lid to be open")
            well = self.plant.site(f"z32_well_{self.plant.well}").xpos.copy()
            rack = self.plant.site("sample_rack_seat").xpos.copy()
            lip = self.data.geom("z32_front_backing").xpos[2] + self.model.geom("z32_front_backing").size[2]
            crossing_z = lip + TUBE_LENGTH + .014
            access_xy = well[:2] + [-.033, -.047]
            inside_z = well[2] + .103
            access = np.array([*access_xy,inside_z])
            over_lip = np.array([*access_xy,crossing_z])
            above_well = np.array([*well[:2],inside_z])
            if to_well:
                pickup = self.plant.body(name).xpos.copy()
                raised = max(pickup[2],crossing_z)
                waypoints = (np.array([*pickup[:2],raised]),np.array([*access_xy,raised]),access,above_well)
            else:
                # Keep the tapered end above the full wall height before moving toward the rack.
                waypoints = (np.array([*well[:2],crossing_z]),over_lip,np.array([*rack[:2],crossing_z]))
            for waypoint in waypoints:
                self.tracked(name,waypoint,tol=.004)
            entry = self.curr_q().copy()
            if to_well:
                self.align_tube_upright(name,above_well,allow=("z32_rotor",))
            else:
                self.align_tube_upright(name,self.plant.body(name).xpos.copy())
            destination = well if to_well else rack
            supports = ("z32_rotor",) if to_well else ("ot_50ml_top_plate","ot_50ml_rack")
            if to_well:
                self.tracked(name,destination+UP*.004,allow=supports,tol=.0025,max_move=.014)
            else:
                self.lower_tube_to_rack(name, rack, supports)
            if to_well:
                point,rotation = self.tcp()
                cap = self.data.geom("ot_cap_collision").xpos.copy()
                self.well_pick_frame = cap,point,rotation,entry,self.curr_q().copy()
            self.release()
            self.tick(repeat=25)
            seated = self.plant.well_sample_seated() if to_well else self.plant.bench_sample_seated()
            if not seated:
                raise StageFailure(f"Tube was not seated on release at {target}")
            return
        support = self.plant.site("press_assembly_nest").xpos.copy()
        if self.placed:
            last = self.placed[-1]
            face = self.data.geom(f"{last}_body")
            support[:2] = self.plant.body("case_shell").xpos[:2]
            support[2] = face.xpos[2]+self.model.geom(face.id).size[2]
        goal = support+UP*(PART_DIMENSIONS[name][1]+.00065)
        initial = self.plant.body(name).xpos.copy()
        hover = max(goal[2]+.034,initial[2])
        paddle = self.data.geom("press_pump_paddle")
        handle = self.data.geom("press_grip")
        y = paddle.xpos[1]
        if initial[1] < y < goal[1]:
            paddle_top = paddle.xpos[2]+np.abs(paddle.xmat.reshape(3,3)[2])@self.model.geom(paddle.id).size
            radius,half = self.model.geom(handle.id).size[:2]
            handle_top = handle.xpos[2]+radius+abs(handle.xmat[8])*half
            clear = max(float(paddle_top),float(handle_top))+PART_DIMENSIONS[name][1]+.020
            far_side = np.array([goal[0],y+.052,clear])
            self.tracked(name,np.array([*initial[:2],clear]),tol=.003)
            self.tracked(name,far_side,tol=.003)
            self.tracked(name,np.array([*far_side[:2],hover]),tol=.003)
        self.tracked(name,np.array([*goal[:2],hover]),tol=.003)
        self.tracked(name,goal+UP*.004,allow=("press_insert",*self.placed),tol=.0018,max_move=.012)
        self.precision = True
        try:
            self.tracked(name,goal,allow=("press_insert",*self.placed),tol=.0006,max_move=.003)
        finally:
            self.precision = False
        self.release()
        part = self.plant.body(name)
        if np.linalg.norm(part.xpos[:2]-goal[:2])>.005 or part.xmat.reshape(3,3)[2,2]<.94:
            raise StageFailure(f"{name} did not settle aligned in the assembly fixture")
        self.placed.append(name)

    def lower_tube_to_rack(self, name, rack, supports):
        try:
            self.tracked(name,rack+UP*.083,tol=.004)
            self.tracked(name,rack+UP*.004,allow=supports,tol=.0025,max_move=.014)
            return
        except StageFailure as exc:
            if not self.ready_pick(name):
                raise
            self.events.append({"phase":self.stage,"fixed_wrist_rack_approach_rejected":str(exc)})
        _, initial = self.plant.pose(name)
        for yaw in (-30.,30.,-60.,60.,-95.,95.,145.,-145.):
            center, _ = self.plant.pose(name)
            rotation = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ initial
            self.hold_transform(name)
            _,offset,relative = self.held[self.side]
            tool_frame = rotation @ relative.T
            end = rack + UP*.004
            wrist = end - tool_frame @ offset
            allowed = (name,*supports)
            if not any(self.passage_ok(q,q,allowed) is None for q,_ in self.ik(wrist,tool_frame,self.curr_q(),7)):
                continue
            try:
                self.item_pose(name,center,rotation,allow=supports)
                self.tracked(name,end,allow=supports,tol=.0025,max_move=.010)
                return
            except StageFailure as exc:
                if not self.ready_pick(name):
                    raise
                self.events.append({"phase":self.stage,"rack_yaw_rejected":str(exc),"yaw_deg":yaw})
        raise StageFailure("No contact-preserving wrist orientation lowered the tube into its rack")

    def press_key(self,key):
        site = self.plant.site(f"z32_{key}_paddle_face")
        joint_axis = self.data.xaxis[self.model.joint(f"key_{key}_slide").id].copy()
        forward = normalized(joint_axis)
        locations = [site.xpos.copy()+value for value in (np.zeros(3),np.array([0.,.006,0.]),np.array([0.,-.006,0.]))]
        point,rot,body,facing = self.engage(f"z32_{key}_paddle",locations,forward,
            (forward,normalized(forward+np.array([.3,0,0])),normalized(forward+np.array([0,.3,0])), -UP),
            stand_off=.005,max_gap=.010)
        mark = len(self.plant.events)
        for distance in np.arange(.004,.017,.0015):
            self.along(point+forward*distance,rot,allowed=(body,),distance_step=.004,position_tolerance=.006)
            self.tick(repeat=4)
            if len(self.plant.events)>mark:
                break
        else:
            raise StageFailure(f"Physical {key} key did not trigger an instrument event")
        self.along(self.tcp()[0]-facing*.065,rot,allowed=(body,))
        self.tick(repeat=15)

    def toggle_lid(self,open_lid):
        if open_lid and self.plant.rotor_finished:
            # Use the same clearance posture as the first lid press, rather
            # than crossing the console directly from the start button.
            self.park_right_arm()
        self.press_key("lid")
        self.park_right_arm()
        self.tick(repeat=85)
        angle = self.plant.q("z32_lid_hinge")
        if (open_lid and angle<ROTOR_OPEN) or (not open_lid and angle>ROTOR_CLOSED):
            raise StageFailure(f"Lid ended at {angle:.3f} rad instead of {'open' if open_lid else 'closed'}")

    def wait_rotor(self):
        for _ in range(650):
            if self.plant.rotor_finished:
                return
            if not self.plant.well_sample_seated():
                raise StageFailure("Tube lost the indexed well during the centrifuge cycle")
            self.tick()
        raise StageFailure("Centrifuge did not stop within the program window")

    def transfer_cell(self):
        axis = self.data.xaxis[self.model.joint("press_shuttle_slide").id].copy()
        point = self.plant.site("shuttle_push_face").xpos.copy()
        _,rot,body,_ = self.engage("shuttle_push_tab",[point,point+UP*.006],axis,
                                  (normalized(axis+UP*.22),axis,normalized(axis-UP*.25)),
                                  rolls=(np.pi/2,-np.pi/2,0.,np.pi))
        line = self.tcp()[0].copy()
        stalled = 0
        for _ in range(90):
            progress = self.plant.q("press_shuttle_slide")
            if progress>.130:
                break
            # Reference the live fingertip. Approaching the tab can already
            # advance the shuttle, so an absolute lead can double count travel.
            origin = line + axis*(axis @ (self.tcp()[0]-line))
            lead = .004 + .00025*min(stalled,6)
            for fraction in (1.,.65,.40):
                target = origin + axis*min(lead*fraction,max(.001,.132-progress))
                try:
                    self.along(target,rot,allowed=(body,),distance_step=.004,position_tolerance=.008)
                    break
                except StageFailure as exc:
                    if fraction == .40:
                        raise
                    self.events.append({"phase":self.stage,"straight_push_rejected":str(exc)})
            stalled = stalled+1 if self.plant.q("press_shuttle_slide")-progress < .0005 else 0
            if stalled > 10:
                raise StageFailure(f"Shuttle stalled at {progress:.4f} m while pushing the tab")
        else:
            raise StageFailure("Shuttle did not seat under the press die")
        self.along(self.tcp()[0]-axis*.075,rot,allowed=(body,),position_tolerance=.016)
        self.park_right_arm()
        if (not self.plant.shuttle_latched or self.plant.q("press_shuttle_slide")<=.127
                or not self.plant.stack_on_fixture()):
            raise StageFailure("Assembly moved relative to the shuttle during feed into the die")

    def pump_press(self):
        point = self.plant.site("press_pump_paddle_face").xpos.copy()
        joint = self.model.joint("press_pump_hinge").id
        axis = self.data.xaxis[joint].copy()
        pivot = self.data.xanchor[joint].copy()
        locations = [point+np.array([x,y,0.]) for x,y in ((0,-.016),(0,.016),(-.008,-.015),(.008,-.015))]
        fronts = (-UP,*(normalized(v) for v in ((.8,0.,-.6),(.52,-.18,-.8),(0.,.4,-.9),(0.,-.4,-.9))))
        start,rotation,body,facing = self.engage("press_pump_paddle",locations,-UP,fronts,closure=.66,
                                               stand_off=.0028,max_gap=.008,pad_names=("press_suction_pad",))
        stopped = 0
        for _ in range(46):
            if self.plant.pump_latched:
                break
            current = self.plant.site("press_pump_paddle_face").xpos.copy()
            direction = .52*normalized(np.cross(axis,current-pivot))-.48*UP
            angle = self.plant.q("press_pump_hinge")
            self.along(start+current-point+direction*(.0062+.00045*min(stopped,6)),rotation,
                       allowed=(body,),distance_step=.004,position_tolerance=.006)
            stopped = stopped+1 if self.plant.q("press_pump_hinge")-angle < .004 else 0
            if stopped > 10:
                raise StageFailure(f"Pump handle stalled at {angle:.3f} rad under robot contact")
        else:
            raise StageFailure("The pump handle did not reach its operative travel under robot contact")
        for _ in range(230):
            self.tick()
            if all(row["press_n"] >= PRESS_MIN_N for row in self.rows[-15:]):
                break
        else:
            raise StageFailure("The die did not sustain the minimum component contact load")
        self.along(self.tcp()[0]-facing*.07,rotation,allowed=(body,),position_tolerance=.020)
        self.park_right_arm()

    def execute_plan(self,plan,trace):
        self.tick(repeat=65)
        self.parked = {side: np.array([self.plant.q(n) for n in self.plant.actuator_names if f"_arm_{side}_" in n])
                       for side in "rl"}
        handlers = {"grasp":lambda s:self.grasp(s["object"]),"lift":lambda s:self.lift(s["object"]),
                    "place_held":lambda s:self.place_lab(s["object"],s["target"]),"retreat":lambda s:self.retract_lab(),
                    "open_lid":lambda s:self.toggle_lid(True),"close_lid":lambda s:self.toggle_lid(False),
                    "start_centrifuge":lambda s:self.press_key("start"),"wait_centrifuge":lambda s:self.wait_rotor(),
                    "transfer_cell":lambda s:self.transfer_cell(),"pump_press":lambda s:self.pump_press()}
        for i,step in enumerate(plan["steps"]):
            self.select("r")
            name = step["skill"]
            self.mark(f"{i:02d}_{name}")
            trace.append({"step":step,"phase":self.stage,"start_tick":len(self.rows),"completed":False})
            handlers[name](step)
            trace[-1].update(end_tick=len(self.rows),completed=True)
        self.mark("settled")
        self.tick(repeat=48)
