"""Physical robot skills and instrument interlocks for the two advanced lab fixtures."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from advanced_lab_scene import CENTRIFUGE, CRIMP, PART_DIMENSIONS, ROTOR_WELL_RADIUS, TUBE_LENGTH
from controller import StageFailure, orientation
from lab_runner import LabPlant, LabSkills, UP, normalized
from lab_vacuum import vacuum_grasp
from o6_hand import O6_ACTIVE_SUFFIXES, is_o6_model, o6_coupled_qpos, o6_finger_loads, o6_poke_geom_name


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
                        and self.well_sample_seated() and not any(self.loaded_grip("sample_tube", s) for s in "rl")):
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

    def o6_tweezer_loads(self, object_body):
        ba = self.model.body("tweezers").id
        bb = self.model.body("tw_arm_b").id
        bo = self.model.body(object_body).id
        fa = 0.0
        fb = 0.0
        force = np.zeros(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.efc_address < 0:
                continue
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]
            if (b1 == bo and b2 == ba) or (b2 == bo and b1 == ba):
                mujoco.mj_contactForce(self.model, self.data, i, force)
                fa += abs(float(force[0]))
            elif (b1 == bo and b2 == bb) or (b2 == bo and b1 == bb):
                mujoco.mj_contactForce(self.model, self.data, i, force)
                fb += abs(float(force[0]))
        return [fa, fb]

    def finger_loads(self, object_body, side):
        if (self.goal == CRIMP and is_o6_model(self.actuator_names)
                and side == "r" and object_body not in {"tweezers", "tw_arm_b"}):
            hand_hold = sum(o6_finger_loads(self, "tweezers", side)) + sum(o6_finger_loads(self, "tw_arm_b", side))
            return self.o6_tweezer_loads(object_body) if hand_hold >= 0.5 else [0.0, 0.0]
        return super().finger_loads(object_body, side)

    def loaded_grip(self, object_body, side):
        if (self.goal == CRIMP and is_o6_model(self.actuator_names)
                and side == "r" and object_body not in {"tweezers", "tw_arm_b"}):
            return min(self.finger_loads(object_body, side)) >= 0.005
        return super().loaded_grip(object_body, side)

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
        self._o6_holding_tweezers = False
        self._o6_tw_rg = 1.05
        self._o6_tw_R_in_tcp = None
        self._o6_tw_tip_in_tcp = None
        self._o6_tw_R_use = None

    def _o6_hpose(self, ty, tp, ix, md, rg, pk):
        return {f"rh_{s}": v for s, v in zip(O6_ACTIVE_SUFFIXES, (ty, tp, ix, md, rg, pk))}

    def _o6_tw_tip_a(self):
        return self.plant.site("tw_tip_a").xpos.copy()

    def _o6_tw_tip_mid(self):
        return 0.5 * (self.plant.site("tw_tip_a").xpos + self.plant.site("tw_tip_b").xpos)

    def _o6_measure_tw_in_tcp(self):
        pt_w, Rt_w = self.tcp()
        R_tw_w = self.plant.body("tweezers").xmat.reshape(3, 3)
        p_tip_w = self._o6_tw_tip_a()
        self._o6_tw_R_in_tcp = Rt_w.T @ R_tw_w
        self._o6_tw_tip_in_tcp = Rt_w.T @ (p_tip_w - pt_w)
        return self._o6_tw_R_in_tcp, self._o6_tw_tip_in_tcp

    def _o6_tw_open_tips(self, rg_v=0.96):
        cmd = self._o6_hpose(1.32, 0.58, 1.52, 1.52, rg_v, rg_v)
        for _ in range(280):
            self.tick(cmd)
            if abs(self.plant.q("rh_ring_mcp_pitch") - rg_v) < 0.04 and abs(self.plant.q("rh_pinky_mcp_pitch") - rg_v) < 0.04:
                self.tick(cmd, repeat=12)
                break
        self._o6_tw_rg = rg_v

    def _o6_tw_close_on(self, name, target_n=8.5):
        for _ in range(120):
            self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, 1.02, 1.02))
            if self.plant.q("rh_ring_mcp_pitch") > 0.99:
                break
        for rg_v in np.linspace(1.04, 1.60, 71):
            self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, rg_v, rg_v), repeat=4)
            loads = self.plant.o6_tweezer_loads(name)
            if min(loads) >= target_n:
                if name == "case_shell":
                    rg_hold = min(1.60, rg_v + 0.09)
                else:
                    rg_hold = min(1.60, rg_v + (0.016 if name == "separator" else 0.030))
                self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, rg_hold, rg_hold), repeat=14)
                self._o6_tw_rg = rg_hold
                self._o6_tw_rg_base = rg_hold
                return True, rg_hold, self.plant.o6_tweezer_loads(name)
        self._o6_tw_rg = 1.60
        self._o6_tw_rg_base = 1.60
        return False, 1.60, self.plant.o6_tweezer_loads(name)

    def _o6_tw_tactile_hold(self, name, min_n=None):
        if self.precision and name != "case_shell":
            return
        thresh = (12.0 if name == "case_shell" else 1.5) if min_n is None else min_n
        rg_cap = 1.60 if name == "case_shell" else min(1.60, getattr(self, "_o6_tw_rg_base", self._o6_tw_rg) + 0.036)
        step = 0.015 if name == "case_shell" else 0.006
        for _ in range(3):
            if min(self.plant.o6_tweezer_loads(name)) >= thresh or self._o6_tw_rg >= rg_cap:
                break
            self._o6_tw_rg = min(rg_cap, self._o6_tw_rg + step)
            self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, self._o6_tw_rg, self._o6_tw_rg), repeat=8)

    def _o6_move_tw_tip_to(self, goal_tip, R_tw_goal, *, allow=(), tol=0.0008, max_move=0.022, pos_tol=0.008, jstep=0.010):
        R_tcp_goal = R_tw_goal @ self._o6_tw_R_in_tcp.T
        for _ in range(42):
            self.hold_transform("tweezers")
            cur_tip = self._o6_tw_tip_a()
            pt_w, _ = self.tcp()
            if np.linalg.norm(cur_tip - pt_w) > 0.22:
                raise StageFailure("O6 hand lost grip on tweezers during positioning")
            d = goal_tip - cur_tip
            dist = float(np.linalg.norm(d))
            if dist <= tol:
                return
            tgt_tcp = pt_w + d * min(1.0, max_move / dist)
            try:
                self.along(tgt_tcp, R_tcp_goal, allowed=("tweezers", "tw_arm_b", *allow),
                           distance_step=0.008, position_tolerance=pos_tol, max_joint_step=jstep)
            except StageFailure:
                self.plan_free_tool(tgt_tcp, R_tcp_goal, ("tweezers", "tw_arm_b", *allow), max_joint_delta=1.25)
        raise StageFailure(f"Tweezer tip did not reach {goal_tip.round(4).tolist()}")

    def _o6_move_tw_part_to(self, name, wp, *, allow=(), tol=0.0008, max_move=0.014, pos_tol=0.008, jstep=0.007, fallback=False):
        for _ in range(52):
            self._o6_tw_tactile_hold(name)
            if min(self.plant.o6_tweezer_loads(name)) < 0.005:
                self.tick(repeat=2)
                if min(self.plant.o6_tweezer_loads(name)) < 0.005:
                    raise StageFailure(f"Lost bilateral tweezer grip on {name}")
            self.hold_transform("tweezers")
            cp, _ = self.plant.pose(name)
            d = wp - cp
            dist = float(np.linalg.norm(d))
            if dist <= tol:
                return
            pt_w, rt_w = self.tcp()
            tgt_tcp = pt_w + d * min(1.0, max_move / dist)
            try:
                self.along(tgt_tcp, rt_w, allowed=("tweezers", "tw_arm_b", name, *allow),
                           distance_step=0.008, position_tolerance=pos_tol, max_joint_step=jstep)
            except StageFailure:
                if not fallback:
                    raise
                self.plan_free_tool(tgt_tcp, rt_w, ("tweezers", "tw_arm_b", name, *allow), max_joint_delta=1.25)
        raise StageFailure(f"Tweezer-held {name} did not reach {wp.round(4).tolist()}")

    def _o6_pickup_tweezers(self):
        """Autonomously pick the official battery-lab tweezers upright from the bench stand."""
        sc = self.plant.scratch
        tcp_id = self.model.site("tcp_r").id
        tid = self.model.geom("rh_thumb_distal_col_geom").id
        iid = self.model.geom("rh_index_distal_col_geom").id
        mid_id = self.model.geom("rh_middle_distal_col_geom").id
        R_vert = np.column_stack(([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]))
        sc.qpos[:] = self.data.qpos
        for k, v in o6_coupled_qpos(self._o6_hpose(1.32, 0.45, 1.25, 1.25, 0.00, 0.00), "r").items():
            sc.joint(k).qpos[0] = v
        mujoco.mj_forward(self.model, sc)
        tp0 = sc.site_xpos[tcp_id]
        tR0 = sc.site_xmat[tcp_id].reshape(3, 3)

        def mcenter(gid):
            m = self.model.mesh(int(self.model.geom(gid).dataid[0]))
            verts = self.model.mesh_vert[int(m.vertadr[0]):int(m.vertadr[0]) + int(m.vertnum[0])]
            w = verts @ sc.geom_xmat[gid].reshape(3, 3).T + sc.geom_xpos[gid]
            return (w.mean(axis=0) - tp0) @ tR0

        pocket = 0.5 * (mcenter(tid) + 0.5 * (mcenter(iid) + mcenter(mid_id)))
        pre_cmd = self._o6_hpose(1.32, 0.08, 0.75, 0.75, 0.00, 0.00)
        for _ in range(280):
            self.tick(pre_cmd)
            if abs(self.plant.q("rh_thumb_cmc_yaw") - 1.32) < 0.03 and abs(self.plant.q("rh_index_mcp_pitch") - 0.75) < 0.04:
                self.tick(pre_cmd, repeat=8)
                break
        tw_collar = self.data.geom("tw_grip_collar").xpos.copy() + UP * 0.006
        tip_z0 = float(self._o6_tw_tip_mid()[2])
        Rg_pick = Rotation.from_euler("z", -15.0, degrees=True).as_matrix() @ R_vert
        tp_g = tw_collar - Rg_pick @ pocket
        self.plan_free_tool(tp_g + UP * 0.085, Rg_pick, ())
        self.along(tp_g + UP * 0.035, Rg_pick, allowed=(), distance_step=0.008, position_tolerance=0.006)
        self.along(tp_g, Rg_pick, allowed=(), distance_step=0.005, position_tolerance=0.005)
        for frac in np.linspace(0.0, 1.0, 45)[1:]:
            self.tick(self._o6_hpose(1.32, 0.08 + 0.50 * frac, 0.75 + 0.77 * frac, 0.75 + 0.77 * frac, 0.00, 0.00), repeat=4)
        self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, 0.00, 0.00), repeat=20)
        pt, rt = self.tcp()
        self.along(pt + UP * 0.080, rt, allowed=("tweezers", "tw_arm_b", "world"), distance_step=0.008, max_joint_step=0.010)
        self.tick(repeat=12)
        if float(self._o6_tw_tip_mid()[2]) - tip_z0 < 0.055:
            raise StageFailure(f"O6 hand did not lift tweezers from stand (tip_z={self._o6_tw_tip_mid()[2]:.4f}, start={tip_z0:.4f})")
        self._o6_holding_tweezers = True
        self._o6_measure_tw_in_tcp()
        self.hold_transform("tweezers")

    def _o6_tweezer_grasp(self, name):
        if not self._o6_holding_tweezers:
            self._o6_pickup_tweezers()
        radius, _ = PART_DIMENSIONS[name]
        is_cup = name == "case_shell"
        self._o6_tw_open_tips(0.96)
        tw_R_in_tcp, tw_tip_in_tcp = self._o6_measure_tw_in_tcp()
        R_tw_vert = Rotation.from_euler("z", -90.0, degrees=True).as_matrix() @ Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
        v0 = -R_tw_vert @ (tw_R_in_tcp.T @ tw_tip_in_tcp)
        az0 = float(np.arctan2(v0[1], v0[0]))
        yaw_auto = float((np.deg2rad(-45.0) - az0 + np.pi) % (2 * np.pi) - np.pi)
        yaw_auto = float(np.clip(yaw_auto, np.deg2rad(10.0), np.deg2rad(65.0)))
        R_tw_use = Rotation.from_euler("z", yaw_auto).as_matrix() @ R_tw_vert
        self._o6_tw_R_use = R_tw_use
        pos = self.plant.body(name).xpos.copy()
        u_xy = np.array([R_tw_use[0, 1], R_tw_use[1, 1], 0.0])
        u_xy = u_xy / np.linalg.norm(u_xy)
        v_perp = np.array([-u_xy[1], u_xy[0], 0.0])
        z_grip = -0.0034 if is_cup else -0.0026
        tip_tgt = pos - u_xy * (radius + (0.00125 if is_cup else 0.00145)) + UP * z_grip
        mid_tip = tip_tgt + UP * 0.018
        if not self.placed and is_cup:
            cur_t = self._o6_tw_tip_a()
            self._o6_move_tw_tip_to(np.array([cur_t[0], cur_t[1], 1.005]), R_tw_use, allow=("world",), tol=0.004, max_move=0.045, jstep=0.008)
            self._o6_move_tw_tip_to(np.array([tip_tgt[0], tip_tgt[1], 1.005]), R_tw_use, allow=("world",), tol=0.003, max_move=0.045, jstep=0.008)
        else:
            cur_t = self._o6_tw_tip_a()
            self._o6_move_tw_tip_to(np.array([cur_t[0], cur_t[1], 1.055]), R_tw_use, allow=("press_insert", *self.placed), tol=0.004, max_move=0.055, jstep=0.007)
            if cur_t[1] > -0.30:
                self._o6_move_tw_tip_to(np.array([0.555, -0.220, 1.055]), R_tw_use, allow=("press_insert", *self.placed), tol=0.006, max_move=0.055, jstep=0.007)
            self._o6_move_tw_tip_to(np.array([0.585, -0.350, 1.055]), R_tw_use, allow=("press_insert", *self.placed), tol=0.006, max_move=0.055, jstep=0.007)
            self._o6_move_tw_tip_to(np.array([tip_tgt[0], tip_tgt[1], 1.055]), R_tw_use, allow=("press_insert", *self.placed), tol=0.003, max_move=0.055, jstep=0.007)
        self._o6_measure_tw_in_tcp()
        self._o6_move_tw_tip_to(mid_tip, R_tw_use, allow=(), tol=0.0010, max_move=0.025, jstep=0.008)
        self._o6_measure_tw_in_tcp()
        d_ab = self.plant.site("tw_tip_b").xpos - self.plant.site("tw_tip_a").xpos
        dz_ab = float(d_ab[2])
        d_perp = float(np.dot(d_ab, v_perp))
        tip_tgt_adj = tip_tgt - v_perp * (0.5 * d_perp) - UP * max(0.0, 0.5 * (dz_ab - 0.0010))
        self._o6_move_tw_tip_to(tip_tgt_adj, R_tw_use, allow=(name,), tol=0.0004, max_move=0.005, pos_tol=0.005, jstep=0.007)
        target_n = 18.0 if is_cup else (6.5 if name == "separator" else 8.5)
        hit, _, lc = self._o6_tw_close_on(name, target_n=target_n)
        if not hit or not self.plant.loaded_grip(name, self.side):
            raise StageFailure(f"O6 tweezers did not form bilateral grip on {name} (loads={lc})")

    def _o6_tweezer_lift(self, name):
        first = self.plant.body(name).xpos.copy()
        self.hold_transform("tweezers")
        pt, rt = self.tcp()
        lift_dz = 0.068 if name == "case_shell" else 0.075
        self.along(pt + UP * lift_dz, rt, allowed=("tweezers", "tw_arm_b", name), distance_step=0.008, max_joint_step=0.007)
        if self.plant.body(name).xpos[2] - first[2] < lift_dz - 0.015 or not self.plant.loaded_grip(name, self.side):
            raise StageFailure(f"Tweezer-held {name} did not lift under bilateral contact")

    def _o6_tweezer_place(self, name):
        _, half = PART_DIMENSIONS[name]
        is_cup = name == "case_shell"
        support = self.plant.site("press_assembly_nest").xpos.copy()
        if self.placed:
            last = self.placed[-1]
            face = self.data.geom(f"{last}_body")
            support[:2] = self.plant.body("case_shell").xpos[:2]
            support[2] = face.xpos[2] + self.model.geom(face.id).size[2]
        pl = self.plant.body(name).xpos.copy()
        self._o6_move_tw_part_to(name, np.array([pl[0], pl[1], 1.055]), tol=0.004, max_move=0.042, jstep=0.0065, fallback=True)
        if pl[0] < 0.560:
            self._o6_move_tw_part_to(name, np.array([0.585, -0.350, 1.055]), tol=0.006, max_move=0.042, jstep=0.0065, fallback=True)
            self._o6_move_tw_part_to(name, np.array([0.555, -0.220, 1.055]), tol=0.006, max_move=0.042, jstep=0.0065, fallback=True)
        self._o6_move_tw_part_to(name, np.array([support[0], support[1], 1.055]), tol=0.003, max_move=0.042, jstep=0.0065, fallback=True)
        self._o6_move_tw_part_to(name, np.array([support[0], support[1], support[2] + 0.040]),
                                 allow=("press_insert", *self.placed), tol=0.003, max_move=0.035, jstep=0.0065, fallback=True)
        t_b = float(np.rad2deg(np.arccos(np.clip(self.plant.pose(name)[1][2, 2], -1.0, 1.0))))
        if t_b > (4.5 if is_cup else 1.8):
            prev_t = t_b
            for _ in range(3):
                if min(self.plant.o6_tweezer_loads(name)) < 1.5:
                    break
                self.hold_transform("tweezers")
                cp, cr_m = self.plant.pose(name)
                if cr_m[2, 2] >= 0.9999:
                    break
                ax_c = np.cross(cr_m[:, 2], UP)
                sn2 = float(np.linalg.norm(ax_c))
                if sn2 < 1e-5:
                    break
                ang = min(np.deg2rad(2.5), float(np.arctan2(sn2, float(np.clip(cr_m[2, 2], -1.0, 1.0)))))
                Rf = Rotation.from_rotvec((ax_c / sn2) * ang).as_matrix()
                tn, fn = self.tcp()
                try:
                    self.along(cp + Rf @ (tn - cp), Rf @ fn, allowed=("tweezers", "tw_arm_b", name),
                               distance_step=0.004, position_tolerance=0.003, max_joint_step=0.005)
                except StageFailure:
                    break
                cur_t = float(np.rad2deg(np.arccos(np.clip(self.plant.pose(name)[1][2, 2], -1.0, 1.0))))
                if cur_t >= prev_t - 0.15:
                    break
                prev_t = cur_t
        self.precision = True
        if is_cup:
            desc_steps = (18, 12, 8, 5.2, 4.4)
        else:
            wall_top = self.plant.body("case_shell").xpos[2] + 0.0016
            tip_low = min(self.plant.site("tw_tip_a").xpos[2], self.plant.site("tw_tip_b").xpos[2])
            tip_drop = max(0.0028, float(self.plant.body(name).xpos[2] - tip_low))
            min_dz_mm = max(2.5, (wall_top + tip_drop + 0.0012 - support[2] - half) * 1000.0)
            desc_steps = tuple(d for d in (18, 12, 8, 6.5) if d > min_dz_mm + 0.4) + (round(min_dz_mm, 2),)
        try:
            for dz_mm in desc_steps:
                tgt = np.array([support[0], support[1], support[2] + half + dz_mm / 1000.0])
                try:
                    self._o6_move_tw_part_to(name, tgt, allow=("press_insert", *self.placed),
                                             tol=0.00025, max_move=0.006, pos_tol=0.005, jstep=0.006, fallback=False)
                except StageFailure:
                    p_now, r_now = self.plant.pose(name)
                    if (np.linalg.norm(p_now[:2] - support[:2]) < 0.0045
                            and p_now[2] <= support[2] + half + 0.008
                            and r_now[2, 2] > 0.90):
                        break
                    if min(self.plant.o6_tweezer_loads(name)) < 0.005:
                        raise
                    break
        finally:
            self.precision = False
        if not is_cup:
            unhooked = False
            for rg_rel in np.linspace(self._o6_tw_rg, 0.96, 42)[1:]:
                self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, rg_rel, rg_rel), repeat=2)
                if min(self.plant.o6_tweezer_loads(name)) < 1.2:
                    unhooked = True
                    self.hold_transform("tweezers")
                    pt_u, rt_u = self.tcp()
                    ab_xy = self.plant.site("tw_tip_b").xpos - self.plant.site("tw_tip_a").xpos
                    ab_xy[2] = 0.0
                    u_live = ab_xy / max(1e-6, float(np.linalg.norm(ab_xy)))
                    for k_u in (1, 2):
                        self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, 0.96, 0.96), repeat=1)
                        try:
                            self.along(pt_u - u_live * (0.0025 * k_u), rt_u,
                                       allowed=("tweezers", "tw_arm_b", name, "press_insert", *self.placed),
                                       distance_step=0.005, position_tolerance=0.010, max_joint_step=0.022)
                        except StageFailure:
                            pass
                    self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, 0.96, 0.96), repeat=25)
                    self._o6_tw_rg = 0.96
                    break
            if not unhooked:
                self._o6_tw_open_tips(0.96)
        else:
            self._o6_tw_open_tips(0.96)
        self.hold_transform("tweezers")
        pt, rt = self.tcp()
        ret_allow = ("tweezers", "tw_arm_b", name, "press_insert", *self.placed)
        for ret_wp in (pt + UP * 0.045, pt + np.array([0.0, -0.025, 0.085])):
            try:
                self.along(ret_wp, rt, allowed=ret_allow, distance_step=0.008, position_tolerance=0.016, max_joint_step=0.008)
            except StageFailure:
                p_cur, r_cur = self.tcp()
                self.along(p_cur + np.array([-0.012, -0.020, 0.040]), r_cur, allowed=ret_allow,
                           distance_step=0.008, position_tolerance=0.018, max_joint_step=0.008)
        self.tick(repeat=25)
        part = self.plant.body(name)
        rad = float(np.linalg.norm(part.xpos[:2] - self.plant.site("press_assembly_nest").xpos[:2]))
        if rad > 0.0055 or part.xmat.reshape(3, 3)[2, 2] < 0.96:
            raise StageFailure(f"{name} did not settle flat in the assembly fixture (rad={rad*1000:.2f} mm)")
        self.placed.append(name)

    def _o6_return_tweezers(self):
        """Autonomously seat the tweezers back upright into the bench stand and release cleanly."""
        self._o6_tw_open_tips(0.96)
        self._o6_measure_tw_in_tcp()
        R_ret = self._o6_tw_R_use
        stand_center = self.data.geom("tweezer_stand_base").xpos.copy()
        stand_center[2] = float(self.plant.site("tweezer_stand_seat").xpos[2])
        cur_t = self._o6_tw_tip_a()
        self._o6_move_tw_tip_to(np.array([cur_t[0], cur_t[1], 1.055]), R_ret,
                                allow=("press_insert", *self.placed), tol=0.004, max_move=0.055, jstep=0.007)
        self._o6_move_tw_tip_to(np.array([0.555, -0.220, 1.055]), R_ret,
                                allow=("press_insert", *self.placed), tol=0.006, max_move=0.055, jstep=0.007)
        self._o6_move_tw_tip_to(np.array([0.585, -0.350, 1.055]), R_ret,
                                allow=("press_insert", *self.placed), tol=0.006, max_move=0.055, jstep=0.007)
        # Narrow tips (~6 mm) so both blades seat smoothly inside the 26 x 20 mm stand cup at R_ret without wrist twist.
        self.tick(self._o6_hpose(1.32, 0.58, 1.52, 1.52, 1.44, 1.44), repeat=22)
        self._o6_measure_tw_in_tcp()
        half_span = 0.5 * (self.plant.site("tw_tip_b").xpos - self.plant.site("tw_tip_a").xpos)
        half_span[2] = 0.0
        tip_seat = stand_center - half_span
        self._o6_move_tw_tip_to(np.array([tip_seat[0], tip_seat[1], 1.055]), R_ret,
                                allow=("world",), tol=0.004, max_move=0.055, jstep=0.007)
        self._o6_measure_tw_in_tcp()
        self._o6_move_tw_tip_to(tip_seat + UP * 0.030, R_ret, allow=("world",), tol=0.003, max_move=0.025, jstep=0.008)
        open_cmd = self._o6_hpose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for _ in range(260):
            self.tick(open_cmd)
            if self.plant.q("rh_index_mcp_pitch") < 0.15 and self.plant.q("rh_thumb_cmc_pitch") < 0.10:
                self.tick(open_cmd, repeat=12)
                break
        pt, rt = self.tcp()
        self.along(pt + UP * 0.085, rt, allowed=("tweezers", "tw_arm_b", "world"), distance_step=0.008, position_tolerance=0.016)
        self.tick(repeat=20)
        self._o6_holding_tweezers = False
        self.held.pop(self.side, None)
        self.park_right_arm()

    def retract_lab(self):
        if self.plant.goal == CRIMP and is_o6_model(self.plant.actuator_names):
            if self._o6_holding_tweezers:
                if len(self.placed) >= len(PART_DIMENSIONS):
                    self._o6_return_tweezers()
                else:
                    self.tick(repeat=4)
                return
            self.park_right_arm()
            return
        super().retract_lab()

    def grasp_options(self,name):
        if name!="sample_tube":
            yield from super().grasp_options(name)
            return
        if is_o6_model(self.plant.actuator_names):
            yield from self.o6_tube_grasp_options(name)
            return
        center,rotation = self.plant.pose(name)
        center = center-rotation[:,2]*.009
        approaches = (-UP,normalized((.34,0.,-.94)),-rotation[:,2]) if self.well_pick_frame is not None else (-UP,)
        for approach in approaches:
            for jaw in ((1.,0.,0.),(0.,1.,0.),(-1.,0.,0.),(0.,-1.,0.)):
                tool = orientation(approach,jaw)
                yield from self.tube_grasp_depths(name,center,tool)

    def o6_tube_grasp_options(self, name):
        """Natural palm-down pronated right-hand cap pinch (palm down -Z, thumb inward +Y, wrist high above rack)."""
        cap = self.data.geom("ot_cap_collision").xpos.copy()
        # Verified try64 pronated forehand cap pinch: zero drops across all 15 steps, 1.7-5.5 deg lift tilt,
        # palm down (-Z), dorsal wrist camera up-forward, elbow naturally down near parked["r"].
        pocket = np.array([0.049, 0.013, -0.053], dtype=float)
        R_pronated = np.column_stack(([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]))
        q_comfort = self.parked[self.side] if hasattr(self, "parked") and self.side in self.parked else self.curr_q()
        comfort_w = np.array([1.2, 1.5, 1.2, 0.8, 0.7, 0.6, 0.5], dtype=float)
        profile = self._o6_grasp_profile(name)
        open_c = 0.15
        ranked = []
        for pitch_deg in (20.0, 30.0, 40.0):
            R_tilt = Rotation.from_euler("y", pitch_deg, degrees=True).as_matrix()
            for yaw_deg in (30.0, 15.0, 0.0, 45.0, 60.0):
                R = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ R_pronated @ R_tilt
                for dz in (0.010, 0.008, 0.012):
                    target = cap + np.array([0.0, 0.0, dz], dtype=float)
                    point = target - R @ pocket
                    best_q = None
                    best_score = float("inf")
                    for q, _ in self.ik(point, R, q_comfort, 10):
                        # Filter wrapped/hard-stop branches and pick the most natural elbow-down IK near q_comfort.
                        if abs(float(q[0])) > 2.2 or float(np.min(np.minimum(q - self.low, self.high - q))) < 0.18:
                            continue
                        scratch = self.plant.scratch
                        scratch.qpos[:] = self.data.qpos
                        scratch.qpos[list(self.nodes.values())] = q
                        self._set_scratch_grip(scratch, open_c, profile=profile)
                        mujoco.mj_forward(self.model, scratch)
                        if self.forbidden(scratch, (name,)) is not None:
                            continue
                        score = float(np.linalg.norm(comfort_w * (q - q_comfort)))
                        if score < best_score:
                            best_score = score
                            best_q = q.copy()
                    if best_q is None:
                        continue
                    scratch = self.plant.scratch
                    scratch.qpos[:] = self.data.qpos
                    scratch.qpos[list(self.nodes.values())] = best_q
                    self._set_scratch_grip(scratch, 0.72, profile=profile)
                    mujoco.mj_forward(self.model, scratch)
                    gaps = self.finger_distances(name, scratch)
                    if max(gaps) < .005 and self.forbidden(scratch, (name,)) is None:
                        ranked.append((best_score, pitch_deg, yaw_deg, dz, point, R, 0.72, gaps, best_q))
        ranked.sort(key=lambda item: item[0])
        for score, pitch_deg, yaw_deg, dz, point, R, closure, gaps, best_q in ranked:
            self._o6_grasp_seed = best_q.copy()
            self.events.append({
                "phase": self.stage,
                "o6_tube_candidate": {
                    "pitch_deg": pitch_deg, "yaw_deg": yaw_deg, "dz": dz,
                    "closure": closure, "comfort_cost": round(score, 3),
                    "gaps_mm": [round(g * 1000.0, 2) for g in gaps],
                },
            })
            yield point, R, closure, gaps

    def tube_grasp_depths(self,name,center,tool):
        for offset in (.041,.038,.045,.050,.033):
            point = center-tool[:,2]*offset
            for q,_ in self.ik(point,tool,self.curr_q(),5):
                scratch = self.plant.scratch
                scratch.qpos[:] = self.data.qpos
                scratch.qpos[list(self.nodes.values())] = q
                for closure in (.32,.40,.47,.54,.63,.71):
                    self._set_scratch_grip(scratch, closure)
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
                open_well = 0.15 if is_o6_model(self.plant.actuator_names) else 0.
                self.tick(self._grip_targets(open_well, profile=self._o6_grasp_profile(name)),repeat=18)
                center,point,rotation,entry,release = self.well_pick_frame
                if is_o6_model(self.plant.actuator_names):
                    # Natural palm-down pronated forehand re-grasp inside z32_well_1 (symmetric to 01_grasp):
                    # enter cleanly above the chamber via `entry`, then pinch the blue cap at dz=18 mm (above
                    # the teal guide sleeve rim) with verified balanced bilateral force (~[43,34]N) and <8 deg lift.
                    pocket = np.array([0.049, 0.013, -0.053], dtype=float)
                    R_pronated = np.column_stack(([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]))
                    well_allow = (name, "z32_rotor")
                    for pitch_deg, yaw_deg, dz in (
                        (24.0, 45.0, 0.018),
                        (24.0, 40.0, 0.018),
                        (24.0, 50.0, 0.018),
                        (22.0, 45.0, 0.018),
                    ):
                        rot_c = (Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
                                 @ R_pronated
                                 @ Rotation.from_euler("y", pitch_deg, degrees=True).as_matrix())
                        tool = (self.data.geom("ot_cap_collision").xpos.copy() + UP * dz) - rot_c @ pocket
                        try:
                            self.transfer_joints(entry, (name,))
                            self.plan_free_tool(tool + UP * .075, rot_c, well_allow, seed=entry)
                            self.along(tool, rot_c, allowed=well_allow, distance_step=.008, position_tolerance=.008)
                            self.close_grasp(name)
                            return
                        except StageFailure as exc:
                            self.events.append({"phase": self.stage, "o6_well_pinch_rejected": str(exc),
                                                "pitch_deg": pitch_deg, "yaw_deg": yaw_deg, "dz": dz})
                            self.held.pop(self.side, None)
                            self.tick(self._grip_targets(open_well, profile=self._o6_grasp_profile(name)), repeat=12)
                    raise StageFailure("No O6 pronated forehand grasp extracted sample_tube from rotor well")
                offset = rotation.T@(point-center)
                tilted = tuple(orientation(normalized((pitch,0.,-1.)),rotation[:,1]) for pitch in (.34,.52))
                for frame in (rotation, *tilted):
                    tool = self.data.geom("ot_cap_collision").xpos+frame@offset
                    try:
                        self.transfer_joints(entry,(name,))
                        self.plan_free_tool(tool - frame[:, 2] * .028,frame,(name,),seed=release)
                        self.along(tool,frame,allowed=(name,),distance_step=.007,position_tolerance=.005)
                        self.close_grasp(name)
                        return
                    except StageFailure as exc:
                        self.events.append({"phase":self.stage,"recorded_well_approach_rejected":str(exc)})
                        self.held.pop(self.side,None)
                        self.tick(self._grip_targets(0., profile=self._o6_grasp_profile(name)),repeat=12)
            if is_o6_model(self.plant.actuator_names):
                self.tick(self._grip_targets(0.15 if name == "sample_tube" else 0.05,
                                             profile=self._o6_grasp_profile(name)),
                          repeat=30 if name == "sample_tube" else 12)
            return super().grasp(name)
        if self.plant.goal == CRIMP and is_o6_model(self.plant.actuator_names):
            self._o6_tweezer_grasp(name)
            return
        vacuum_grasp(self, name, self.plant.body(name).xpos+UP*PART_DIMENSIONS[name][1], UP)

    def ready_pick(self,name):
        if self.plant.suction is not None:
            return self.plant.suction[0] == name
        if self.plant.goal == CRIMP and is_o6_model(self.plant.actuator_names):
            return self.plant.loaded_grip(name, self.side)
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
            stop_when = self.vacuum_loss_guard(name)
            is_o6_tube = is_o6_model(self.plant.actuator_names) and name == "sample_tube"
            slow = self.plant.goal == CENTRIFUGE and (stop_when is not None or max_move < .01)
            if is_o6_tube and not allow and (self.well_pick_frame is None or center[2] >= 1.065):
                # Keep the 50 mL tube visibly vertical throughout open-air transit (only once cleanly
                # above the centrifuge sleeve/rack rim so bottom tip never clips a bore lip while leveling).
                _, tube_rot = self.plant.pose(name)
                thresh = 0.992 if self.well_pick_frame is not None else 0.9982
                if 0.90 < tube_rot[2, 2] < thresh:
                    try:
                        self.align_tube_upright(name, center)
                        center, _ = self.plant.pose(name)
                        delta = goal - center
                        distance = np.linalg.norm(delta)
                        if distance <= tol:
                            return
                        p, rotation = self.tcp()
                        self.hold_transform(name)
                    except StageFailure as exc:
                        self.events.append({"phase": self.stage, "o6_transit_align_skipped": str(exc)})
            step_move = min(max_move, .012 if self.well_pick_frame is not None else .022) if (is_o6_tube and not allow) else max_move
            target = p + delta * min(1., step_move / distance)
            try:
                pos_tol = .018 if (is_o6_model(self.plant.actuator_names) and allow) else .010
                self.along(target,rotation,allowed=(name,*allow),distance_step=.012,position_tolerance=pos_tol,
                           max_joint_step=.005 if slow else (.007 if (is_o6_tube and self.well_pick_frame is not None) else (.011 if is_o6_tube else .018)),
                           stop_when=stop_when if self.plant.goal == CENTRIFUGE else None)
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"cartesian_carry_rejected":str(exc)})
                if is_o6_tube:
                    # Never allow unconstrained BiRRT elbow-branch flips while carrying sample_tube;
                    # only allow tight local joint clearance (<=0.45 rad), else let caller apply smooth yaw relief.
                    self.plan_free_tool(target,rotation,(name,*allow),
                                        stop_when=stop_when if self.plant.goal == CENTRIFUGE else None,
                                        max_joint_delta=0.45)
                else:
                    self.plan_free_tool(target,rotation,(name,*allow),
                                        stop_when=stop_when if self.plant.goal == CENTRIFUGE else None)
            if stop_when is not None and stop_when():
                raise StageFailure(f"Vacuum contact lost while carrying {name}")
        raise StageFailure(f"{name} could not reach the placement waypoint at {goal.round(4).tolist()}")

    def lift(self,name):
        if self.plant.goal == CRIMP and is_o6_model(self.plant.actuator_names):
            self._o6_tweezer_lift(name)
            return
        first = self.plant.body(name).xpos.copy()
        height = .083 if self.plant.goal == CENTRIFUGE else .043
        from_well = self.plant.goal == CENTRIFUGE and self.well_pick_frame is not None
        if from_well:
            guide = self.data.geom(f"z32_well_{self.plant.well}_wall_00")
            lip = guide.xpos[2]+self.model.geom(guide.id).size[2]
            well = self.plant.site(f"z32_well_{self.plant.well}").xpos
            exit_height = lip + TUBE_LENGTH + .006
            if is_o6_model(self.plant.actuator_names):
                # Bore-centered vertical extraction with O6 pronated forehand well_pinch_tucked:
                # keep tube centered on well[:2] so the barrel rises cleanly out of z32_well_1 without wedging.
                goal_z = max(exit_height, first[2] + height)
                for step_i in range(28):
                    center, _ = self.plant.pose(name)
                    if center[2] >= goal_z - .003:
                        break
                    rise = min(.008, goal_z - center[2])
                    target_up = np.array([well[0], well[1], center[2] + rise])
                    self.tracked(name, target_up, allow=("z32_rotor",), tol=.004, max_move=.008)
                else:
                    if self.plant.pose(name)[0][2] < exit_height - .010:
                        raise StageFailure("Tube could not clear the measured rotor guide")
                self.hold_transform(name)
                if self.plant.body(name).xpos[2] - first[2] < height - .012:
                    raise StageFailure(f"{name} did not lift under contact")
                return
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
            if self.plant.goal == CENTRIFUGE:
                supports = ("ot_50ml_top_plate", "ot_50ml_rack")
                rack_xy = self.plant.site("sample_rack_seat").xpos[:2]
                # Lift straight upward centered on the rack hole so the barrel rises vertical (1.7-5.5 deg in try64).
                for step_i in range(18):
                    center, _ = self.plant.pose(name)
                    if center[2] >= first[2] + height - .004:
                        break
                    if step_i == 4 and is_o6_model(self.plant.actuator_names):
                        from o6_hand import o6_grip_targets
                        target_85 = o6_grip_targets(0.85, side=self.side, profile=self._o6_active_profile or "well_pinch_tucked")
                        cur_ctrl = {k: float(self.plant.data.ctrl[self.plant.names[k]]) for k in target_85}
                        for alpha in np.linspace(0.0, 1.0, 6)[1:]:
                            cmd = {k: max(cur_ctrl[k], cur_ctrl[k] * (1.0 - alpha) + target_85[k] * alpha) for k in target_85}
                            self.tick(cmd, repeat=3)
                    rise = min(.008, first[2] + height - center[2])
                    target_up = np.array([rack_xy[0], rack_xy[1], center[2] + rise]) if is_o6_model(self.plant.actuator_names) else center + UP * rise
                    self.tracked(name, target_up, allow=supports, tol=.004, max_move=.008)
            else:
                self.tracked(name, first + UP * height)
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
        axis = np.cross(rotation[:, 2], UP)
        sin_a = float(np.linalg.norm(axis))
        if sin_a < 1e-6:
            return
        ang = float(np.arctan2(sin_a, float(rotation[2, 2])))
        correction = Rotation.from_rotvec((axis / sin_a) * ang).as_matrix()
        tool,frame = self.tcp()
        self.along(goal_center+correction@(tool-center),correction@frame,
                   allowed=(name,*allow),distance_step=.007,position_tolerance=.008,
                   max_joint_step=.005 if self.plant.suction is not None else (.010 if (is_o6_model(self.plant.actuator_names) and self.well_pick_frame is not None) else .018))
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
                if is_o6_model(self.plant.actuator_names):
                    # With palm-down pronated well_pinch, ring/pinky sit ~48 mm above the cap; transit cleanly above rack.
                    crossing_z = max(crossing_z, rack[2] + .085)
                    over_lip = np.array([*access_xy, crossing_z])
                waypoints = (np.array([*well[:2],crossing_z]),over_lip,np.array([*rack[:2],crossing_z]))
            for wi, waypoint in enumerate(waypoints):
                wp_max = .008 if (is_o6_model(self.plant.actuator_names) and not to_well and wi == 0) else .031
                self.tracked(name,waypoint,tol=.004,max_move=wp_max)
            entry = self.curr_q().copy()
            if to_well:
                self.align_tube_upright(name,above_well,allow=("z32_rotor",))
            elif is_o6_model(self.plant.actuator_names):
                try:
                    self.align_tube_upright(name,self.plant.body(name).xpos.copy())
                except StageFailure as exc:
                    self.events.append({"phase":self.stage,"o6_pre_rack_align_skipped":str(exc)})
            else:
                self.align_tube_upright(name,self.plant.body(name).xpos.copy())
            destination = well if to_well else rack
            supports = ("z32_rotor",) if to_well else ("ot_50ml_top_plate","ot_50ml_rack")
            if to_well:
                self.lower_tube_to_well(name, well, above_well, supports)
            else:
                self.lower_tube_to_rack(name, rack, supports)
            if to_well:
                point,rotation = self.tcp()
                cap = self.data.geom("ot_cap_collision").xpos.copy()
                self.well_pick_frame = cap,point,rotation,entry,self.curr_q().copy()
            self.release()
            if is_o6_model(self.plant.actuator_names) and to_well:
                # Lift open hand cleanly 35 mm above cap so relaxed fingers clear the cap rim as the tube seats.
                p_rel, r_rel = self.tcp()
                try:
                    self.along(p_rel + UP * .035, r_rel, allowed=(name, *supports), distance_step=.010)
                except StageFailure:
                    pass
            self.tick(repeat=40 if is_o6_model(self.plant.actuator_names) else 25)
            seated = self.plant.well_sample_seated() if to_well else self.plant.bench_sample_seated()
            if not seated:
                raise StageFailure(f"Tube was not seated on release at {target}")
            return
        if is_o6_model(self.plant.actuator_names):
            self._o6_tweezer_place(name)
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

    def lower_tube_to_well(self, name, well, above_well, supports):
        end = well + UP * .004
        if not is_o6_model(self.plant.actuator_names):
            self.tracked(name, end, allow=supports, tol=.0025, max_move=.014)
            return
        # With palm-down pronated O6 grip, the hand sits above the cap and can lower the tube all the way
        # onto the z32_well_1 seat (well + 4 mm) so the conical tip is already seated before release.
        for dz_well in (.004, .012, .018, .035):
            guided_release = well + UP * dz_well
            try:
                self.tracked(name, guided_release, allow=supports, tol=.0035, max_move=.014)
                self.align_tube_upright(name, self.plant.body(name).xpos.copy(), allow=supports)
                return
            except StageFailure as exc:
                if not self.ready_pick(name):
                    raise
                self.events.append({"phase": self.stage, "o6_well_fixed_wrist_rejected": str(exc), "dz_well": dz_well})
        guided_release = well + UP * .060
        # If the initial carry wrist yaw brushes torso/reach limits over z32_well_1, rotate the symmetric upright tube
        # smoothly in small Cartesian steps around world Z (strictly along(), NEVER unconstrained BiRRT/plan_free_tool)
        # to pull arm_r_link2 outward from body_link5 while keeping the tube dead-center inside the head camera FOV.
        _, initial = self.plant.pose(name)
        for yaw in (20., 35., 50., -20., -35., 65., -50.):
            center, cur_rot = self.plant.pose(name)
            hover = np.array([*well[:2], max(center[2], above_well[2])])
            target_rot = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ initial
            rel_rotvec = Rotation.from_matrix(target_rot @ cur_rot.T).as_rotvec()
            steps = max(2, int(np.ceil(np.linalg.norm(rel_rotvec) / np.deg2rad(10.0))))
            try:
                self.hold_transform(name)
                _, offset, relative = self.held[self.side]
                for si in range(1, steps + 1):
                    step_rot = Rotation.from_rotvec(rel_rotvec * (si / steps)).as_matrix() @ cur_rot
                    tool_rot = step_rot @ relative.T
                    goal_tcp = hover - tool_rot @ offset
                    self.along(goal_tcp, tool_rot, allowed=(name, *supports),
                               distance_step=.010, position_tolerance=.014, max_joint_step=.014)
                self.hold_transform(name)
                self.tracked(name, guided_release, allow=supports, tol=.0035, max_move=.014)
                self.align_tube_upright(name, self.plant.body(name).xpos.copy(), allow=supports)
                return
            except StageFailure as exc:
                if not self.ready_pick(name):
                    raise
                self.events.append({"phase": self.stage, "o6_well_yaw_retry": str(exc), "yaw_deg": yaw})
        raise StageFailure("No contact-preserving O6 wrist orientation lowered the tube into the rotor well")

    def lower_tube_to_rack(self, name, rack, supports):
        if is_o6_model(self.plant.actuator_names):
            # Guide the conical bottom tip directly into the 30 mm Opentrons rack bore first,
            # then center the cap over rack_seat as the bore guides the barrel upright.
            self.tracked(name, rack + UP * .083, tol=.004)
            try:
                self.align_tube_upright(name, self.plant.body(name).xpos.copy(), allow=supports)
            except StageFailure as exc:
                self.events.append({"phase": self.stage, "o6_rack_align_skipped": str(exc)})
            _, rot_now = self.plant.pose(name)
            if rot_now[2, 2] < .992:
                tip_shift = rot_now[:2, 2] * TUBE_LENGTH
                tip_above = np.array([rack[0] + tip_shift[0], rack[1] + tip_shift[1], rack[2] + .083])
                tip_enter = np.array([rack[0] + tip_shift[0] * .55, rack[1] + tip_shift[1] * .55, rack[2] + .042])
                for wp in (tip_above, tip_enter):
                    try:
                        self.tracked(name, wp, allow=supports, tol=.004, max_move=.014)
                    except StageFailure as exc:
                        if not self.ready_pick(name):
                            raise
                        self.events.append({"phase": self.stage, "o6_rack_tip_guide_retry": str(exc)})
            for dz_target in (.008, .025, .040):
                try:
                    self.tracked(name, rack + UP * dz_target, allow=supports, tol=.0035, max_move=.014)
                    return
                except StageFailure as exc:
                    if not self.ready_pick(name):
                        raise
                    self.events.append({"phase": self.stage, "o6_rack_lower_retry": str(exc), "dz_target": dz_target})
            return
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
        try:
            site = self.plant.site(f"z32_{key}_paddle_face")
            target_geom = f"z32_{key}_paddle"
            native_button = False
        except KeyError:
            site = self.plant.site(f"key_{key}_face")
            target_geom = f"key_{key}_cap"
            native_button = True
        joint_axis = self.data.xaxis[self.model.joint(f"key_{key}_slide").id].copy()
        forward = normalized(joint_axis)
        spread = .002 if native_button else .006
        locations = [site.xpos.copy()+value for value in (np.zeros(3),np.array([0.,spread,0.]),np.array([0.,-spread,0.]))]
        engage_kwargs = {}
        fronts = (forward, normalized(forward + np.array([.3, 0, 0])), normalized(forward + np.array([0, .3, 0])), -UP)
        if is_o6_model(self.plant.actuator_names):
            # Restrict O6 finger press strictly to natural front-approach palm-down / dorsal-up poses
            # (NEVER overhead -UP reverse-wrist pokes or inverted +pi/2 backhand rolls).
            fronts = (
                forward,
                normalized(forward + np.array([0.0, -0.22, -0.10])),
                normalized(forward + np.array([0.0, -0.36, -0.16])),
                normalized(forward - UP * 0.20),
                normalized(forward - UP * 0.34),
                normalized(forward + np.array([0.3, 0.0, 0.0])),
            )
            engage_kwargs = {
                "profile": "poke_index",
                "pad_names": (o6_poke_geom_name(self.side),),
                "rolls": (-np.pi / 2, -np.pi / 3, -2 * np.pi / 3, -np.pi / 4, -3 * np.pi / 4),
                "approach_distance": .026 if native_button else .045,
            }
        point,rot,body,facing = self.engage(target_geom,locations,forward,
            fronts,
            stand_off=.005,max_gap=.010,**engage_kwargs)
        press_allowed = (body, "z32hk", "key_start" if key == "lid" else "key_lid") if native_button else (body,)
        mark = len(self.plant.events)
        for distance in np.arange(.003,.017,.0015):
            self.along(point+forward*distance,rot,allowed=press_allowed,distance_step=.003 if native_button else .004,
                       position_tolerance=.005 if native_button else .006)
            self.tick(repeat=4)
            if len(self.plant.events)>mark:
                break
        else:
            raise StageFailure(f"Physical {key} key did not trigger an instrument event")
        p_now = self.tcp()[0]
        for retreat in (
            p_now - facing * .065,
            p_now - facing * .035,
            p_now - facing * .025 + UP * .035,
            p_now + UP * .045,
        ):
            try:
                self.along(retreat, rot, allowed=press_allowed)
                break
            except StageFailure:
                if retreat is not None:
                    continue
        else:
            raise StageFailure(f"Could not retreat after pressing {key} key")
        self.tick(repeat=15)
        if native_button and key == "start" and hasattr(self, "park_right_arm") and self.home_ctrl is not None:
            self.park_right_arm()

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
        if is_o6_model(self.plant.actuator_names):
            _, rot, body, _ = self.engage(
                "shuttle_push_tab",
                [point + UP * .002, point + UP * .006, point - UP * .002],
                axis,
                (normalized(axis - UP * .28), normalized(axis - UP * .15), axis),
                closure=.86,
                stand_off=.003,
                max_gap=.009,
                pad_names=(o6_poke_geom_name(self.side),),
                rolls=(-np.pi / 2, -np.pi / 2 + .25, -np.pi / 2 - .25, -np.pi / 3),
                profile="poke_index",
            )
        else:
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
        retreat_vec = self.tcp()[0] - axis * .075 + (UP * .020 if is_o6_model(self.plant.actuator_names) else np.zeros(3))
        self.along(retreat_vec,rot,allowed=(body,),position_tolerance=.016)
        self.park_right_arm()
        if (not self.plant.shuttle_latched or self.plant.q("press_shuttle_slide")<=.127
                or not self.plant.stack_on_fixture()):
            raise StageFailure("Assembly moved relative to the shuttle during feed into the die")

    def pump_press(self):
        if is_o6_model(self.plant.actuator_names):
            # Natural palm-down O6 palm_press directly on native black rubber press_grip (no fake paddle!).
            self.tick(self.plant.grip(.80, self.side, profile="palm_press"), repeat=16)
            R_pronated = np.column_stack(([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]))
            R_press = (Rotation.from_euler("z", 10.0, degrees=True).as_matrix()
                       @ R_pronated
                       @ Rotation.from_euler("y", 18.0, degrees=True).as_matrix())
            sc = self.plant.scratch
            sc.qpos[:] = self.data.qpos
            for k, v in o6_coupled_qpos(self.plant.grip(.80, self.side, profile="palm_press"), self.side).items():
                sc.joint(k).qpos[0] = v
            mujoco.mj_forward(self.model, sc)
            tcp_id = self.model.site(f"tcp_{self.side}").id
            tp = sc.site_xpos[tcp_id]
            tR = sc.site_xmat[tcp_id].reshape(3, 3)
            pad_id = self.model.geom(f"{self.side}h_middle_proximal_col_geom").id
            mesh = self.model.mesh(int(self.model.geom(pad_id).dataid[0]))
            verts = self.model.mesh_vert[int(mesh.vertadr[0]):int(mesh.vertadr[0]) + int(mesh.vertnum[0])]
            w = verts @ sc.geom_xmat[pad_id].reshape(3, 3).T + sc.geom_xpos[pad_id]
            world_rel = ((w - tp) @ tR) @ R_press.T
            bot_mask = world_rel[:, 2] <= world_rel[:, 2].min() + 0.002
            pad_offset_world = world_rel[bot_mask].mean(axis=0)
            grip_pos = self.data.geom("press_grip").xpos.copy()
            joint = self.model.joint("press_pump_hinge").id
            p_axis = self.data.xaxis[joint].copy()
            pivot = self.data.xanchor[joint].copy()
            start = (grip_pos + UP * .016) - pad_offset_world
            q_comfort = self.parked[self.side] if hasattr(self, "parked") and self.side in self.parked else self.curr_q()
            best_q = None
            best_sc = float("inf")
            for q, _ in self.ik(start + UP * .045, R_press, q_comfort, 10):
                if abs(float(q[0])) > 2.2 or float(np.min(np.minimum(q - self.low, self.high - q))) < 0.12:
                    continue
                s = float(np.linalg.norm(q - q_comfort))
                if s < best_sc:
                    best_sc, best_q = s, q.copy()
            self.plan_free_tool(start + UP * .055, R_press, (), seed=best_q)
            self.along(start, R_press, allowed=("press_handle",), distance_step=.006, position_tolerance=.006)
            stopped = 0
            for _ in range(60):
                if self.plant.pump_latched:
                    break
                cur = self.data.geom("press_grip").xpos.copy()
                direction = .52 * normalized(np.cross(p_axis, cur - pivot)) - .48 * UP
                angle = self.plant.q("press_pump_hinge")
                self.along(self.tcp()[0] + direction * (.007 + .0005 * min(stopped, 6)),
                           R_press, allowed=("press_handle",), distance_step=.004, position_tolerance=.008)
                stopped = stopped + 1 if self.plant.q("press_pump_hinge") - angle < .004 else 0
                if stopped > 12:
                    raise StageFailure(f"Pump handle stalled at {angle:.3f} rad under O6 palm contact")
            else:
                raise StageFailure("The pump handle did not reach its operative travel under O6 contact")
            for _ in range(230):
                self.tick()
                if all(row["press_n"] >= PRESS_MIN_N for row in self.rows[-15:]):
                    break
            else:
                raise StageFailure("The die did not sustain the minimum component contact load")
            self.along(self.tcp()[0] + UP * .075, R_press, allowed=("press_handle",), position_tolerance=.020)
            self.park_right_arm()
            return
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
            self.select((step.get("arm") or "right")[0])
            name = step["skill"]
            self.mark(f"{i:02d}_{name}")
            trace.append({"step":step,"phase":self.stage,"start_tick":len(self.rows),"completed":False})
            handlers[name](step)
            trace[-1].update(end_tick=len(self.rows),completed=True)
        self.mark("settled")
        self.tick(repeat=48)
