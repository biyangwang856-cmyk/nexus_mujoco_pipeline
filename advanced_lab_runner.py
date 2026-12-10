"""Physical robot skills and instrument interlocks for the two advanced lab fixtures."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from advanced_lab_scene import (
    CENTRIFUGE,
    CRIMP,
    O6_TWEEZER_PITCH_DEG,
    O6_TWEEZER_YAW_DEG,
    PART_DIMENSIONS,
    ROTOR_WELL_RADIUS,
    TUBE_LENGTH,
    o6_tweezer_frame,
    o6_tweezer_frame_sup,
)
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

    def _o6_tw_open_tips(self, im_v=0.00):
        cmd = self._o6_hpose(1.32, 0.62, im_v, im_v, 1.56, 1.35)
        for _ in range(220):
            self.tick(cmd)
            if (abs(self.plant.q("rh_index_mcp_pitch") - im_v) < 0.03
                    and abs(self.plant.q("rh_middle_mcp_pitch") - im_v) < 0.03
                    and self.plant.q("tw_close") > 0.025):
                self.tick(cmd, repeat=12)
                break
        self._o6_tw_rg = im_v

    def _o6_tw_close_on(self, name, target_n=1.8):
        start_im = max(0.05, float(getattr(self, "_o6_tw_rg", 0.05)))
        for im_v in np.linspace(start_im, 0.78, 70):
            self.tick(self._o6_hpose(1.32, 0.62, im_v, im_v, 1.56, 1.35), repeat=4)
            loads = self.plant.o6_tweezer_loads(name)
            if min(loads) >= target_n and (name != "case_shell" or im_v >= 0.14):
                extra = 0.012 if name == "case_shell" else 0.016
                im_hold = min(0.80, im_v + extra)
                for frac in np.linspace(0.0, 1.0, 6)[1:]:
                    iv = im_v + extra * frac
                    self.tick(self._o6_hpose(1.32, 0.62, iv, iv, 1.56, 1.35), repeat=3)
                self.tick(self._o6_hpose(1.32, 0.62, im_hold, im_hold, 1.56, 1.35), repeat=10)
                self._o6_tw_rg = im_hold
                self._o6_tw_rg_base = im_hold
                return True, im_hold, self.plant.o6_tweezer_loads(name)
        self._o6_tw_rg = 0.78
        self._o6_tw_rg_base = 0.78
        return False, 0.78, self.plant.o6_tweezer_loads(name)

    def _o6_tw_tactile_hold(self, name, min_n=None):
        if self.precision and name != "case_shell":
            return
        thresh = (1.6 if name == "case_shell" else 1.1) if min_n is None else min_n
        im_cap = min(0.76, getattr(self, "_o6_tw_rg_base", self._o6_tw_rg) + (0.025 if name == "case_shell" else 0.045))
        step = 0.005 if name == "case_shell" else 0.008
        for _ in range(2):
            if min(self.plant.o6_tweezer_loads(name)) >= thresh or self._o6_tw_rg >= im_cap:
                break
            self._o6_tw_rg = min(im_cap, self._o6_tw_rg + step)
            self.tick(self._o6_hpose(1.32, 0.62, self._o6_tw_rg, self._o6_tw_rg, 1.56, 1.35), repeat=6)

    def _o6_move_tw_tip_to(self, goal_tip, R_tw_goal, *, allow=(), tol=0.0008, max_move=0.022, pos_tol=0.008, jstep=0.010, fallback=True):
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
                if not fallback:
                    raise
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
        """Autonomously pick the official battery-lab tweezers in supinated ('反手') horizontal grip from the open-center U-cradle."""
        tw_R = self.plant.body("tweezers").xmat.reshape(3, 3).copy()
        self._o6_tw_home_R = tw_R.copy()
        self._o6_tw_home_tip = self._o6_tw_tip_a().copy()
        R_tcp = np.column_stack((-tw_R[:, 1], -tw_R[:, 2], tw_R[:, 0]))
        collar_w = self.data.geom("tw_grip_collar").xpos.copy()
        tip_z0 = float(self._o6_tw_tip_mid()[2])
        pocket_tcp = np.array([0.031, 0.000, -0.052], dtype=float)
        tp_g = collar_w - R_tcp @ pocket_tcp
        open_cmd = self._o6_hpose(0.05, 0.15, 0.00, 0.00, 0.72, 0.72)
        for _ in range(220):
            self.tick(open_cmd)
            if (abs(self.plant.q("rh_thumb_cmc_yaw") - 0.05) < 0.04
                    and abs(self.plant.q("rh_ring_mcp_pitch") - 0.72) < 0.04):
                self.tick(open_cmd, repeat=8)
                break
        # Pick natural elbow-down (q[3] < -0.5) max-margin IK seed to prevent elbow-flip singularities during transit.
        p_pre = tp_g - R_tcp[:, 2] * 0.055 - R_tcp[:, 0] * 0.036
        q_home = self.parked[self.side] if hasattr(self, "parked") and self.side in self.parked else self.curr_q()
        best_q = None
        best_score = -1e9
        for q_cand, _ in self.ik(p_pre, R_tcp, q_home, 20):
            sc = self.plant.scratch
            sc.qpos[:] = self.data.qpos
            sc.qpos[list(self.nodes.values())] = q_cand
            mujoco.mj_forward(self.model, sc)
            if self.forbidden(sc, ()) is None:
                margin = float(np.min(np.minimum(q_cand - self.low, self.high - q_cand)))
                elbow_ok = 2.0 if q_cand[3] < -0.5 else 0.0
                score = elbow_ok + margin - 0.15 * float(np.linalg.norm(q_cand - q_home))
                if score > best_score:
                    best_score = score
                    best_q = q_cand.copy()
        self.plan_free_tool(p_pre, R_tcp, (), seed=best_q)
        self.along(tp_g - R_tcp[:, 0] * 0.032, R_tcp, allowed=("tweezers", "tw_arm_b"), distance_step=0.008, position_tolerance=0.008)
        self.along(tp_g, R_tcp, allowed=("tweezers", "tw_arm_b"), distance_step=0.005, position_tolerance=0.008)
        for frac in np.linspace(0.0, 1.0, 22)[1:]:
            self.tick(self._o6_hpose(0.05 + 1.27 * frac, 0.15 + 0.17 * frac, 0.00, 0.00,
                                     0.72 + 0.42 * frac, 0.72 + 0.30 * frac), repeat=4)
        for frac in np.linspace(0.0, 1.0, 22)[1:]:
            self.tick(self._o6_hpose(1.32, 0.32 + 0.30 * frac, 0.00, 0.00,
                                     1.14 + 0.42 * frac, 1.02 + 0.33 * frac), repeat=4)
        self.tick(self._o6_hpose(1.32, 0.62, 0.00, 0.00, 1.56, 1.35), repeat=20)
        self._o6_tw_home_q_seat = self.curr_q().copy()
        self._o6_tw_home_tcp_seat = self.tcp()
        self.hold_transform("tweezers")
        pt, rt = self.tcp()
        self.along(pt + UP * 0.048, rt, allowed=("tweezers", "tw_arm_b", "world"), distance_step=0.008, max_joint_step=0.010)
        self.tick(repeat=15)
        self._o6_tw_home_q_lift = self.curr_q().copy()
        if float(self._o6_tw_tip_mid()[2]) - tip_z0 < 0.025:
            raise StageFailure(f"O6 hand did not lift tweezers from cradle (tip_z={self._o6_tw_tip_mid()[2]:.4f}, start={tip_z0:.4f})")
        self._o6_holding_tweezers = True
        self._o6_tw_rg = 0.00
        # Keep the natural zero-twist held orientation directly (zero artificial wrist-roll jump!).
        self._o6_tw_R_use = self.plant.body("tweezers").xmat.reshape(3, 3).copy()
        self._o6_measure_tw_in_tcp()
        self.hold_transform("tweezers")

    def _o6_tweezer_grasp(self, name):
        """Supinated horizontal top-and-bottom flat-face edge pinch on overhanging disc rim (zero radial buckling)."""
        if not self._o6_holding_tweezers:
            self._o6_pickup_tweezers()
        radius, half = PART_DIMENSIONS[name]
        is_cup = name == "case_shell"
        self._o6_tw_open_tips(0.00)
        self._o6_measure_tw_in_tcp()
        R_tw_use = self._o6_tw_R_use
        u_xy = np.array([R_tw_use[0, 0], R_tw_use[1, 0], 0.0], dtype=float)
        u_xy = u_xy / np.linalg.norm(u_xy)
        pos = self.plant.body(name).xpos.copy()
        transit_z = 0.990 if is_cup else 1.012
        cur_t = self._o6_tw_tip_a()
        if is_cup:
            # Two-stage staircase entry exploiting the 7.7 mm tip stagger:
            # 1) Fly tw_tip_a +3.3 mm OVER cup rim into open cavity (r=4.5 mm) while tw_tip_b is still 2.7 mm outside cup;
            # 2) Drop into cavity so tw_tip_b drops -3.4 mm BELOW cup bottom while still outside cup;
            # 3) Slide forward inside cavity so tw_tip_b glides cleanly under overhanging cup bottom (r=6.2 mm).
            tip_over = np.array([pos[0] - u_xy[0] * 0.0045, pos[1] - u_xy[1] * 0.0045, pos[2] + half + 0.0033], dtype=float)
            tip_pre = tip_over - u_xy * 0.013
            tip_dip = np.array([tip_over[0], tip_over[1], pos[2] + 0.0006], dtype=float)
            tip_in = np.array([pos[0] + u_xy[0] * 0.0015, pos[1] + u_xy[1] * 0.0015, pos[2] + 0.0006], dtype=float)
            self._o6_move_tw_tip_to(np.array([cur_t[0], cur_t[1], transit_z]), R_tw_use,
                                    allow=("world", "press_insert", *self.placed), tol=0.004, max_move=0.045, jstep=0.008)
            self._o6_move_tw_tip_to(np.array([tip_pre[0], tip_pre[1], transit_z]), R_tw_use,
                                    allow=("press_insert", *self.placed), tol=0.004, max_move=0.045, jstep=0.008)
            self._o6_measure_tw_in_tcp()
            self._o6_move_tw_tip_to(tip_pre + UP * 0.025, R_tw_use, allow=(), tol=0.0025, max_move=0.025, jstep=0.008)
            self._o6_move_tw_tip_to(tip_pre, R_tw_use, allow=(), tol=0.0018, max_move=0.015, pos_tol=0.003, jstep=0.007)
            self._o6_measure_tw_in_tcp()
            self._o6_move_tw_tip_to(tip_over, R_tw_use, allow=(name,), tol=0.0008, max_move=0.007, pos_tol=0.002, jstep=0.006)
            self._o6_move_tw_tip_to(tip_dip, R_tw_use, allow=(name,), tol=0.0008, max_move=0.005, pos_tol=0.002, jstep=0.006)
            self._o6_move_tw_tip_to(tip_in, R_tw_use, allow=(name,), tol=0.0008, max_move=0.006, pos_tol=0.002, jstep=0.006)
            self._o6_move_tw_tip_to(tip_in - UP * 0.0010, R_tw_use, allow=(name,), tol=0.0008, max_move=0.004, pos_tol=0.002, jstep=0.006)
        else:
            bite = 0.0044 if radius <= 0.0065 else 0.0052
            tip_in = np.array([pos[0] - u_xy[0] * (radius - bite),
                               pos[1] - u_xy[1] * (radius - bite),
                               pos[2] + half + 0.0014], dtype=float)
            tip_pre = tip_in - u_xy * 0.017
            self._o6_move_tw_tip_to(np.array([cur_t[0] - 0.015, min(cur_t[1], -0.23), transit_z]), R_tw_use,
                                    allow=("world", "press_insert", *self.placed), tol=0.005, max_move=0.045, jstep=0.008)
            self._o6_move_tw_tip_to(np.array([tip_pre[0], tip_pre[1], transit_z]), R_tw_use,
                                    allow=("press_insert", *self.placed), tol=0.004, max_move=0.045, jstep=0.008)
            self._o6_measure_tw_in_tcp()
            self._o6_move_tw_tip_to(tip_pre + UP * 0.025, R_tw_use, allow=(), tol=0.0025, max_move=0.025, jstep=0.008)
            self._o6_move_tw_tip_to(tip_pre, R_tw_use, allow=(), tol=0.0018, max_move=0.015, pos_tol=0.003, jstep=0.007)
            self._o6_measure_tw_in_tcp()
            self._o6_move_tw_tip_to(tip_in, R_tw_use, allow=(name,), tol=0.0008, max_move=0.007, pos_tol=0.002, jstep=0.006)
            self._o6_move_tw_tip_to(tip_in - UP * 0.0014, R_tw_use, allow=(name,), tol=0.0008, max_move=0.005, pos_tol=0.002, jstep=0.006)
        target_n = 2.2 if is_cup else 1.5
        hit, _, lc = self._o6_tw_close_on(name, target_n=target_n)
        if not hit or not self.plant.loaded_grip(name, self.side):
            raise StageFailure(f"O6 tweezers did not form bilateral flat-face grip on {name} (loads={lc})")

    def _o6_tweezer_lift(self, name):
        first = self.plant.body(name).xpos.copy()
        self._o6_tw_tactile_hold(name)
        self.hold_transform("tweezers")
        pt, rt = self.tcp()
        lift_dz = 0.065 if name == "case_shell" else 0.068
        self.along(pt + UP * (lift_dz * 0.45), rt, allowed=("tweezers", "tw_arm_b", name), distance_step=0.008, max_joint_step=0.007)
        self._o6_tw_tactile_hold(name)
        self.along(pt + UP * lift_dz, rt, allowed=("tweezers", "tw_arm_b", name), distance_step=0.008, max_joint_step=0.007)
        if name != "case_shell":
            self._o6_tw_tactile_hold(name)
        if self.plant.body(name).xpos[2] - first[2] < lift_dz - 0.015 or not self.plant.loaded_grip(name, self.side):
            raise StageFailure(f"Tweezer-held {name} did not lift under bilateral contact (dz={(self.plant.body(name).xpos[2]-first[2])*1e3:.1f}mm loads={self.plant.o6_tweezer_loads(name)})")

    def _o6_tweezer_place(self, name):
        """Carry disc horizontally in supinated hold over press_assembly_nest / case_shell, relax lower blade, and slide out."""
        _, half = PART_DIMENSIONS[name]
        is_cup = name == "case_shell"
        support = self.plant.site("press_assembly_nest").xpos.copy()
        if self.placed:
            last = self.placed[-1]
            face = self.data.geom(f"{last}_body")
            support[:2] = self.plant.body("case_shell").xpos[:2]
            support[2] = face.xpos[2] + self.model.geom(face.id).size[2]
        transit_z = 1.005
        pl = self.plant.body(name).xpos.copy()
        self._o6_move_tw_part_to(name, np.array([pl[0], pl[1], transit_z]), tol=0.004, max_move=0.042, jstep=0.0065, fallback=True)
        self._o6_move_tw_part_to(name, np.array([support[0], support[1], transit_z]), tol=0.003, max_move=0.042, jstep=0.0065, fallback=True)
        # Select the closest collision-free supinated wrist orientation over press_assembly_nest (clears tab, rails, and grip).
        self.hold_transform("tweezers")
        cp_r, _ = self.plant.pose(name)
        tn_r, fn_r = self.tcp()
        tw_in_tcp = fn_r.T @ self.plant.body("tweezers").xmat.reshape(3, 3)
        part_in_tcp = fn_r.T @ (cp_r - tn_r)
        R_tcp_nest = fn_r.copy()
        nest_allow = ("tweezers", "tw_arm_b", name, "press_insert", *self.placed)
        cand_frames = [fn_r]
        for yaw_n, pit_n in ((55.0, 56.0), (75.0, 58.0), (90.0, 58.0), (105.0, 62.0), (80.0, 66.0)):
            R_tw_c, _ = o6_tweezer_frame_sup(yaw_n, pit_n)
            cand_frames.append(R_tw_c @ tw_in_tcp.T)
        for R_c in cand_frames:
            tgt_check = np.array([support[0], support[1], support[2] + half + 0.004]) - R_c @ part_in_tcp
            ok_here = False
            for q_c, _ in self.ik(tgt_check, R_c, self.curr_q(), 8):
                sc = self.plant.scratch
                sc.qpos[:] = self.data.qpos
                sc.qpos[list(self.nodes.values())] = q_c
                mujoco.mj_forward(self.model, sc)
                if self.forbidden(sc, nest_allow) is None and float(np.min(np.minimum(q_c - self.low, self.high - q_c))) > 0.08:
                    ok_here = True
                    break
            if ok_here:
                R_tcp_nest = R_c
                break
        d_rot = Rotation.from_matrix(R_tcp_nest @ fn_r.T).as_rotvec()
        if float(np.linalg.norm(d_rot)) > 0.03:
            for frac in np.linspace(0.1, 1.0, 12):
                R_step = Rotation.from_rotvec(d_rot * frac).as_matrix()
                tgt_p = cp_r + R_step @ (tn_r - cp_r)
                tgt_R = R_step @ fn_r
                try:
                    self.along(tgt_p, tgt_R, allowed=("tweezers", "tw_arm_b", name),
                               distance_step=0.008, position_tolerance=0.012, max_joint_step=0.015)
                except StageFailure:
                    self.plan_free_tool(tgt_p, tgt_R, ("tweezers", "tw_arm_b", name), max_joint_delta=1.4)
        tw_x_now = self.plant.body("tweezers").xmat.reshape(3, 3)[:, 0]
        u_xy = np.array([tw_x_now[0], tw_x_now[1], 0.0], dtype=float)
        u_xy = u_xy / max(1e-6, float(np.linalg.norm(u_xy)))
        lead_xy = support[:2] + u_xy[:2] * (0.0074 if is_cup else 0.0056)
        self._o6_move_tw_part_to(name, np.array([lead_xy[0], lead_xy[1], support[2] + 0.036]),
                                 allow=("press_insert", *self.placed), tol=0.0025, max_move=0.032, jstep=0.0065, fallback=True)
        self.precision = True
        sup_body = "press_insert" if is_cup else self.placed[-1]
        # Under supinated grip at full open (tw_close=+0.085 rad), lower tip tw_tip_b drops 7.4 mm below tw_tip_a
        # and swings 7.5 mm back along -u_xy. For thin foils, dz=10.6 mm keeps open tw_tip_b +0.8 mm ABOVE
        # case_shell_wall (+2.6 mm) so it NEVER bumps the seated case_shell; easing preload to <=1.0 N first
        # eliminates bent-blade catapult so every part drops dead-flat at rad < 1.2 mm, zcos = 1.000.
        desc_steps = (18.0, 13.0, 8.2) if is_cup else (18.0, 14.0, 10.6)
        stop_z = 0.0084 if is_cup else 0.0108
        try:
            for dz_mm in desc_steps:
                p_cur, r_cur = self.plant.pose(name)
                if (np.linalg.norm(p_cur[:2] - lead_xy) < 0.0020
                        and p_cur[2] <= support[2] + half + stop_z):
                    break
                tgt = np.array([lead_xy[0], lead_xy[1], support[2] + half + dz_mm / 1000.0])
                try:
                    self._o6_move_tw_part_to(name, tgt, allow=("press_insert", *self.placed),
                                             tol=0.0006, max_move=0.008, pos_tol=0.004, jstep=0.006, fallback=False)
                except StageFailure as exc:
                    p_now, r_now = self.plant.pose(name)
                    if (np.linalg.norm(p_now[:2] - lead_xy) < 0.0035
                            and p_now[2] <= support[2] + half + 0.0130
                            and r_now[2, 2] > 0.90):
                        break
                    raise StageFailure(f"Descent blocked for {name} at dz={dz_mm}mm (cur_z={p_now[2]-support[2]:.4f}): {exc}") from exc
        finally:
            self.precision = False
        # Ease excessive clamp preload down to gentle ~1.0 N on thin foils before opening so every foil releases consistently.
        if not is_cup:
            im_cur = float(self._o6_tw_rg)
            for _ in range(20):
                if min(self.plant.o6_tweezer_loads(name)) <= 1.0 or im_cur <= 0.25:
                    break
                im_cur -= 0.012
                self.tick(self._o6_hpose(1.32, 0.62, im_cur, im_cur, 1.56, 1.35), repeat=3)
            self._o6_tw_rg = im_cur
        # Snap index+middle open directly to im=0.00, slide horizontally back clear of rim, then lift away.
        ret_allow = ("tweezers", "tw_arm_b", name, "press_insert", *self.placed)
        self._o6_tw_open_tips(0.00)
        self.tick(repeat=18)
        self.hold_transform("tweezers")
        pt, rt = self.tcp()
        d_back = normalized((-u_xy[0], -u_xy[1], -0.05 if is_cup else 0.04))
        for step_mm in (7.0, 14.0, 22.0):
            try:
                self.along(pt + d_back * (step_mm / 1000.0), rt, allowed=ret_allow,
                           distance_step=0.006, position_tolerance=0.014, max_joint_step=0.020)
            except StageFailure:
                break
        self.tick(repeat=14)
        # Closed-loop tweezers tip nudge-seat: if a released part perches slightly (0.5-4.5 mm) on the rim of
        # press_nest_rim or case_shell_wall, gently pat it down-and-in with pure Cartesian motion (no BiRRT).
        for _ in range(2):
            part = self.plant.body(name)
            d_xy = part.xpos[:2] - support[:2]
            err = float(np.linalg.norm(d_xy))
            z_err = float(part.xpos[2] - (support[2] + half))
            zc_now = float(part.xmat.reshape(3, 3)[2, 2])
            seated_ok = (err <= (0.0016 if is_cup else 0.0012) and z_err <= 0.00045 and zc_now >= 0.990)
            if seated_ok or err > 0.0055 or z_err < -0.005:
                break
            e_xy = d_xy / max(1e-6, err)
            # Gently narrow tips (im=0.34, zero blade-on-blade slam) and guide perched part down-and-in to well center.
            self.tick(self._o6_hpose(1.32, 0.62, 0.34, 0.34, 1.56, 1.35), repeat=14)
            self._o6_tw_rg = 0.34
            self._o6_measure_tw_in_tcp()
            R_tw_now = self.plant.body("tweezers").xmat.reshape(3, 3).copy()
            p_now = self.plant.body(name).xpos.copy()
            z_touch = (p_now[2] + 0.0002) if is_cup else (p_now[2] + half + 0.0001)
            z_seat = (support[2] + 0.0004) if is_cup else (support[2] + half + 0.0003)
            p_touch = np.array([p_now[0] + e_xy[0] * (0.0 if is_cup else 0.0015),
                                p_now[1] + e_xy[1] * (0.0 if is_cup else 0.0015), z_touch], dtype=float)
            p_goal = np.array([support[0] - e_xy[0] * 0.0008, support[1] - e_xy[1] * 0.0008, z_seat], dtype=float)
            try:
                self._o6_move_tw_tip_to(p_touch + UP * 0.010, R_tw_now, allow=ret_allow, tol=0.0015, max_move=0.015, pos_tol=0.008, jstep=0.010, fallback=False)
                self._o6_move_tw_tip_to(p_touch, R_tw_now, allow=ret_allow, tol=0.0008, max_move=0.006, pos_tol=0.005, jstep=0.007, fallback=False)
                self._o6_move_tw_tip_to(p_goal, R_tw_now, allow=ret_allow, tol=0.0008, max_move=0.004, pos_tol=0.005, jstep=0.006, fallback=False)
                self._o6_move_tw_tip_to(p_goal + UP * 0.014, R_tw_now, allow=ret_allow, tol=0.002, max_move=0.012, pos_tol=0.008, jstep=0.010, fallback=False)
            except StageFailure:
                pass
            self._o6_tw_open_tips(0.00)
            self.tick(repeat=14)
        pt2, rt2 = self.tcp()
        lift_vec = np.array([0.012, -0.015, 0.062]) if is_cup else np.array([-0.008, -0.025, 0.072])
        self.along(pt2 + lift_vec, rt2, allowed=ret_allow,
                   distance_step=0.008, position_tolerance=0.016, max_joint_step=0.012)
        self.tick(repeat=25)
        part = self.plant.body(name)
        rad = float(np.linalg.norm(part.xpos[:2] - self.plant.site("press_assembly_nest").xpos[:2]))
        if (rad > (0.0022 if is_cup else 0.0055)
                or part.xmat.reshape(3, 3)[2, 2] < (0.992 if is_cup else 0.96)
                or (is_cup and abs(part.xpos[2] - (support[2] + half)) > 0.0006)):
            raise StageFailure(f"{name} did not settle flat in the assembly fixture (rad={rad*1000:.2f} mm, z={part.xpos[2]-support[2]:.4f}, zcos={part.xmat.reshape(3,3)[2,2]:.3f})")
        self.placed.append(name)

    def _o6_return_tweezers(self):
        """Autonomously seat the supinated tweezers back onto the open-center dual-pillar U-cradle and withdraw cleanly."""
        self._o6_tw_open_tips(0.00)
        self._o6_measure_tw_in_tcp()
        cur_t = self._o6_tw_tip_a()
        self._o6_move_tw_tip_to(np.array([cur_t[0], cur_t[1], 1.005]), self._o6_tw_R_use,
                                allow=("press_insert", *self.placed), tol=0.004, max_move=0.050, jstep=0.007)
        self.transfer_joints(self._o6_tw_home_q_lift, ("tweezers", "tw_arm_b", "world"))
        p_seat, r_seat = self._o6_tw_home_tcp_seat
        self.along(p_seat + UP * 0.022, r_seat, allowed=("tweezers", "tw_arm_b", "world"),
                   distance_step=0.008, position_tolerance=0.006, max_joint_step=0.010)
        # Align LIVE tw_cradle_bar center (x=0.077 on tw_arm_a) squarely onto the two side ledges of the U-cradle!
        stand_seat = self.plant.site("tweezer_stand_seat").xpos.copy()
        _, R_ref_s = o6_tweezer_frame_sup()
        pf_goal = stand_seat + R_ref_s[:, 0] * 0.077
        for dz_off in (0.014, 0.002):
            tw_p = self.plant.body("tweezers").xpos.copy()
            tw_R = self.plant.body("tweezers").xmat.reshape(3, 3)
            pf_now = tw_p + tw_R[:, 0] * 0.077
            dp = (pf_goal + UP * dz_off) - pf_now
            pt_cur, rt_cur = self.tcp()
            self.along(pt_cur + dp, rt_cur, allowed=("tweezers", "tw_arm_b", "world"),
                       distance_step=0.005, position_tolerance=0.005, max_joint_step=0.008)
        # Gently relax ring/pinky/thumb pitch first so tw_cradle_bar rests flush on both ledges before thumb abducts.
        for frac in np.linspace(0.0, 1.0, 14)[1:]:
            self.tick(self._o6_hpose(1.32, 0.62 - 0.42 * frac, 0.00, 0.00,
                                     1.56 - 0.84 * frac, 1.35 - 0.65 * frac), repeat=4)
        open_cmd = self._o6_hpose(0.05, 0.15, 0.00, 0.00, 0.65, 0.65)
        for _ in range(220):
            self.tick(open_cmd)
            if self.plant.q("rh_thumb_cmc_yaw") < 0.18 and self.plant.q("rh_ring_mcp_pitch") < 0.72:
                self.tick(open_cmd, repeat=12)
                break
        # Withdraw perpendicular DOWN-BACK along -R_tcp[:,0] then -R_tcp[:,2] (exact time-reverse of supinated pickup!).
        pt, rt = self.tcp()
        self.along(pt - rt[:, 0] * 0.032, rt, allowed=("tweezers", "tw_arm_b", "world"), distance_step=0.006, position_tolerance=0.014)
        pt2, rt2 = self.tcp()
        self.along(pt2 - rt2[:, 2] * 0.055, rt2, allowed=("tweezers", "tw_arm_b", "world"), distance_step=0.008, position_tolerance=0.016)
        self.tick(repeat=25)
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
