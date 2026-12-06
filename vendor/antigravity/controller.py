"""Closed-loop MuJoCo controller for the G2 right-door weighing task."""

import json
from itertools import islice
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from grasp_helpers import close_until_contact
from motion_planner import RobotArmPlanner, _plan_birrt, _slerp_rotation

from component_probe import HOME
from pour_planner import PourLimits, solve_vial_path
from push_candidates import find_panel_swipe, find_stroke_frames


class StageFailure(Exception):
    pass


def orientation(approach, jaw):
    z = np.asarray(approach, dtype=float)
    z /= np.linalg.norm(z)
    y = np.asarray(jaw, dtype=float)
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, z), y, z))


class Controller:
    def __init__(self, plant, rng_seed=40, pour_goals=None, pour_reference=None):
        self.plant = plant
        self.rng = np.random.default_rng(rng_seed)
        self.stage = "settle"
        self.rows, self.qpos, self.ctrl, self.qvel = [], [], [], []
        self.events = []
        self.home_ctrl = None
        self.held_transform = None
        self.pour_goals = pour_goals
        self.pour_reference = pour_reference
        self.model, self.data = plant.model, plant.data
        self.ri = [n for n in plant.actuator_names if "_arm_r_" in n]
        self.nodes = {p: self.model.joint(p).qposadr[0] for p in self.ri}
        self.dofs = [int(self.model.joint(p).dofadr[0]) for p in self.ri]
        self.low, self.high = np.array([self.model.joint(p).range for p in self.ri]).T
        self.tcp_sid = self.model.site("tcp_r").id
        self.fk_model = None

    def tick(self, targets=None, repeat=1):
        for _ in range(repeat):
            self.plant.step(targets)
            row = self.plant.physics_row()
            row["phase"] = self.stage
            self.rows.append(row)
            self.qpos.append(self.data.qpos.copy())
            self.qvel.append(self.data.qvel.copy())
            self.ctrl.append(self.data.ctrl.copy())
            if np.any([warning.number for warning in self.data.warning]):
                raise StageFailure("MuJoCo reported a numerical or contact-budget warning")
        return self.rows[-1]

    def mark(self, stage):
        self.stage = stage
        self.events.append({"phase": stage, "tick": len(self.rows),
                            "door_m": self.plant.q("right_door_slide")})

    def curr_q(self):
        return np.array([self.plant.q(n) for n in self.ri])

    def arm_commands(self, position):
        # MuJoCo's position motors are PD drives. Add the measured gravity
        # and inertial bias as an angle offset, inside the actuator's existing
        # force/angle limits. Commands after compensation are what we record.
        motor_ids = [self.plant.names[name] for name in self.ri]
        kp = self.model.actuator_gainprm[motor_ids,0]
        bias = self.data.qfrc_bias[self.dofs]
        return dict(zip(self.ri,position+bias/kp))

    def tcp(self):
        site = self.data.site(self.tcp_sid)
        return site.xpos.copy(), site.xmat.reshape(3,3).copy()

    def ik(self, goal, rotation, seed, num_restarts, pos_tol=0.0012, rot_tol=0.016, fallback=0.007):
        # Plan on a scratch copy of the actual measured state. Only the seven
        # right arm positions are varied, so moving base and torso offsets are
        # preserved through the reachability and contact tests.
        scratch = self.plant.scratch
        scratch.qpos[:] = self.data.qpos
        idx = list(self.nodes.values())
        jx = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jx)
        best = (float("inf"), None)
        for attempt in range(num_restarts):
            q = seed.copy()
            if attempt:
                strength = 0.35 if attempt < 5 else 0.85
                q = np.clip(q + self.rng.normal(0, strength, len(q)), self.low, self.high)
            regularizer = 0.00004
            for _ in range(155):
                scratch.qpos[idx] = q
                mujoco.mj_kinematics(self.model, scratch)
                mujoco.mj_comPos(self.model, scratch)
                site = scratch.site(self.tcp_sid)
                p_err = goal - site.xpos
                r_err = Rotation.from_matrix(rotation @ site.xmat.reshape(3,3).T).as_rotvec()
                distance = np.linalg.norm(p_err) + 0.15*np.linalg.norm(r_err)
                if distance < best[0]:
                    best = (float(distance), q.copy())
                if np.linalg.norm(p_err) < pos_tol and np.linalg.norm(r_err) < rot_tol:
                    yield q.copy(), float(distance)
                    break
                mujoco.mj_jacSite(self.model, scratch, jx, jr, self.tcp_sid)
                j = np.vstack((jx[:,self.dofs], 0.15*jr[:,self.dofs]))
                e = np.concatenate((p_err, 0.15*r_err))
                dq = j.T @ np.linalg.solve(j @ j.T + regularizer*np.eye(6), e)
                limited = np.clip(q + np.clip(dq, -0.16, 0.16), self.low+0.003, self.high-0.003)
                if np.max(np.abs(q-limited)) < 2e-6:
                    break
                q = limited
        if fallback and best[0] < fallback:
            yield best[1], best[0]

    @staticmethod
    def right_arm_body(name):
        return ("arm_r_" in name or name.startswith("gripper_r_") or name.startswith("rh_")) and name != "arm_r_end_link"

    def forbidden_robot_contacts(self, data, allowed):
        for _i, con, names, bodies in self.plant.contacts(data):
            if (self.held_transform is not None and "sample_vial" in bodies
                    and any(b in ("xpr204e","xpr_right_door","petri_dish","xpr_pan") for b in bodies)
                    and con.dist < -0.00065):
                yield {"geoms":names,"bodies":bodies,"distance_m":float(con.dist)}
                continue
            if con.dist >= -0.00045 or not any(self.right_arm_body(b) for b in bodies):
                continue
            first, second = bodies
            finger_contact = any("gripper_r_support_link" in b for b in bodies)
            if finger_contact and any(b in allowed for b in bodies) and con.dist > -0.007:
                continue
            if all(self.right_arm_body(b) for b in bodies) and con.dist >= -0.004:
                continue
            yield {"geoms": names, "bodies": bodies, "distance_m": float(con.dist)}

    def passage_ok(self, q1, q2, allowed, pose_guard=None):
        scratch = self.plant.scratch
        scratch.qpos[:] = self.data.qpos
        held = self.held_transform is not None and "sample_vial" in allowed
        contained = []
        if held:
            vial=self.plant.body("sample_vial")
            basis=vial.xmat.reshape(3,3)
            for name in self.plant.particles:
                relative=basis.T@(self.plant.body(name).xpos-vial.xpos)
                if np.linalg.norm(relative[:2])<=0.014 and -0.028<=relative[2]<=0.029:
                    jid=int(self.model.body(name).jntadr[0])
                    contained.append((self.model.jnt_qposadr[jid],relative))
        nq = max(2, int(np.ceil(np.max(np.abs(q2-q1)) / 0.045)))
        for q in np.linspace(q1, q2, nq+1)[1:]:
            scratch.qpos[list(self.nodes.values())] = q
            if held:
                # Move only the planner's copy of the physically grasped
                # vial with the candidate TCP to check the swept payload.
                # The actual simulation vial stays unconstrained.
                mujoco.mj_kinematics(self.model,scratch)
                tcp = scratch.site("tcp_r")
                dp, rel = self.held_transform
                rot = tcp.xmat.reshape(3,3)
                free = scratch.joint("vial_free").qpos
                free[:3] = tcp.xpos + rot @ dp
                vial_rot=rot@rel
                free[3:] = np.roll(Rotation.from_matrix(vial_rot).as_quat(),1)
                # Contained grains are part of the planning payload.
                # Leaving them at their pre-motion world positions falsely
                # reports arm collisions through the bottle's old volume.
                for adress,relative in contained:
                    scratch.qpos[adress:adress+3]=free[:3]+vial_rot@relative
            mujoco.mj_forward(self.model, scratch)
            contact = next(self.forbidden_robot_contacts(scratch, allowed), None)
            if contact is not None:
                return contact
            if pose_guard is not None and not pose_guard(scratch):
                return {"geoms": [], "reason": "held payload tilts outside its destination"}
        return None

    def control_joint_path(self, path, max_increment=0.013, on_tick=None, stop_when=None):
        if stop_when is not None and stop_when():
            return True
        previous = self.curr_q()
        for target in path:
            steps = max(4,int(np.ceil(np.max(np.abs(target-previous))/max_increment)))
            for a in np.linspace(0.,1.,steps+1)[1:]:
                self.tick(self.arm_commands((1-a)*previous+a*target))
                if on_tick is not None:
                    on_tick()
                if stop_when is not None and stop_when():
                    return True
            previous = target
        for _ in range(15):
            self.tick(self.arm_commands(previous))
            if stop_when is not None and stop_when():
                return True
        return False

    def park_right_arm(self):
        start=self.curr_q()
        target=self.home_ctrl
        if self.passage_ok(start,target,()) is None:
            self.control_joint_path([target])
            return
        result=_plan_birrt(start,target,self.low,self.high,0.32,
                           lambda a,b: self.passage_ok(a,b,()) is None,12000,5000,103)
        if not result["solved"]:
            raise StageFailure("Could not return the empty right arm to the repeatable approach posture")
        self.control_joint_path(result["waypoints"][1:])

    def along(self, goal, rotation, *, allowed=(), distance_step=0.03, direct=False,
              position_tolerance=None, max_joint_step=.018, stop_when=None):
        if stop_when is not None and stop_when():
            return
        p0, r0 = self.tcp()
        q0 = self.curr_q()
        angle = Rotation.from_matrix(rotation @ r0.T).magnitude()
        step_count = 1 if direct else max(1, int(max(np.linalg.norm(goal-p0)/distance_step, angle/0.21))+1)
        q = q0
        path, last_bad = [], None
        for m in range(1, step_count+1):
            x = m / step_count
            target = (1-x)*p0 + x*goal
            r = _slerp_rotation(r0, rotation, x)
            accepted = None
            seeds = [(q, 4 if m > 1 else 15)]
            # Upstream IK provides extra candidates using the official
            # planner's nominal G2 chain. Every candidate is rechecked against
            # the measured torso/base state by the calibrated solver.
            if m == 1 and self.fk_model is not None:
                try:
                    result = self.fk_model.solve_ik(target, r, q_seed=q, num_restarts=0,
                                                    max_iters=45, pos_tol_m=0.008, rot_tol_rad=0.22)
                    official_q = getattr(result, "q", result)
                    if isinstance(official_q, np.ndarray) and official_q.shape == q.shape:
                        seeds.append((official_q, 3))
                except (ValueError, RuntimeError, TypeError):
                    pass
            for seed, restarts in seeds:
                for candidate, error in self.ik(target, r, seed, restarts):
                    last_bad = self.passage_ok(q, candidate, allowed)
                    if last_bad is None:
                        accepted = candidate
                        break
                if accepted is not None:
                    break
            if accepted is None:
                raise StageFailure(f"Cannot plan {self.stage} to {target.round(4).tolist()}. Last contact {last_bad}")
            path.append(accepted)
            q = accepted
        previous = q0
        for command in path:
            steps = max(4, int(max(abs(command-previous)) / max_joint_step))
            for i in range(1, steps+1):
                alpha = i / steps
                self.tick(self.arm_commands(previous*(1-alpha)+command*alpha))
                if stop_when is not None and stop_when():
                    return
            previous = command
        for _ in range(14):
            self.tick(self.arm_commands(previous))
            if stop_when is not None and stop_when():
                return
        error = np.linalg.norm(self.tcp()[0]-goal)
        self.events.append({"phase": self.stage, "tick": len(self.rows), "tcp_error_m": float(error)})
        tolerance = position_tolerance if position_tolerance is not None else (0.028 if allowed else 0.014)
        if error > tolerance:
            raise StageFailure(f"Controller tracking error {error:.4f} m at {self.stage}")

    def close_on(self, body):
        name = next(n for n in self.plant.actuator_names if n.startswith("idx72_"))
        full = float(self.model.actuator_ctrlrange[self.plant.names[name],0])
        trial = close_until_contact(
            lambda amount: self.tick(self.plant.grip(amount), repeat=5),
            lambda: self.plant.q(name)/full,
            0.0, 1.0, 1.0, n_steps=24, settle_s=0, stall_steps=4,
            hold_extra_frac=0.12, read_force_fn=lambda: float(self.plant.loaded_grip(body,"r")),
            force_threshold=0.5,
        )
        self.events.append({"phase": self.stage, "tick": len(self.rows), "grip": trial})
        self.tick(repeat=15)
        if sum(row["door_two_finger_contact" if body=="xpr_right_door" else "vial_two_finger_contact"]
               for row in self.rows[-12:]) < 4:
            raise StageFailure(f"Bilateral fingertip contact not maintained on {body}")

    def door_stroke(self, opening):
        door = "xpr_right_door"
        sign = 1 if opening else -1
        closure = 0.85
        self.tick(self.plant.grip(closure),repeat=12)
        if opening:
            candidates = find_stroke_frames(self,orientation,sign,closure)
        else:
            candidates = list(islice(find_panel_swipe(self,orientation,closure),3))
            if not candidates:
                candidates = find_stroke_frames(self,orientation,sign,closure)
        self.events.append({"phase":self.stage,"tick":len(self.rows),
                            "contact_candidates":[entry[3] for entry in candidates]})
        if not candidates:
            raise StageFailure("No fingertip push frame reaches the native door handle with fixture clearance")
        chosen = None
        for point, rot, _q, meta in candidates:
            try:
                if meta.get("mode") == "panel_friction":
                    staging_error = None
                    for offset in ((0,-0.103,0.05),(-0.023,-0.079,0.025),(0,-0.065,0.021)):
                        try:
                            self.along(point+offset,rot,direct=True,position_tolerance=0.024)
                            staging_error = None
                            break
                        except StageFailure as exc:
                            staging_error = exc
                    if staging_error:
                        raise staging_error
                else:
                    self.along(point+[0,-0.105,0.023],rot,direct=True)
                self.along(point+[0,-0.022,0],rot,allowed=(door,))
                self.along(point,rot,allowed=(door,),distance_step=0.009)
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"tick":len(self.rows),
                                    "candidate_rejected":meta,"reason":str(exc)})
                continue
            chosen = point,rot,meta
            break
        if chosen is None:
            raise StageFailure("Collision-checked pushes found near the handle but could not be approached")
        point,rot,meta = chosen
        self.events.append({"phase":self.stage,"tick":len(self.rows),"contact_frame":meta})
        start = self.plant.q("right_door_slide")
        target = 0.108 if opening else 0.003
        tolerance = 0.003 if opening else 0.006
        nominal = point.copy()
        pushes = 0
        stalled_steps = 0
        panel_mode = meta.get("mode") == "panel_friction"
        # The first stroke moved throughout the entire iteration budget.
        # Budget for the slow measured contact velocity over the full rail,
        # and stop on stagnation independently of that travel budget.
        for _ in range(105):
            actual = self.plant.q("right_door_slide")
            if sign*(target-actual) < tolerance:
                break
            # Drive against the calibrated handle position in the track's
            # coordinates. Keep a fixed lateral setpoint to avoid integrating
            # tiny TCP side errors toward the neighboring front glass.
            x = max(0.0,sign*(actual-start))+min(0.004+pushes*0.0006,0.0084)
            first_error = None
            offsets = ((-min(0.0034,0.0022+pushes*0.00016),0.0)
                       if panel_mode else (0,0.0015,0.0035,0.005))
            for outward in offsets:
                try:
                    point = nominal + [sign*x,-outward,0]
                    self.along(point, rot, allowed=(door,), distance_step=0.007)
                    break
                except StageFailure as exc:
                    if first_error is None:
                        first_error = exc
            else:
                raise first_error
            moved = sign*(self.plant.q("right_door_slide")-actual)
            pushes = pushes + 1 if moved < 0.001 else 0
            stalled_steps = stalled_steps + 1 if moved < 0.0001 else 0
            if stalled_steps >= 15:
                break
        actual = self.plant.q("right_door_slide")
        self.events.append({"phase": self.stage, "tick": len(self.rows),
                            "door_start_m": start, "door_end_m": actual})
        if sign*(target-actual) > tolerance:
            raise StageFailure(f"Door stroke stopped at {actual:.4f} m")
        pos = self.tcp()[0]
        self.along(pos + [0,-0.105,0.020], rot, allowed=(door,))
        self.tick(self.plant.grip(0.0), repeat=12)

    def grasp_vial(self):
        rot = orientation((1,0,0), (0,-1,0))
        vial = self.plant.body("sample_vial").xpos.copy()
        self.vial_start = vial.copy()
        self.along(vial + [-0.120,0,0.110], rot, direct=True)
        self.along(vial + [-0.080,0,0.002], rot)
        self.along(vial + [-0.011,0,0.002], rot, allowed=("sample_vial",))
        self.close_on("sample_vial")
        self.along(self.tcp()[0] + [0,0,0.089], rot, allowed=("sample_vial",))
        body = self.plant.body("sample_vial")
        if body.xpos[2]-vial[2] < 0.065 or not self.plant.loaded_grip("sample_vial", "r"):
            raise StageFailure("Vial did not follow both fingers during lift")
        tcp_p, tcp_r = self.tcp()
        self.held_transform = tcp_r.T @ (body.xpos-tcp_p), tcp_r.T @ body.xmat.reshape(3,3)

    def set_vial(self, center, rot):
        assert self.held_transform is not None
        t, rel = self.held_transform
        tcp_rot = rot @ rel.T
        tcp_pos = center - tcp_rot @ t
        self.along(tcp_pos, tcp_rot, allowed=("sample_vial",), distance_step=0.018)
        vial = self.plant.body("sample_vial")
        if np.linalg.norm(vial.xpos - center) > 0.025 or not self.plant.loaded_grip("sample_vial","r"):
            raise StageFailure("Vial tracking or bilateral grip lost")

    def pour(self):
        if self.pour_goals:
            self.execute_calibrated_pour()
            return
        dish = self.plant.body("petri_dish").xpos.copy()
        vial_rot = self.plant.body("sample_vial").xmat.reshape(3,3).copy()
        staging = dish + [0.017,-0.140,0.083]
        self.mark("enter_right_opening")
        self.set_vial(staging, vial_rot)
        # Tilt toward +Y so the bottle body and hand stay on the outside of
        # the scale as the mouth crosses the right-side opening first.
        for degrees, y, yaw in ((30,-0.132,35),(64,-0.114,48),(86,-0.087,54)):
            spin = Rotation.from_euler("z",yaw,degrees=True).as_matrix()
            tilt = Rotation.from_euler("x", -degrees, degrees=True).as_matrix() @ spin @ vial_rot
            center = dish + [0.017,y,0.083]
            self.set_vial(center, tilt)
        self.mark("pour")
        for degrees, y, yaw in ((93,-0.026,40),(104,-0.008,10),(123,-0.005,-26),(143,0,-55)):
            spin = Rotation.from_euler("z",yaw,degrees=True).as_matrix()
            tilt = Rotation.from_euler("x", -degrees, degrees=True).as_matrix() @ spin @ vial_rot
            mouth = dish + [0.011,y,0.087]
            self.set_vial(mouth - tilt[:,2]*0.0275, tilt)
        self.tick(repeat=100)
        if self.plant.particles_in("petri_dish") != self.plant.particle_count:
            raise StageFailure(f"Only {self.plant.particles_in('petri_dish')} particles reached the dish")
        self.mark("withdraw_vial")
        self.set_vial(staging + [0,-0.045,0.04], vial_rot)
        self.mark("return_vial")
        self.set_vial(self.vial_start + [0,0,0.07], vial_rot)
        self.set_vial(self.vial_start + [0,0,0.007], vial_rot)
        self.tick(self.plant.grip(0), repeat=30)
        self.held_transform = None
        p,r = self.tcp()
        self.along(p + [-0.12,0,0.10], r)

    def execute_calibrated_pour(self):
        self.mark("enter_right_opening")
        initial_rot=self.plant.body("sample_vial").xmat.reshape(3,3).copy()
        reference=self.checked_pour_reference()

        def phase_when_inside():
            if self.stage == "enter_right_opening" and self.plant.site("vial_mouth").xpos[1] > -0.019:
                self.mark("pour")

        if reference is not None:
            for target in reference["pour"]:
                self.tick(self.arm_commands(target))
                phase_when_inside()
        else:
            path,timings,initial_rot=solve_vial_path(
                self,self.pour_goals,PourLimits(landing_guard=False,planner_ms=6300))
            self.events.append({"phase":self.stage,"tick":len(self.rows),"planner":timings})
            if path is None:
                raise StageFailure("BiRRT did not connect a safe held-vial path within its search budget")
            self.events.append({"phase":self.stage,"tick":len(self.rows),"joint_waypoints":path.tolist()})
            self.control_joint_path(path[1:],max_increment=0.016,on_tick=phase_when_inside)
            self.tick(repeat=110)
        if self.stage != "pour":
            raise StageFailure("The actual held vial never entered the right-side opening")
        if self.plant.particles_in("petri_dish") != self.plant.particle_count:
            raise StageFailure("BiRRT executed, but independent particle containment failed")
        self.mark("withdraw_vial")
        if reference is not None:
            for target in reference["withdraw_vial"]:
                self.tick(self.arm_commands(target))
        else:
            self.control_joint_path(list(reversed(path[:-1])),max_increment=0.016)
        self.mark("return_vial")
        self.set_vial(self.vial_start+[0,0,0.007],initial_rot)
        self.tick(self.plant.grip(0),repeat=55)
        self.held_transform=None
        tcp,rotation=self.tcp()
        self.along(tcp+[-0.115,0,0.090],rotation)

    def checked_pour_reference(self):
        reference=self.pour_reference
        if not reference or self.ri!=reference["joint_order"]:
            return None
        previous=self.curr_q()
        if np.max(np.abs(previous-reference["start_q"]))>0.035:
            return None
        paths={key:np.asarray(reference["phases"][key]) for key in ("pour","withdraw_vial")}
        for segment,targets in paths.items():
            for i,target in enumerate(targets):
                reason=self.passage_ok(previous,target,("sample_vial",))
                if reason is not None:
                    self.events.append({"phase":self.stage,"reference_rejected":segment,
                                        "waypoint":i,"detail":reason})
                    return None
                previous=target
        self.events.append({"phase":self.stage,"reference_revalidated":reference["source"],
                            "samples":sum(len(path) for path in paths.values())})
        return paths

    def run(self):
        self.plant.reset(HOME)
        self.tick(repeat=60)
        self.home_ctrl = self.curr_q()
        self.events.append({"phase":"start", "tick":len(self.rows)})
        try:
            self.fk_model = RobotArmPlanner(str(self.plant.scene), arm="right",
                                           joint_names=self.ri, ee_site_name="tcp_r")
        except (ValueError, RuntimeError) as exc:
            self.events.append({"phase":"planner_startup", "error":type(exc).__name__})
        self.mark("tare")
        sample = [self.tick()["pan_force_n"] for _ in range(20)]
        if self.plant.particles_in("petri_dish") != 0 or np.std(sample) > 0.001:
            raise StageFailure("Empty dish does not furnish a stable tare")
        self.plant.tare_n = float(np.median(sample))
        self.tick(repeat=8)
        self.mark("open_right_door")
        self.door_stroke(True)
        # Returning to a common measured arm branch avoids inheriting the
        # near-limit elbow configuration used to reach the door. There is
        # no world reset here. The bottle, door and base keep evolving.
        self.park_right_arm()
        self.rng=np.random.default_rng(55)
        self.mark("grasp_vial")
        self.grasp_vial()
        self.pour()
        self.park_right_arm()
        self.mark("close_right_door")
        self.door_stroke(False)
        self.mark("retract_arms")
        self.park_right_arm()
        self.tick(repeat=16)
        self.mark("reverse_base")
        start = self.plant.body("base_link").xpos.copy()
        for _ in range(220):
            dx = self.plant.body("base_link").xpos[0] - start[0]
            if dx < -0.194:
                break
            self.tick({n:-1.0 for n in self.plant.wheel_names})
        self.tick({n:0.0 for n in self.plant.wheel_names}, repeat=70)
        self.mark("settled")
        self.tick(repeat=60)

    def save(self, output, error=None):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(output/"trajectory.npz", qpos=self.qpos, qvel=self.qvel,
                            applied_ctrl=self.ctrl, actuator_names=self.plant.actuator_names,
                            joint_names=self.plant.joint_names,
                            time_s=[row["t"] for row in self.rows])
        (output/"physics.jsonl").write_text(
            "".join(json.dumps(row)+"\n" for row in self.rows), encoding="utf-8")
        (output/"execution.json").write_text(json.dumps({
            "stages": self.events, "controller_halted": bool(error), "error": error,
            "end_phase": self.stage,
        }, indent=2)+"\n", encoding="utf-8")
