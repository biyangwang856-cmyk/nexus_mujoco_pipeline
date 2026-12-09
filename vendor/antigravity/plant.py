"""Physical G2 and XPR204E simulation interface for the Gauntlet task."""

import json
from pathlib import Path

import mujoco
import numpy as np

from o6_hand import is_o6_model, o6_grip_targets, o6_loaded_grip


FINGERS = {
    "l": (31, 32, 33, 34, 35, 36),
    "r": (71, 72, 73, 74, 75, 76),
}
DIGITS = ("abcdef", "bc", "abged", "abgcd", "fgbc",
          "afgcd", "afgecd", "abc", "abcdefg", "abfgcd")


class Plant:
    def __init__(self, scene):
        self.load_scene(scene)
        self.pan_geom = self.model.geom("pan_support").id
        robot_meta = json.loads(self.scene.with_name("scene_provenance.json").read_text())
        self.particle_count = robot_meta["measurements"]["particle_count"]
        self.particles = [f"sample_{i:02d}" for i in range(self.particle_count)]
        self.reset()

    def load_scene(self, scene):
        self.scene = Path(scene)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.actuator_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                               for i in range(self.model.nu)]
        self.joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                            for i in range(self.model.njnt)]
        self.names = {n: i for i, n in enumerate(self.actuator_names)}
        self.wheel_names = [n for n in self.actuator_names if "wheel" in n and n.endswith("joint2")]

    def reset(self, posture=None):
        mujoco.mj_resetData(self.model, self.data)
        if posture:
            present = set(self.joint_names)
            for name, value in posture.items():
                if name not in present:
                    continue
                i = self.model.joint(name).qposadr[0]
                self.data.qpos[i] = value
        for name in self.actuator_names:
            actuator = self.names[name]
            if name not in self.wheel_names:
                self.data.ctrl[actuator] = self.data.qpos[self.model.joint(name).qposadr[0]]
        self.tare_n = None
        mujoco.mj_forward(self.model, self.data)

    def step(self, targets=None, ticks=10):
        if targets:
            for key, value in targets.items():
                i = self.names[key]
                limits = self.model.actuator_ctrlrange[i]
                self.data.ctrl[i] = np.clip(value, *limits)
        mujoco.mj_step(self.model, self.data, nstep=ticks)
        # Refresh kinematics at the actual end of the substep batch. Readout,
        # detector and render then refer to the same physical state.
        mujoco.mj_forward(self.model, self.data)

    def body(self, name, data=None):
        return (self.data if data is None else data).body(name)

    def site(self, name, data=None):
        return (self.data if data is None else data).site(name)

    def q(self, name, data=None):
        return float((self.data if data is None else data).joint(name).qpos[0])

    def load_n(self):
        # Sum all vertical reaction forces through the actual pan geometry.
        # An area-limited touch site omits contacts near the rim when the
        # freely supported dish settles a few millimeters off-center.
        total = 0.0
        wrench = np.empty(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.efc_address < 0 or self.pan_geom not in con.geom:
                continue
            mujoco.mj_contactForce(self.model,self.data,i,wrench)
            direction = 1.0 if con.geom[0] == self.pan_geom else -1.0
            total += direction*float(np.asarray(con.frame).reshape(3,3)[:,2] @ wrench[:3])
        return total

    def net_grams(self):
        if self.tare_n is None:
            return None
        return (self.load_n() - self.tare_n) / abs(self.model.opt.gravity[2]) * 1000

    def grip(self, closure, side="r", profile="pinch_3finger"):
        """Command either the G2 four-bar 90D drives or LinkerHand O6 active joints."""
        if is_o6_model(self.actuator_names):
            return o6_grip_targets(closure, side=side, profile=profile)
        closure = float(np.clip(closure, 0, 1))
        targets = {}
        for prefix in FINGERS[side]:
            name = next(n for n in self.actuator_names if n.startswith(f"idx{prefix}_"))
            low, high = self.model.actuator_ctrlrange[self.names[name]]
            targets[name] = closure * (low if abs(low) > abs(high) else high)
        return targets

    def particles_in(self, container):
        body = self.body(container)
        pos, rot = body.xpos, body.xmat.reshape(3, 3)
        radius, z_min, z_max = ((0.036, -0.001, 0.020) if container == "petri_dish"
                                else (0.014, -0.028, 0.029))
        entered = 0
        for particle in self.particles:
            delta = rot.T @ (self.body(particle).xpos - pos)
            entered += np.linalg.norm(delta[:2]) <= radius and z_min <= delta[2] <= z_max
        return int(entered)

    def contacts(self, data=None):
        data = self.data if data is None else data
        for index in range(data.ncon):
            con = data.contact[index]
            if con.geom[0] < 0 or con.geom[1] < 0:
                continue
            names = tuple(self.model.geom(int(g)).name for g in con.geom)
            bodies = tuple(self.model.body(int(self.model.geom_bodyid[g])).name for g in con.geom)
            yield index, con, names, bodies

    def loaded_grip(self, object_body, side):
        if is_o6_model(self.actuator_names):
            return o6_loaded_grip(self, object_body, side)
        touched = set()
        for i, contact, _geoms, bodies in self.contacts():
            if object_body not in bodies or contact.efc_address < 0:
                continue
            for finger in (1, 2):
                if f"gripper_{side}_support_link{finger}" in bodies:
                    force = np.empty(6)
                    mujoco.mj_contactForce(self.model, self.data, i, force)
                    if force[0] >= 0.05:
                        touched.add(finger)
        return touched == {1, 2}

    def door_push_force(self, handle_only=False):
        force = 0.0
        for index, contact, names, bodies in self.contacts():
            if ("xpr_right_door" not in bodies or contact.efc_address < 0
                    or handle_only and "col_mt_xpr204e__door_right__handle" not in names):
                continue
            if any(n.startswith("pad_gripper_r_support_link") for n in names):
                wrench = np.empty(6)
                mujoco.mj_contactForce(self.model,self.data,index,wrench)
                force += max(0.0,float(wrench[0]))
        return force

    def update_display(self, grams):
        value = min(99.99, max(0.0, grams if grams is not None else 0.0))
        chars = f"{value:05.2f}".replace(".", "")
        for i, c in enumerate(chars):
            segs = DIGITS[int(c)]
            for s, label in enumerate("abcdefg"):
                self.model.geom(f"digit_{i}_{s}").rgba[3] = 1.0 if label in segs else 0.0

    def posture(self):
        """Read agent-facing controllable positions with stable names."""
        return {name: self.q(name) for name in self.actuator_names}

    def physics_row(self):
        return {
            "t": float(self.data.time),
            "door_m": self.q("right_door_slide"),
            "pan_force_n": self.load_n(),
            "tare_n": self.tare_n,
            "net_grams": self.net_grams(),
            "base_xyz": self.body("base_link").xpos.tolist(),
            "vial_xyz": self.body("sample_vial").xpos.tolist(),
            "dish_xyz": self.body("petri_dish").xpos.tolist(),
            "vial_mouth_xyz": self.site("vial_mouth").xpos.tolist(),
            "particles_in_dish": self.particles_in("petri_dish"),
            "particles_in_vial": self.particles_in("sample_vial"),
            "vial_two_finger_contact": self.loaded_grip("sample_vial", "r"),
            "door_two_finger_contact": self.loaded_grip("xpr_right_door", "r"),
            "door_handle_force_n": self.door_push_force(handle_only=True),
            "door_contact_force_n": self.door_push_force(),
            "right_tcp": self.site("tcp_r").xpos.tolist(),
            "left_tcp": self.site("tcp_l").xpos.tolist(),
        }
