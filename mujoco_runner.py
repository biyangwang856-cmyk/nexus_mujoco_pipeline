"""Scene admission, G2 skill bindings and independent trajectory checks."""

import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from component_probe import HOME
from controller import Controller, StageFailure
from finemanip_control import ManipulationController, ManipulationPlant
from motion_planner import RobotArmPlanner
from plant import Plant
from verify_run import verify as verify_weighing
from lab_contracts import LAB_GOALS
from lab_scene import build_lab_scene
from o6_hand import is_o6_robot, resolve_o6_assets_dir, swap_g2_to_o6_v2

CAMERAS = ("workcell", "left_wrist", "right_wrist")
O6_CAMERAS = ("head", "left_wrist", "right_wrist")


def cameras_for(robot_id="g2crsb90d"):
    return O6_CAMERAS if is_o6_robot(robot_id) else CAMERAS
SCENE_SOURCE = {"phone_in_box": "finemanip-phone_in_box-v2", "phone_on_table": "finemanip-phone_in_box-v2",
                "cap_pen": "finemanip-cap_pen-v1", "weigh_sample": "scene-v2"}
LAYOUTS = {"0": (0., 0.), "1": (0.009, -0.008), "2": (-0.009, 0.008),
           "3": (0.012, 0.012), "4": (-0.012, -0.012)}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def add_camera(parent, name, pos, axes, fovy):
    vec = lambda values: " ".join(f"{v:.9f}" for v in values)
    ET.SubElement(parent, "camera", name=name, pos=vec(pos), xyaxes=vec(axes), fovy=str(fovy))


def scene_for(assets, goal, layout, directory, *, task_plan=None, robot_id="g2crsb90d"):
    lab = goal in LAB_GOALS
    source = assets / ("scene-v2" if lab else SCENE_SOURCE[goal])
    original = source / "scene.xml"
    root = ET.parse(original).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((source / compiler.get("meshdir", "meshes")).resolve()))
    use_o6 = is_o6_robot(robot_id)
    fixture_sources = build_lab_scene(root, assets, goal, directory=directory, task_plan=task_plan, use_o6=use_o6) if lab else {}
    if use_o6:
        swap_g2_to_o6_v2(root, resolve_o6_assets_dir(assets))
    world = root.find("worldbody")
    if world.find("camera[@name='workcell']") is None:
        view = world.find("camera[@name='wide']")
        if view is None:
            raise ValueError("The copied weighing scene requires a wide camera")
        ET.SubElement(world, "camera", {**view.attrib, "name": "workcell"})
    if not use_o6:
        for side, camera in (("l", "left_wrist"), ("r", "right_wrist")):
            hand = next(body for body in world.iter("body") if body.find(f"site[@name='tcp_{side}']") is not None)
            tool = hand.find(f"site[@name='tcp_{side}']")
            origin = np.fromstring(tool.get("pos", "0 0 0"), sep=" ")
            quat = np.fromstring(tool.get("quat", "1 0 0 0"), sep=" ")
            rot = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
            eye = origin + rot @ [-0.045, 0.012, -0.024]
            backward = eye - (origin + 0.09 * rot[:, 2])
            backward /= np.linalg.norm(backward)
            x = np.cross(rot[:, 1], backward)
            x /= np.linalg.norm(x)
            add_camera(hand, camera, eye, (*x, *np.cross(backward, x)), 62)
    offsets = LAYOUTS[layout]
    roles = {}
    for obj in world.findall("body"):
        name = obj.get("name")
        if name in {"phone", "phone_box", "pen", "cap"}:
            pos = np.fromstring(obj.attrib["pos"], sep=" ")
            scale = 1. if name in {"phone", "pen"} else -0.65
            pos[:2] += scale * np.asarray(offsets)
            obj.set("pos", " ".join(map(str, pos)))
            roles[name] = pos.tolist()
    for filename in ("finemanip.json", "scene_provenance.json", "pour-calibration.json", "pour-reference.json"):
        path = source / filename
        if path.is_file():
            shutil.copy2(path, directory / path.name)
    scene = directory / "scene.xml"
    ET.indent(root)
    ET.ElementTree(root).write(scene, encoding="utf-8")
    evidence = {"robot_id": robot_id, "layout": layout, "poses": roles, "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(), "asset_bundle": source.name,
                "lab_fixture_sha256": fixture_sources}
    dump(directory / "scene-admission.json", evidence)
    return scene


class ManipulationSkills(ManipulationController):
    def __init__(self, plant, seed):
        super().__init__(plant, seed)
        self.preferred_cap_roll = None
        self.grasp_preferences = {
            40: {"cap": (-0.004, (-1, 1))},
            55: {"pen": (0.009, (-1, 1)), "cap": (-0.008, (1, -1))},
            87: {"pen": (-0.006, (1, -1)), "cap": (0., (-1, 1))},
        }.get(seed, {})

    def tool_goal(self, side, center, rotation):
        _, offset, relative = self.held[side]
        tool_rotation = rotation @ relative.T
        return center - tool_rotation @ offset, tool_rotation

    def joint_options(self, side, center, rotation):
        self.select(side)
        position, orientation = self.tool_goal(side, center, rotation)
        return [(list(self.nodes.values()), q) for q, _ in self.ik(position, orientation, self.curr_q(), 3)]

    def pair_clear(self, right, left, poses):
        scratch = self.plant.scratch
        scratch.qpos[:] = self.data.qpos
        for addresses, joints in (right, left):
            scratch.qpos[addresses] = joints
        # These object placements exist only in the planning scratch state.
        for name, (center, rotation) in poses.items():
            free = scratch.joint(f"{name}_free").qpos
            free[:3] = center
            free[3:] = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        mujoco.mj_forward(self.model, scratch)
        for side in "rl":
            self.select(side)
            if self.forbidden(scratch, ("pen", "cap"), assembly_contact=True) is not None:
                return False
        return True

    def insertion_pair(self, center, rotation, right):
        meta = self.plant.geometry["objects"]
        entry = meta["pen"]["bbox"][0][0] - meta["cap"]["bbox"][1][0]
        for roll in (0., -np.pi / 2, np.pi / 2, np.pi):
            cap_rot = rotation @ Rotation.from_euler("x", roll).as_matrix()
            for depth in (-0.010, 0.040):
                cap = center + rotation[:, 0] * (entry + depth)
                left = self.joint_options("l", cap, cap_rot)
                if not any(self.pair_clear(right, candidate, {"pen": (center, rotation), "cap": (cap, cap_rot)})
                           for candidate in left):
                    break
            else:
                return roll
        return None

    def present_pen(self, name):
        # Search both wrist poses together before moving the held pen. Each arm
        # must reach entry and seating without a mutual camera/housing collision.
        if "l" not in self.held:
            raise StageFailure("Pen presentation requires the left arm to hold the cap")
        centers = ((0.56, -0.090, 1.055), (0.54, -0.085, 1.080), (0.58, -0.080, 1.045), (0.52, -0.08, 1.10))
        angles = ((0, 0), (-15, 0), (15, 0), (0, 20), (0, -20), (18, 15), (-18, -15), (-25, 0), (25, 0))
        reachable = paired = 0
        for position, (yaw, roll) in product(centers, angles):
            center = np.array(position)
            rotation = (Rotation.from_euler("z", -90 + yaw, degrees=True)
                        * Rotation.from_euler("x", roll, degrees=True)).as_matrix()
            for right in self.joint_options("r", center, rotation):
                self.select("r")
                if self.passage_ok(self.curr_q(), right[1], ("pen",)) is not None:
                    continue
                reachable += 1
                choice = self.insertion_pair(center, rotation, right)
                if choice is None:
                    continue
                paired += 1
                self.select("r")
                try:
                    self.item_pose(name, center, rotation)
                except StageFailure as exc:
                    if not self.plant.loaded_grip(name, "r"):
                        raise
                    self.hold_transform(name)
                    self.events.append({"phase": self.stage, "paired_candidate_rejected": str(exc)})
                    continue
                self.hold_transform(name)
                self.preferred_cap_roll = choice
                self.events.append({"phase": self.stage, "paired_pose": list(position), "yaw_deg": yaw,
                                    "pen_roll_deg": roll, "cap_roll_rad": choice})
                return
        raise StageFailure(f"No executable paired pen/cap approach and seating candidate ({reachable} right-arm approaches, {paired} viable pairs)")

    def align_cap(self, name):
        if self.preferred_cap_roll is None:
            return self.align(name)
        self.cap_roll = self.preferred_cap_roll
        try:
            for depth in (-0.115, -0.037, -0.009):
                position, rotation = self.cap_goal(depth)
                self.item_pose(name, position, rotation, fine=depth == -0.009)
        except StageFailure as exc:
            self.events.append({"phase": self.stage, "preferred_roll_rejected": str(exc)})
            self.align(name)

    def place_assembly(self, name):
        fit = self.plant.cap_fit()
        if not (0.037 <= fit["depth_m"] <= 0.043 and fit["radial_m"] < 0.006 and fit["angle_rad"] < 0.12):
            raise StageFailure(f"Cap no longer overlaps the pen tip after release: {fit}")
        # Transport from the measured assembled pose. Final seating is checked
        # independently after the whole assembly settles on the table.
        self.events.append({"phase": self.stage, "assembly_at_transport_start": fit})
        p, r = self.plant.pose(name)
        cp, cr = self.plant.pose("cap")
        self.hold_transform(name)
        self.payload_components[name] = {"cap": (r.T @ (cp - p), r.T @ cr)}
        corners = []
        for obj, center, rotation in ((name, p, r), ("cap", cp, cr)):
            bounds = self.plant.geometry["objects"][obj]["bbox"]
            corners.append(np.asarray(list(product(*zip(*bounds)))) @ rotation.T + (center - p))
        support = min(float(points[:, 2].min()) for points in corners)
        target = p.copy()
        target[2] = self.plant.geometry["table_z"] - support + 0.006
        try:
            self.item_pose(name, target, r, allow=("cap",))
            self.release()
        finally:
            self.payload_components.pop(name, None)

    def retract_hand(self, name):
        if self.side == "l" and "cap" in self.plant.objects and self.held.get("r", (None,))[0] == "pen":
            p, rotation = self.tcp()
            _, pen = self.plant.pose("pen")
            try:
                self.along(p - pen[:, 0] * 0.055 + np.array([0., 0., 0.025]), rotation)
            except StageFailure as exc:
                self.events.append({"phase": self.stage, "axial_retreat_rejected": str(exc)})
        self.retract(name)

    def execute_plan(self, plan, trace):
        self.plant.reset(HOME)
        self.tick(repeat=60)
        self.parked = {side: np.array([self.plant.q(n) for n in self.plant.actuator_names if f"_arm_{side}_" in n])
                       for side in "rl"}
        initial = {name: self.plant.pose(name) for name in self.plant.objects}
        handlers = {"grasp": self.grasp, "lift": self.lift, "retreat": self.retract_hand,
                    "align_axis": self.align_cap, "insert_axial": self.insert}
        for index, step in enumerate(plan["steps"]):
            self.select(step["arm"][0])
            skill, obj, target = (step.get(key) for key in ("skill", "object", "target"))
            phase = f"{index:02d}_{skill}_{obj or self.side}"
            self.mark(phase)
            trace.append({"step": step, "phase": phase, "start_tick": len(self.rows), "completed": False})
            if skill == "move_held":
                {"above_box": self.align_over_box, "presentation": self.present_pen}[target](obj)
            elif skill == "place_held":
                if target == "phone_box":
                    self.release_into_box(obj)
                elif obj == "pen":
                    self.place_assembly(obj)
                else:
                    pos, rot = initial[obj]
                    self.item_pose(obj, pos + np.array([0., 0., 0.018]), rot, allow=())
                    self.release()
            elif skill == "release":
                self.release()
            else:
                handlers[skill](obj)
            trace[-1].update(end_tick=len(self.rows), completed=True)
        self.mark("settled")
        self.tick(repeat=70)


class WeighingSkills(Controller):
    def prepare(self):
        self.plant.reset(HOME)
        self.tick(repeat=60)
        self.home_ctrl = self.curr_q()
        try:
            self.fk_model = RobotArmPlanner(str(self.plant.scene), arm="right", joint_names=self.ri, ee_site_name="tcp_r")
        except (ValueError, RuntimeError) as exc:
            self.events.append({"phase": "planner_startup", "error": type(exc).__name__})

    def tare(self):
        self.mark("tare")
        sample = [self.tick()["pan_force_n"] for _ in range(20)]
        if self.plant.particles_in("petri_dish") != 0 or np.std(sample) > 0.001:
            raise StageFailure("Empty dish does not furnish a stable tare")
        self.plant.tare_n = float(np.median(sample))
        self.tick(repeat=8)

    def slide_door(self, target):
        opening = target == "open"
        self.mark("open_right_door" if opening else "close_right_door")
        self.door_stroke(opening)
        if opening:
            self.park_right_arm()

    def acquire(self):
        self.rng = np.random.default_rng(55)
        self.mark("grasp_vial")
        self.grasp_vial()

    def pour_and_return(self):
        self.pour()
        self.park_right_arm()

    def retreat(self):
        self.mark("retract_arms")
        self.park_right_arm()
        self.tick(repeat=16)

    def reverse(self):
        self.mark("reverse_base")
        start = self.plant.body("base_link").xpos[0]
        for _ in range(220):
            if self.plant.body("base_link").xpos[0] - start < -0.194:
                break
            self.tick({n: -1.0 for n in self.plant.wheel_names})
        self.tick({n: 0.0 for n in self.plant.wheel_names}, repeat=70)

    def execute_plan(self, plan, trace):
        self.prepare()
        handlers = {"tare": self.tare, "grasp_vial": self.acquire, "pour_and_return": self.pour_and_return,
                    "retreat_arms": self.retreat, "reverse_base": self.reverse}
        for step in plan["steps"]:
            trace.append({"step": step, "start_tick": len(self.rows), "completed": False})
            name = step["skill"]
            if name == "slide_door":
                self.slide_door(step["target"])
            else:
                handlers[name]()
            trace[-1].update(end_tick=len(self.rows), completed=True)
        self.mark("settled")
        self.tick(repeat=60)


def contact(row, objects=(), geom=None):
    return any(set(objects) <= set(bodies) and (geom is None or geom in geoms)
               for geoms, bodies in row["contact_pairs"])


def verify_manipulation(rows, geometry, plan, trace):
    goal = plan["goal"]
    objects = ("pen", "cap") if goal == "cap_pen" else ("phone",)
    final = rows[-25:]
    phase_order = list(dict.fromkeys(row["phase"] for row in rows))
    checks = {"recorded_plan_order": phase_order == ["settle", *(step["phase"] for step in trace), "settled"],
              "settled_after_release": len(final) == 25 and all(row["phase"] == "settled" for row in final)}
    measurements = {}
    for name in objects:
        initial = rows[0]["poses"][name][0]
        lift = max((r["poses"][name][0][2] - initial[2] for r in rows if any(r["grips"][name].values())), default=0.)
        measured = [r["poses"][name][0] for r in final]
        measurements[f"{name}_lift_m"] = lift
        checks[f"{name}_physical_lift"] = lift >= 0.065
        checks[f"{name}_released_and_stable"] = (not any(any(r["grips"][name].values()) for r in final)
            and np.max(np.linalg.norm(np.asarray(measured) - measured[-1], axis=1)) < 0.001)
    for index, item in enumerate(trace):
        if item["step"].get("target") == "above_box":
            row = rows[item["end_tick"] - 1]
            phone = row["poses"]["phone"][0]
            box, rotation = row["poses"]["phone_box"]
            local = np.asarray(rotation).T @ (np.asarray(phone) - box)
            rim = geometry["objects"]["phone_box"]["bbox"][1][2]
            checks[f"above_box_at_step_{index}"] = bool(np.linalg.norm(local[:2]) < 0.02 and local[2] > rim + 0.02)
            measurements[f"box_local_phone_at_step_{index}_m"] = local.tolist()
    if goal == "phone_in_box":
        meta = geometry["objects"]
        lo, hi = np.asarray(meta["phone_box"]["bbox"])
        side = np.asarray(meta["phone_box"]["colliders"])
        walls = side[side[:, 1, 2] >= hi[2] - 0.001]
        middle = (lo + hi) / 2
        lower = np.array([max(walls[ walls[:, 1, i] < middle[i], 1, i]) for i in (0, 1)])
        upper = np.array([min(walls[ walls[:, 0, i] > middle[i], 0, i]) for i in (0, 1)])
        corners = np.array(list(product(*zip(*meta["phone"]["bbox"]))))
        contained = []
        for row in final:
            phone, rp = row["poses"]["phone"]
            box, rb = row["poses"]["phone_box"]
            local = (corners @ np.asarray(rp).T + np.asarray(phone) - box) @ np.asarray(rb)
            contained.append(np.all(local[:, :2] >= lower) and np.all(local[:, :2] <= upper) and local[:, 2].max() <= hi[2] - 0.001)
        checks["in_box_and_supported"] = all(contained) and all(contact(r, ("phone", "phone_box")) for r in final)
        checks["box_supported_by_table"] = all(contact(r, ("phone_box",), "tabletop") for r in final)
    elif goal == "phone_on_table":
        checks["phone_supported_by_table"] = all(contact(r, ("phone",), "tabletop") for r in final)
        drift = np.linalg.norm(np.array(final[-1]["poses"]["phone"][0]) - np.array(rows[0]["poses"]["phone"][0]))
        measurements["return_position_error_m"] = float(drift)
        checks["returned_to_initial_position"] = drift < 0.03
    else:
        fits = [r["cap_fit"] for r in final]
        checks["cap_seated_after_release"] = all(0.037 <= v["depth_m"] <= 0.043 and v["radial_m"] < 0.0025
                                                 and v["angle_rad"] < 0.055 for v in fits)
        checks["physical_dual_arm_insertion"] = any("insert_axial" in r["phase"] and r["grips"]["pen"]["r"] and
            r["grips"]["cap"]["l"] and r["cap_fit"]["depth_m"] >= 0.037 for r in rows)
        checks["assembly_supported_by_table"] = all(contact(r, ("pen",), "tabletop") and
            (contact(r, ("cap",), "tabletop") or contact(r, ("pen", "cap"))) for r in final)
        measurements["final_fit"] = fits[-1]
    return checks, measurements


def run_episode(scene, plan, seed, episode):
    goal = plan["goal"]
    weighing = goal == "weigh_sample"
    lab = goal in LAB_GOALS
    if lab:
        from lab_acceptance import verify_lab
        from lab_runner import LabPlant, LabSkills
        from advanced_lab_scene import ADVANCED_INPUTS

        if goal in ADVANCED_INPUTS:
            from advanced_lab_runner import AdvancedLabPlant, AdvancedLabSkills

            plant = AdvancedLabPlant(scene,goal,plan)
            runner = AdvancedLabSkills(plant,seed)
        else:
            plant = LabPlant(scene, goal, plan)
            runner = LabSkills(plant, seed)
    elif weighing:
        plant = Plant(scene)
        calibration = scene.with_name("pour-calibration.json")
        reference = scene.with_name("pour-reference.json")
        runner = WeighingSkills(plant, seed, json.loads(calibration.read_text())["clear_endpoints"] if calibration.exists() else None,
                                json.loads(reference.read_text()) if reference.exists() else None)
    else:
        plant = ManipulationPlant(scene)
        runner = ManipulationSkills(plant, seed)
    trace = []
    error = None
    try:
        runner.execute_plan(plan, trace)
    except StageFailure as exc:
        error = str(exc)
    runner.save(episode, error)
    dump(episode / "plan-execution-audit.json", trace)
    rows = [json.loads(line) for line in (episode / "physics.jsonl").read_text(encoding="utf-8").splitlines()]
    with np.load(episode / "trajectory.npz", allow_pickle=False) as raw:
        time = raw["time_s"]
        synchronized = len(time) > 25 and len(rows) == len(time) == len(raw["qpos"]) == len(raw["applied_ctrl"]) \
            and np.allclose(time, [r["t"] for r in rows], atol=1e-8) and np.allclose(np.diff(time), 0.02, atol=1e-8, rtol=0) \
            and np.isfinite(raw["qpos"]).all() and np.isfinite(raw["applied_ctrl"]).all()
        checks = {"synchronized": synchronized, "plan_executed": error is None and
                  [step["step"] for step in trace if step["completed"]] == plan["steps"]}
    measurements = {}
    if all(checks.values()):
        if lab:
            checks_lab, measurements = verify_lab(rows, plan, trace)
            checks.update(checks_lab)
        elif weighing:
            audit = verify_weighing(episode)
            checks["weighing_physics"] = audit["success"]
            measurements.update(audit)
        else:
            physical, measurements = verify_manipulation(rows, plant.geometry, plan, trace)
            checks.update(physical)
    report = {"goal": plan["goal"], "success": bool(all(checks.values())), "checks": {k: bool(v) for k, v in checks.items()},
              "seed": seed, "frames": len(rows), "error": error, "measurements": measurements}
    dump(episode / "independent-acceptance.json", report)
    return plant, report
