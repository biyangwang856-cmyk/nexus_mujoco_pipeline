"""Execute a validated five-stage workflow on one G2 without resetting the scene."""

import argparse
import json
import math
from pathlib import Path
import shutil

import mujoco
import numpy as np

from advanced_lab_runner import AdvancedLabPlant, AdvancedLabSkills
from advanced_lab_scene import ADVANCED_INPUTS
from component_probe import HOME
from controller import Controller, StageFailure
from lab_acceptance import stable_support, verify_lab
from lab_runner import LabPlant, LabSkills
from lab_scene import CLEANER_HANDOFF_PAD
from mujoco_runner import dump
from plant import Plant
from shared_bench_plan import GOALS
from shared_bench_scene import STATIONS
from task_plan import validate


PERIOD = .02
SEEDS = dict(zip(GOALS, (87, 55, 40, 40, 40), strict=True))
TOOL_PARK = {"balance_extension_1": -.069, "balance_extension_2": -.069, "press_tool_slide": -.078}
WORK_TORSO_FRACTION = {"ultrasonic_clean": .66, "centrifuge_tube": .18, "assemble_crimp_cell": .55}
WORK_DOCK_X = {"ultrasonic_clean": .034, "centrifuge_tube": .040}


class SharedPhysics(Plant):
    def __init__(self, scene, plans, start):
        self.load_scene(scene)
        self.active = "travel"
        self.parking = {}
        self.plants = {}
        self.reset({**HOME, **TOOL_PARK})
        # Start diagnostics at the selected dock before the simulated clock begins.
        self.data.joint("mobile_base").qpos[:2] = WORK_DOCK_X.get(start, 0.), STATIONS[start]
        mujoco.mj_forward(self.model, self.data)
        self.initial = self.data.qpos.copy()
        self.period_steps = round(PERIOD / self.model.opt.timestep)
        base_id = self.model.body("base_link").id
        self.robot_bodies = {base_id}
        for body_id, parent in enumerate(self.model.body_parentid):
            if int(parent) in self.robot_bodies:
                self.robot_bodies.add(body_id)
        self.steers = [name for name in self.actuator_names if "wheel" in name and name.endswith("joint1")]
        for plan in plans:
            goal = plan["goal"]
            cls = AdvancedLabPlant if goal in ADVANCED_INPUTS else LabPlant
            self.plants[goal] = cls(scene, goal, plan, simulation=self)

    def step(self, targets=None):
        for name, value in (targets or {}).items():
            act = self.names[name]
            self.data.ctrl[act] = np.clip(value, *self.model.actuator_ctrlrange[act])
        cleaner = self.plants["ultrasonic_clean"]
        centrifuge = self.plants["centrifuge_tube"]
        crimper = self.plants["assemble_crimp_cell"]
        instrument = self.plants.get(self.active)
        for name, position in self.parking.items():
            self.data.ctrl[self.names[name]] = np.clip(28.*(position-self.q(name)), -1.4, 1.4)
        for _ in range(self.period_steps):
            if instrument is centrifuge or centrifuge.rotor_t0 is not None:
                centrifuge.update_centrifuge()
            if instrument is not None and instrument is not crimper and (
                    instrument.suction_request is not None or instrument.suction is not None):
                instrument.update_vacuum_tool()
            if instrument is crimper or crimper.press_started_at is not None:
                crimper.update_press()
            mujoco.mj_step(self.model, self.data)
            cleaner.events.extend(cleaner.cleaner.after_step())
        mujoco.mj_forward(self.model, self.data)

    def activate(self, goal):
        self.active = goal
        # Keep the original device integration rates where calibrated.
        self.model.opt.timestep = .002 if goal in {"ultrasonic_clean", "pipette_transfer"} else .0005
        self.period_steps = round(PERIOD / self.model.opt.timestep)
        # The two-arm pipette stroke needs the base to hold its wheel angles.
        self.parking = {name: self.q(name) for name in self.wheel_names} if goal == "pipette_transfer" else {}

    def physics_row(self):
        base = self.body("base_link")
        return {"t": float(self.data.time), "base_xyz": base.xpos.tolist(), "base_yaw_rad": self.yaw()}

    def yaw(self):
        base = self.body("base_link")
        return math.atan2(base.xmat[3], base.xmat[0])

    def clearance(self):
        for idx, con, names, _ in self.contacts():
            ids = self.model.geom_bodyid[con.geom]
            affected = [body_id in self.robot_bodies for body_id in ids]
            if affected.count(True) == 1 and "floor" not in names and con.dist < -.0015 and con.efc_address >= 0:
                return {"index": idx, "geoms": names, "distance_m": float(con.dist)}
        return None


class Navigation(Controller):
    def command_for(self, translation, yaw_rate):
        base = self.plant.body("base_link")
        basis = base.xmat.reshape(3, 3)
        result = {}
        for steer, drive in zip(self.plant.steers, self.plant.wheel_names, strict=True):
            pivot = int(self.model.jnt_bodyid[self.model.joint(steer).id])
            xy = (basis.T @ (self.data.xpos[pivot] - base.xpos))[:2]
            motion = translation + yaw_rate * np.array([-xy[1], xy[0]])
            speed = float(np.linalg.norm(motion))
            current = self.plant.q(steer)
            if speed < 1e-5:
                result.update({drive: 0., steer: current})
                continue
            heading = math.atan2(motion[1], motion[0])
            limits = self.model.actuator_ctrlrange[self.plant.names[steer]]
            candidates = [(heading + k*math.pi, -1. if k % 2 else 1.) for k in (-2, -1, 0, 1, 2)
                          if limits[0]+.01 < heading+k*math.pi < limits[1]-.01]
            angle, sign = min(candidates, key=lambda q: abs(q[0] - current))
            alignment = abs(angle-current)
            result.update({steer: angle, drive: sign*speed/.054 if alignment < .15 else 0.})
        return result

    def parked_arms(self):
        for arm, index in (("r", 0), ("l", 1)):
            names = [n for n in self.plant.actuator_names if f"_arm_{arm}_" in n]
            target = np.array([HOME.get(name, 0.) for name in names])
            if np.max(np.abs(target - [self.plant.q(name) for name in names])) > .12:
                raise StageFailure(f"Arm {index} has not cleared the workbench for travel")

    def posture(self, fraction):
        home = {name: value * fraction for name, value in HOME.items() if "_body_joint" in name}
        start = {name: self.plant.q(name) for name in home}
        if max(abs(home[name] - start[name]) for name in home) < .01:
            return
        for blend in np.linspace(0., 1., 36)[1:]:
            self.tick({name: (1.-blend)*start[name] + blend*target for name, target in home.items()})
            obstacle = self.plant.clearance()
            if obstacle:
                raise StageFailure(f"Torso posture contacted the workbench: {obstacle}")
        self.tick(repeat=30)
        if max(abs(self.plant.q(name) - target) for name, target in home.items()) > .018:
            raise StageFailure("Torso did not settle into the workbench posture")

    def dock(self, goal):
        self.parked_arms()
        y = STATIONS[goal]
        target = np.array([WORK_DOCK_X.get(goal, 0.), y])
        start = self.plant.physics_row()
        self.stage = "drive_to_" + goal
        steering = self.plant.steers
        wheels = self.plant.wheel_names
        self.tick({**TOOL_PARK, **dict.fromkeys(wheels, 0.)}, repeat=25)
        self.posture(1.)
        for _ in range(1050):
            base = self.plant.body("base_link")
            yaw = self.plant.yaw()
            distance = target - base.xpos[:2]
            speeds = self.data.joint("mobile_base").qvel[:2]
            if np.linalg.norm(distance) < .0035 and abs(yaw) < .009 and np.linalg.norm(speeds) < .008:
                self.tick({**dict.fromkeys(wheels, 0.), **dict.fromkeys(steering, 0.)}, repeat=35)
                final = np.asarray(self.rows[-1]["base_xyz"][:2])
                if np.linalg.norm(final-target) < .0045 and abs(self.plant.yaw()) < .012:
                    break
            basis = base.xmat.reshape(3, 3)
            travel = np.clip(3.5*distance - .25*speeds, -.225, .225)
            translation = (basis.T @ [*travel, 0.])[:2]
            yaw_rate = float(np.clip(-3.5*yaw, -.15, .15))
            self.tick(self.command_for(translation, yaw_rate))
            obstacle = self.plant.clearance()
            if obstacle:
                raise StageFailure(f"Robot contacted a fixture on the way to {goal}: {obstacle}")
        else:
            raise StageFailure(f"Docking did not settle at {goal}: {self.plant.physics_row()}")
        self.stage = "deploy_tool_" + goal
        self.posture(WORK_TORSO_FRACTION.get(goal, 1.))
        tool = TOOL_PARK.copy()
        if goal == "xs205_weigh":
            tool.update(balance_extension_1=0., balance_extension_2=0.)
        elif goal == "assemble_crimp_cell":
            tool["press_tool_slide"] = 0.
        self.tick(tool, repeat=35)
        if any(abs(self.plant.q(name)-value) > .001 for name,value in tool.items()):
            actual = {name: self.plant.q(name) for name in tool}
            raise StageFailure(f"Tool did not reach calibrated travel at {goal}: {actual}")
        return {"from": start, "to": self.plant.physics_row(), "goal_y_m": y, "error_xy_m": float(np.linalg.norm(final-target))}


class Progress:
    def __init__(self, output):
        self.path = output / "progress.jsonl"

    def __call__(self, **fields):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(fields, ensure_ascii=False) + "\n")
        print(json.dumps(fields, ensure_ascii=False), flush=True)


def observed_after_all(views):
    cleaner, balance, pipette, rotor, press = (views[g] for g in GOALS)
    return {
        "cleaning_part_remained_on_handoff": any(CLEANER_HANDOFF_PAD in names and "cleaning_part" in bodies
            for _, c, names, bodies in cleaner.contacts() if c.efc_address >= 0),
        "sample_remained_on_closed_balance": balance.physiology()["sample_on_pan"] and balance.q("balance_right_door_slide") <= .006,
        "pipette_released_and_volume_remained": (pipette.target_ul > 0 and pipette.tip_ul == 0
            and not any(pipette.holds("pipette", side) for side in "rl")
            and abs(pipette.body("pipette").xpos[2] - .89) < .07),
        "tube_remained_in_rack": bool(rotor.bench_sample_seated()),
        "pressed_stack_retained": bool(press.stack_on_fixture()) and press.suction is None,
    }


def run(scene, plans, output, *, only=None, navigate=False, seed_shift=0):
    output.mkdir(parents=True, exist_ok=False)
    report = Progress(output)
    physical = SharedPhysics(scene, plans, only or GOALS[0])
    mission = Controller(physical)
    stage_reports = []
    goals = (only,) if only else GOALS
    plan_for = {plan["goal"]: plan for plan in plans}
    dump(output/"validated-plans.json", plans)
    np.save(output/"initial-qpos.npy", physical.initial)
    try:
        error = None
        for goal in goals:
            start_tick = len(mission.rows)
            physical.activate("travel")
            drive = Navigation(physical)
            try:
                info = drive.dock(goal)
            finally:
                for row in drive.rows:
                    row["workflow_stage"] = "travel"
                    row["target_stage"] = goal
                append(mission, drive)
            report(event="docked", goal=goal, start_tick=start_tick, end_tick=len(mission.rows), **info)
            if navigate:
                continue
            start_tick = len(mission.rows)
            physical.activate(goal)
            plant = physical.plants[goal]
            cls = AdvancedLabSkills if goal in ADVANCED_INPUTS else LabSkills
            runner = cls(plant, SEEDS[goal] + seed_shift)
            trace = []
            mark = runner.mark

            def track_progress(phase):
                mark(phase)
                report(event="skill", goal=goal, phase=phase, tick=start_tick+len(runner.rows), time_s=float(physical.data.time))

            runner.mark = track_progress
            try:
                runner.execute_plan(plan_for[goal], trace)
            finally:
                for row in runner.rows:
                    row["workflow_stage"] = goal
                append(mission, runner)
                dump(output/f"{goal}-skill-audit.json", trace)
                dump(output/f"{goal}-controller-events.json", runner.events)
            checks, result = verify_lab(runner.rows, plan_for[goal], trace)
            checks["plan_executed"] = [step["step"] for step in trace if step["completed"]] == plan_for[goal]["steps"]
            if goal == "pipette_transfer":
                final = runner.rows[-1]
                rest_xy = runner.initial["pipette"][0][:2] + [.01,-.01]
                checks["pipette_stably_parked"] = (stable_support(runner.rows, "pipette", "photo_table")
                    and np.linalg.norm(np.asarray(final["poses"]["pipette"][0])[:2] - rest_xy) < .035
                    and not runner.held and not final["pipette_vacuum_active"])
                for skill, field in (("aspirate","source_dock_n"),("dispense","target_dock_n")):
                    step = next(item for item in trace if item["step"]["skill"] == skill)
                    checks[skill+"_supported_stroke"] = any(
                        row[field] > .05 and row["plunger_m"] < -.0029 and row["plunger_hand_force_n"] > .05
                        for row in runner.rows[step["start_tick"]:step["end_tick"]])
            checks = {name: bool(flag) for name, flag in checks.items()}
            record = {"goal": goal, "start_tick": start_tick, "end_tick": len(mission.rows), "checks": checks,
                      "measurements": result, "success": all(checks.values()), "integration_step_s": physical.model.opt.timestep}
            stage_reports.append(record)
            report(event="stage_acceptance", **record)
            if not record["success"]:
                raise StageFailure(f"Independent verification failed at {goal}")
    except StageFailure as exc:
        error = str(exc)
        report(event="halted", reason=error, tick=len(mission.rows), goal=physical.active)
    finally:
        mission.stage = physical.active
        mission.save(output/"raw", error)
    time = np.asarray([r["t"] for r in mission.rows])
    checks = {"one_physics_clock": bool(len(time) and np.allclose(np.diff(time), PERIOD, rtol=0., atol=1e-8)),
              "finite_state_and_commands": bool(np.isfinite(mission.qpos).all() and np.isfinite(mission.ctrl).all()),
              "no_warnings": not any(warning.number for warning in physical.data.warning),
              "five_verified_stages": [stage["goal"] for stage in stage_reports if stage["success"]] == list(GOALS)}
    if checks["five_verified_stages"]:
        checks.update({name: bool(passed) for name, passed in observed_after_all(physical.plants).items()})
    result = {"success": error is None and all(checks.values()), "checks": checks, "frames": len(time),
              "duration_s": float(time[-1]) if len(time) else 0., "error": error, "mujoco_version": mujoco.__version__,
              "navigation_only": navigate, "tested_station": only, "stages": stage_reports}
    dump(output/"workflow-acceptance.json", result)
    report(event="finished", success=result["success"], frames=len(time), stages_verified=len(stage_reports), error=error)
    return result


def append(total, segment):
    total.rows.extend(segment.rows)
    total.qpos.extend(segment.qpos)
    total.qvel.extend(segment.qvel)
    total.ctrl.extend(segment.ctrl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--station", choices=GOALS)
    parser.add_argument("--navigate", action="store_true")
    parser.add_argument("--seed-shift", type=int, default=0)
    args = parser.parse_args()
    plans = [validate(plan,[goal]) for plan,goal in zip(json.loads(args.plan.read_text(encoding="utf-8")), GOALS, strict=True)]
    result = run(args.scene, plans, args.output, only=args.station, navigate=args.navigate, seed_shift=args.seed_shift)
    for name in ("workflow-qwen.json", "api-receipts.jsonl"):
        if (args.plan.parent/name).exists():
            shutil.copy2(args.plan.parent/name, args.output/name)
    if result["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
