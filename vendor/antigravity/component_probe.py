"""Measure scene preconditions before launching a full robot episode."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from plant import Plant


HOME = {
    "idx01_body_joint1": -0.72,
    "idx02_body_joint2": 1.16,
    "idx03_body_joint3": -0.44,
    "idx21_arm_l_joint1": 1.27,
    "idx22_arm_l_joint2": -0.4,
    "idx24_arm_l_joint4": -1.62,
    "idx61_arm_r_joint1": -1.27,
    "idx62_arm_r_joint2": 0.4,
    "idx64_arm_r_joint4": -1.62,
}


def fixtures(plant):
    plant.reset(HOME)
    for _ in range(55):
        plant.step()
    empty = plant.physics_row()
    base0 = np.array(empty["base_xyz"])
    # External force only on the isolated rail probe. The production
    # rollout uses actuator commands and fingertip contact for both strokes.
    door = plant.model.body("xpr_right_door").id
    force = plant.data.xfrc_applied[door]
    force[0] = 1.1
    rail = []
    for _ in range(48):
        plant.step()
        rail.append(plant.q("right_door_slide"))
    force[0] = -1.1
    for _ in range(48):
        plant.step()
    force[:] = 0
    closed = plant.q("right_door_slide")
    # Independent goal controls for the sensor: reinitialize the particles
    # directly over the dish for a positive load test. This is a fixture
    # calibration and does not become part of a robot episode.
    plant.reset(HOME)
    for _ in range(55):
        plant.step()
    plant.tare_n = plant.load_n()
    dish = plant.body("petri_dish").xpos.copy()
    for i, name in enumerate(plant.particles):
        joint = plant.model.body(name).jntadr[0]
        address = plant.model.jnt_qposadr[joint]
        plant.data.qpos[address:address+3] = dish + (
            0.0055 * ((i % 4)-1.5), 0.006*((i//4)-1), 0.025)
    for _ in range(100):
        plant.step()
    loaded = plant.physics_row()
    plant.reset(HOME)
    for _ in range(55):
        plant.step()
    opening = []
    for closure in np.linspace(0, 1, 9):
        for _ in range(14):
            plant.step(plant.grip(closure))
        a, b = [plant.body(f"gripper_r_support_link{i}").xpos.copy() for i in (1, 2)]
        plant_tcp = plant.site("tcp_r")
        opening.append({
            "closure": float(closure),
            "centers_m": float(np.linalg.norm(a-b)),
            "local_fingers": [(plant_tcp.xmat.reshape(3,3).T @ (x-plant_tcp.xpos)).tolist()
                              for x in (a,b)],
        })
    contacts_at_home = [
        {"geoms": names, "distance_m": con.dist} for _i, con, names, _b in plant.contacts()
        if con.dist < -0.002
    ]
    plant.reset(HOME)
    for _ in range(50):
        plant.step()
    start = plant.body("base_link").xpos.copy()
    for _ in range(115):
        plant.step({name: -1.1 for name in plant.wheel_names})
    for _ in range(50):
        plant.step({name: 0 for name in plant.wheel_names})
    displacement = plant.body("base_link").xpos - start
    return {
        "robot_tasks_executed": 0,
        "scene_dimensions": {"nq": plant.model.nq, "nv": plant.model.nv, "nu": plant.model.nu},
        "empty": empty,
        "loaded": loaded,
        "rail": {"max_m": max(rail), "reclosed_m": closed,
                 "passes": max(rail) > 0.100 and abs(closed) < 0.005},
        "pan": {"passes": abs(loaded["net_grams"] - 1.25) < 0.02
                  and loaded["particles_in_dish"] == plant.particle_count},
        "gripper": opening,
        "home_contacts_after_closure": contacts_at_home,
        "home_drift_m": float(np.linalg.norm(base0[:2])),
        "wheel_probe": {"xyz_m": displacement.tolist(),
                        "passes": bool(displacement[0] < -0.10 and abs(displacement[1]) < 0.025)},
        "warnings": [int(w.number) for w in plant.data.warning],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    plant = Plant(args.scene)
    results = fixtures(plant)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k not in ("gripper", "home_contacts_after_closure")}))


if __name__ == "__main__":
    main()
