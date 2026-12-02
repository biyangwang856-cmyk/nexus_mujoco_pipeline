"""Recompute success from saved observations and commands, independently of the controller."""

import argparse
import json
from pathlib import Path

import numpy as np


REQUIRED_PHASES = (
    "tare", "open_right_door", "grasp_vial", "enter_right_opening", "pour",
    "withdraw_vial", "return_vial", "close_right_door", "retract_arms",
    "reverse_base", "settled",
)


def verify(folder):
    rows = [json.loads(line) for line in (folder/"physics.jsonl").read_text(encoding="utf-8").splitlines()]
    if not rows:
        return {"success": False, "checks": {"rows": False}}
    with np.load(folder/"trajectory.npz", allow_pickle=False) as trajectory:
        q, u, t = trajectory["qpos"], trajectory["applied_ctrl"], trajectory["time_s"]
    phases = list(dict.fromkeys(row["phase"] for row in rows))
    checks = {}
    checks["ordered_actions"] = tuple(x for x in phases if x != "settle") == REQUIRED_PHASES
    checks["synchronized"] = (
        len(q) == len(u) == len(rows) == len(t)
        and np.allclose(t, [r["t"] for r in rows], atol=1e-8)
        and np.allclose(np.diff(t), 0.02, atol=1e-7)
        and np.all(np.isfinite(q)) and np.all(np.isfinite(u))
    )
    phase = {name: [r for r in rows if r["phase"]==name] for name in phases}
    tare = next((r for r in phase.get("tare",[]) if r["tare_n"] is not None), None)
    checks["empty_dish_tared"] = (
        tare is not None and tare["particles_in_dish"] == 0
        and abs(tare["net_grams"]) < 0.05 and tare["tare_n"] > 0.1
    )
    opened = max((r["door_m"] for r in phase.get("open_right_door",[])), default=0)
    checks["physical_open"] = opened >= 0.093 and any(
        r.get("door_handle_force_n",0) > 0.15 for r in phase.get("open_right_door",[]))
    initial_vial_z = rows[0]["vial_xyz"][2]
    lifted = max((r["vial_xyz"][2]-initial_vial_z for r in phase.get("grasp_vial",[])
                  if r["vial_two_finger_contact"]), default=0)
    checks["right_hand_lift"] = lifted >= 0.055
    n = max(row["particles_in_vial"] for row in rows)
    insertion = phase.get("enter_right_opening", []) + phase.get("pour", [])
    checks["bottle_mouth_inside"] = any(
        r["door_m"] > 0.090 and r["vial_mouth_xyz"][1] > -0.019
        and r["vial_two_finger_contact"] for r in insertion)
    after = rows[-25:]
    checks["sample_in_dish"] = n == 12 and len(after) == 25 and all(
        r["particles_in_dish"] == n and r["particles_in_vial"] == 0 for r in after)
    checks["vial_released_on_table"] = all(
        np.linalg.norm(np.array(r["vial_xyz"])-rows[0]["vial_xyz"]) < 0.030
        and not r["vial_two_finger_contact"] for r in after)
    checks["door_physically_reclosed"] = all(abs(r["door_m"]) < 0.010 for r in after) and any(
        r.get("door_contact_force_n",r.get("door_handle_force_n",0)) > 0.15
        for r in phase.get("close_right_door",[]))
    last = np.array(rows[-1]["base_xyz"])
    start_retreat = phase.get("reverse_base", [rows[-1]])[0]["base_xyz"]
    distance = last - start_retreat
    checks["base_reversed"] = distance[0] < -0.16 and abs(distance[1]) < 0.05
    checks["both_arms_retracted"] = all(
        abs(rows[-1][key][0]-last[0]-(rows[0][key][0]-rows[0]["base_xyz"][0])) < 0.08
        for key in ("left_tcp","right_tcp"))
    readings = [r["net_grams"] for r in after if r["net_grams"] is not None]
    checks["stable_net_mass"] = len(readings) == 25 and (
        abs(float(np.median(readings))-1.25) < 0.015 and np.std(readings) < 0.025)
    checks = {k: bool(v) for k,v in checks.items()}
    return {"success": all(checks.values()), "checks": checks, "frames": len(rows),
            "seconds": rows[-1]["t"], "max_door_m": opened, "vial_lift_m": lifted,
            "retreat_xyz_m": distance.tolist(),
            "final_net_grams": float(np.median(readings)) if readings else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    d = parser.parse_args().folder
    r = verify(d)
    (d/"independent-acceptance.json").write_text(json.dumps(r, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(r))
    raise SystemExit(0 if r["success"] else 2)


if __name__ == "__main__":
    main()
