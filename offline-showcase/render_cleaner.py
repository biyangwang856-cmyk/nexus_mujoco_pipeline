"""Render a recorded cleaner rollout for the offline showcase."""
import argparse
import json
from pathlib import Path

import numpy as np

from lab_runner import LabPlant
from render_run import write_video

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.attempt / "raw"
    plan = json.loads((args.attempt / "executed-plan.json").read_text(encoding="utf-8"))
    audit = json.loads((raw / "independent-acceptance.json").read_text(encoding="utf-8"))
    if audit["goal"] != "ultrasonic_clean":
        parser.error("Expected a cleaner attempt")
    plant = LabPlant(args.attempt / "scene.xml", "ultrasonic_clean", plan)
    with (raw / "physics.jsonl").open(encoding="utf-8") as records:
        rows = [json.loads(line) for line in records if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(raw / "trajectory.npz", allow_pickle=False) as trajectory:
        receipt = write_video(plant, trajectory, rows, args.output, "workcell", audit["success"],
                              resolution=(480, 360), shadows=False, interval=1, last_tick=len(rows)-1,
                              overlay=True)
    args.output.with_suffix(".readback.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
