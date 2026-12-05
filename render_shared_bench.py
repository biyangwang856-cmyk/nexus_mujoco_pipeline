"""Render the single recorded laboratory timeline from synchronized cameras."""

import argparse
import json
from pathlib import Path

import numpy as np

from mujoco_runner import dump
from plant import Plant
from render_run import write_video


VIEWS = {
    "overview": (1280, 720),
    "overhead": (1280, 720),
    "left_wrist": (800, 600),
    "right_wrist": (800, 600),
}


class RenderView(Plant):
    def __init__(self, scene):
        self.load_scene(scene)

    def update_display(self, _grams):
        pass

    def render_state(self, row):
        self.model.geom("transfer_target_liquid").rgba[3] = .55 if row.get("transferred_ul", 0) else 0.
        active = row.get("rotor_running_display", False)
        self.model.geom("z32_indicator").rgba[:] = (.16, .70, .26, 1.) if active else (.31, .33, .33, 1.)


def display_rows(path):
    target_ul = 0.
    rotor_active = False
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        target_ul = row.get("target_ul", target_ul)
        rotor_active = row.get("rotor_running", rotor_active)
        prefix = {
            "ultrasonic_clean": "1 Clean",
            "xs205_weigh": "2 Weigh",
            "pipette_transfer": "3 Pipette",
            "centrifuge_tube": "4 Centrifuge",
            "assemble_crimp_cell": "5 Assemble and crimp",
            "travel": "Travel",
        }[row["workflow_stage"]]
        phase = f"{prefix} | {row['phase']}"
        if prefix == "2 Weigh" and row["phase"] in {"06_read_balance", "settled"}:
            phase += f" | {row['pan_g']:.2f} g"
        if prefix == "3 Pipette" and target_ul > 0.:
            phase += f" | {target_ul:.1f} uL"
        yield {**row, "phase": phase, "transferred_ul": target_ul, "rotor_running_display": rotor_active}


def render(scene, run, view, *, diagnostic, interval):
    audit = json.loads((run/"workflow-acceptance.json").read_text(encoding="utf-8"))
    if not audit["success"] and not diagnostic:
        raise ValueError("Explicit --diagnostic is required to render an unaccepted run")
    raw = run/"raw"
    destination = run/"videos"
    destination.mkdir(exist_ok=True)
    frames = list(display_rows(raw/"physics.jsonl"))
    last = len(frames)
    plant = RenderView(scene)
    with np.load(raw/"trajectory.npz", allow_pickle=False) as arrays:
        time = arrays["time_s"]
        if len(time) != last or not np.allclose(time, [r["t"] for r in frames], atol=1e-9, rtol=0):
            raise ValueError("Physics rows and state stream are unsynchronized")
        trajectory = {"qpos": arrays["qpos"], "qvel": arrays["qvel"]}
        result = write_video(plant, trajectory, frames, destination/f"{view}.mp4", view,
                             audit["success"], VIEWS[view], shadows=False, interval=interval)
    result.update(simulated_duration_s=float(time[-1]), accepted=audit["success"])
    dump(destination/f"{view}-video-audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "scene_ticks"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("view", choices=VIEWS)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--interval", type=int, choices=(1, 2, 5), default=2)
    args = parser.parse_args()
    render(args.scene, args.run, args.view, diagnostic=args.diagnostic, interval=args.interval)


if __name__ == "__main__":
    main()
