"""Render recorded physical states and verify the encoded MP4 streams."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from plant import Plant


def write_video(plant, trajectory, evidence, destination, camera, full, resolution=(800, 600), shadows=True,
                *, interval=2, last_tick=None, overlay=True):
    fps = 50 // interval
    renderer = mujoco.Renderer(plant.model, height=resolution[1], width=resolution[0])
    count = 0
    indices = list(range(0, len(evidence) if last_tick is None else last_tick, interval))
    with av.open(str(destination), "w") as handle:
        stream = handle.add_stream("libx264", rate=fps)
        stream.width, stream.height = resolution
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "19", "preset": "fast"}
        for idx in indices:
            plant.data.qpos[:] = trajectory["qpos"][idx]
            plant.data.qvel[:] = trajectory["qvel"][idx]
            mujoco.mj_forward(plant.model, plant.data)
            record = evidence[idx]
            plant.update_display(record.get("net_grams"))
            if hasattr(plant, "render_state"):
                plant.render_state(record)
            renderer.update_scene(plant.data, camera=camera)
            if not shadows:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            pixels = renderer.render()
            reading = record.get("net_grams")
            label = f"{record['phase']}   {record['t']:.2f} s"
            if reading is not None:
                label += f"   net {reading:.2f} g"
            if not full:
                label = "DIAGNOSTIC   " + label
            if overlay:
                image = Image.fromarray(pixels)
                pen = ImageDraw.Draw(image)
                pen.rectangle((8, 8, 728, 34), fill=(20,24,33))
                pen.text((15, 14), label, fill=(236,243,248))
                pixels = np.asarray(image)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = count
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                handle.mux(packet)
            count += 1
        for packet in stream.encode():
            handle.mux(packet)
    renderer.close()
    with av.open(str(destination)) as handle:
        timestamps = [decoded.time for decoded in handle.decode(video=0)]
    if len(timestamps) != len(indices) or not np.allclose(timestamps, np.arange(len(indices))/fps):
        raise RuntimeError(f"Video readback failed {destination.name}")
    return {"file": destination.name, "camera": camera, "decoded_frames": len(timestamps),
            "fps": fps, "scene_ticks": indices}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cameras", nargs="+", default=["wide","balance_close","wrist_r"])
    args = p.parse_args()
    plant = Plant(args.scene)
    if not args.run.is_dir():
        raise FileNotFoundError(args.run)
    scene_header = json.loads((args.run/"independent-acceptance.json").read_text())
    full = scene_header["success"]
    evidence = [json.loads(x) for x in (args.run/"physics.jsonl").read_text().splitlines()]
    audits = []
    with np.load(args.run/"trajectory.npz", allow_pickle=False) as traj:
        for camera in args.cameras:
            prefix = "episode" if full else "diagnostic"
            target = args.run/f"{prefix}-{camera}.mp4"
            audits.append(write_video(plant,traj,evidence,target,camera,full))
    (args.run/"video-readback.json").write_text(json.dumps(audits, indent=2)+"\n")


if __name__ == "__main__":
    main()
