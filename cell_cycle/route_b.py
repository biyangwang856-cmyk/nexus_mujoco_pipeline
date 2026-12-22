"""Import the pinned station capture with its complete native control stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from nexus.core.contracts import AcceptanceReport, EpisodeBundle
from nexus.core.errors import ValidationError
from nexus.data.exporter import LeRobotV3Writer
from nexus.data.ingest import ingest_dataset
from nexus.data.lerobot_v3 import write_json
from nexus.rendering.mujoco_renderer import render_episode
from nexus.scenes.scene_registry import SceneRegistry
from . import replay, trajectory
from .acceptance import evaluate
from .source import verify


def _channels(model, record):
    ids = [model.actuator(name).id for name in trajectory.ACTUATORS]
    joints = [model.joint(name).id for name in trajectory.STATE]
    if not np.array_equal(model.actuator_trnid[ids, 0],
                          [model.joint(name).id for name in trajectory.ACTION]):
        raise ValidationError("Incorrect station joint transmissions")
    return ids, record["qpos"][::trajectory.STRIDE, model.jnt_qposadr[joints]]


def convert_recording(source: Path, output: Path, *, width=160, height=120) -> Path:
    """Keep the recorded observations in a validation split, including the final 4 ms."""
    source, output = Path(source).resolve(), Path(output)
    record = replay._load(source, verify(source))
    audit = evaluate(source)
    if audit["errors"] or not audit["completed"]:
        raise ValidationError(f"Incomplete station recording: {audit['errors']}")
    model, _ = replay.start_station(source, record)
    ids, states = _channels(model, record)
    commands = record["ctrl"][:, ids]
    stride = trajectory.STRIDE
    frames = [dict(time=float(record["t"][i]), qpos=record["qpos"][i], ctrl=record["ctrl"][i],
                   state=states[j], action=commands[i]) for j, i in enumerate(range(0, len(commands), stride))]
    # This is an audit of the source recording, not a claim of successful assembly.
    validation = AcceptanceReport(True, {"source_verified": True, "complete": audit["completed"]})
    bundle = EpisodeBundle(source / "scene.xml", "g2_o6", trajectory.INSTRUCTION, frames,
                           ("overview",), validation, trajectory.FPS, trajectory.STATE,
                           trajectory.ACTUATORS, action_timing="next_interval")
    with LeRobotV3Writer(output, split="validation") as writer, TemporaryDirectory() as temp:
        rendered = render_episode(bundle, Path(temp), width, height, rgb_only=True)
        writer.add_episode(bundle, rendered)
        write_json(writer.root / "meta/recording.json",
                   dict(source=str(source), control_hz=trajectory.FPS * stride, audit=audit))
        # At camera instants store only the residual needed to recover the
        # native float64 command from the actual float32 LeRobot action.
        commands[::stride] -= commands[::stride].astype(np.float32)
        np.save(writer.root / "meta/subframes.npy", commands, allow_pickle=False)
    return output


def _native_reference(source, record):
    """Forward the authenticated, unconverted commands on a second local model."""
    model, data = replay.start_station(source, record)
    positions = np.empty_like(record["qpos"])
    positions[0] = data.qpos
    for i, drive in enumerate(replay.advance_station(model, data, record, record["ctrl"]), 1):
        positions[i] = data.qpos
    return positions, replay.state(model, data), drive.rest


class StationRecording:
    """Operate the press and contact models at the source solver cadence."""

    def __init__(self, dataset, actions, states, fps):
        config = json.loads((dataset / "meta/recording.json").read_bytes())
        self.source = Path(config["source"])
        self.xml = self.source / "scene.xml"
        self.record = replay._load(self.source, verify(self.source))
        self.model, self.data = replay.start_station(self.source, self.record)
        self.audit = evaluate(self.source)
        ids, observations = _channels(self.model, self.record)
        commands = np.load(dataset / "meta/subframes.npy", allow_pickle=False)
        if (fps != trajectory.FPS or config["control_hz"] != fps * trajectory.STRIDE
                or commands.dtype != np.float64 or commands.shape != (len(self.record["ctrl"]), len(ids))
                or not np.array_equal(actions, self.record["ctrl"][::trajectory.STRIDE, ids].astype(np.float32))
                or actions.shape != commands[::trajectory.STRIDE].shape
                or not np.array_equal(states, observations.astype(np.float32))):
            raise ValidationError("Station dataset differs from the pinned observation timeline")
        commands[::trajectory.STRIDE] += actions
        self.ctrl = np.zeros_like(self.record["ctrl"])
        self.ctrl[:, ids] = commands
        if not np.array_equal(self.ctrl, self.record["ctrl"]):
            raise ValidationError("Station actions differ from the authenticated native targets")
        self.actions = actions
        self.meta = dict(cameras=["overview"], instruments={}, gates={
            "gravity": np.array_equal(self.model.opt.gravity, [0, 0, -9.81]),
            "no_weld": mj.mjtEq.mjEQ_WELD not in self.model.eq_type,
        })

    def integrate(self, observe):
        """Compare every local pose, integration endpoint and deformation exactly.

        The capture platform's original qpos and physical audit remain separate
        evidence. Solver builds on other platforms can diverge at first contact.
        """
        record, model, data = self.record, self.model, self.data
        positions = np.empty_like(record["qpos"])
        positions[0] = data.qpos
        stride = trajectory.STRIDE
        with ThreadPoolExecutor(max_workers=1) as pool:
            baseline = pool.submit(_native_reference, self.source, record)
            observe(str(record["stage"][0]), self.actions[0])
            for i, drive in enumerate(replay.advance_station(model, data, record, self.ctrl), 1):
                positions[i] = data.qpos
                if i % stride == 0 and i < len(self.ctrl):
                    observe(str(record["stage"][i]), self.actions[i // stride])
            expected, endpoint, plastic = baseline.result()
        fidelity = (np.array_equal(positions, expected)
                    and np.array_equal(replay.state(model, data), endpoint)
                    and np.array_equal(drive.rest, plastic))
        checks = dict(stable=not data.warning.number.any(), replay_fidelity=fidelity,
                      recording_complete=self.audit["completed"] and not self.audit["errors"],
                      native_duration=bool(abs(data.time - record["t"][-1]) < 1e-8))
        details = dict(stages=np.unique(record["stage"]).tolist(), control_rows=len(self.ctrl),
                       physics_steps=int(record["solver_steps"].sum()), duration_s=data.time,
                       mujoco_version=mj.__version__, local_reference="native controls on this solver",
                       local_max_qpos_error=float(np.abs(positions - expected).max()),
                       source_qpos_exact=np.array_equal(positions, record["qpos"]),
                       source_max_qpos_error=float(np.abs(positions - record["qpos"]).max()),
                       source_physical_acceptance=self.audit["passed"], source_failures=self.audit["failures"])
        return checks, details


def import_recording(source: Path, output: Path, *, width=160, height=120) -> dict:
    output = Path(output)
    dataset = convert_recording(source, output / "dataset", width=width, height=height)
    scene = SceneRegistry().get(trajectory.GOAL)
    return ingest_dataset(dataset, scene.robot, scene, output / "ingested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    args = parser.parse_args()
    print(json.dumps(import_recording(**vars(args)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
