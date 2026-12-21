"""Write one data-only O6 recording using the platform's LeRobot v3 shard writer."""

import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa

from lerobot_layout import CHUNK_SIZE, DATASET_FORMAT, DATA_PATH, VIDEO_PATH
from lerobot_v3 import DATA_SIZE_MB, VIDEO_SIZE_MB, V3Shards, probe_clip

from .render import CAMERAS
from .source import digest, dump
from .trajectory import ACTION, ACTUATORS, FPS, INSTRUCTION, STATE, STRIDE


def columns(raw):
    with np.load(raw / "trajectory.npz", allow_pickle=False) as data:
        indices = [data["actuator_names"].tolist().index(name) for name in ACTUATORS]
        state = data["state"][:-1]
        action = data["applied_ctrl"][1:, indices]
        chunk = data["action_chunk"]
        stages = data["stage_chunk"]
        length = len(action)
        if (
            not length
            or state.shape != (length, len(STATE))
            or chunk.shape != (length, STRIDE, len(ACTION))
            or stages.shape != (length, STRIDE)
            or not np.array_equal(action, chunk[:, 0])
            or not np.array_equal(data["stage"][:-1], stages[:, 0])
            or not np.array_equal(data["control_index"], np.arange(length + 1) * STRIDE)
            or not np.allclose(data["time_s"], np.arange(length + 1) / FPS, rtol=0, atol=1e-10)
            or not np.isfinite(state).all()
            or not np.isfinite(chunk).all()
        ):
            raise ValueError("Misaligned state, control or stage data")
    index = np.arange(length, dtype=np.int64)
    return {
        "observation.state": (state.astype(np.float32), STATE),
        "action": (action.astype(np.float32), ACTION),
        "action_chunk": (
            chunk.reshape(length, -1).astype(np.float32),
            [f"t+{4 * i}ms/{name}" for i in range(STRIDE) for name in ACTION],
        ),
        "stage_chunk": (stages, [f"t+{4 * i}ms" for i in range(STRIDE)]),
        "timestamp": (index.astype(np.float32) / FPS, None),
        "frame_index": (index, None),
        "index": (index, None),
        "episode_index": (np.zeros_like(index), None),
        "task_index": (np.zeros_like(index), None),
    }


def export(raw: Path, output: Path, *, review: bool):
    audit = json.loads((raw / "independent-acceptance.json").read_bytes())
    imported = (
        review
        and audit.get("recording_only") is True
        and audit.get("replay_matches") is None
        and audit.get("success") is False
        and audit.get("timeline_sha256") == digest(raw / "timeline.npz")
    )
    if (
        (not imported and audit.get("replay_matches") is not True)
        or audit.get("completed") is not True
        or audit.get("errors") != []
    ):
        raise ValueError("Expected a complete, reproducible recording or a verified review import")
    if not review and (
        audit.get("success") is not True
        or audit.get("passed") is not True
        or audit.get("failures") != []
        or audit.get("recording_only", False)
    ):
        raise ValueError("Training requires strict physical acceptance")
    numeric = columns(raw)
    length = len(numeric["index"][0])
    output.mkdir(parents=True)
    (output / "meta").mkdir()
    features, stats, data = {}, {}, {}
    for key, (values, names) in numeric.items():
        features[key] = {
            "dtype": str(values.dtype),
            "shape": [len(names) if names else 1],
            "names": names,
        }
        data[key] = (
            pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), len(names))
            if names
            else pa.array(values)
        )
        stats[key] = {
            name: np.atleast_1d(fn(values, axis=0)).tolist()
            for name, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))
        }
        stats[key]["count"] = [length]
    shards = V3Shards(output, FPS, None)
    metadata = {
        "episode_index": 0,
        "tasks": [INSTRUCTION],
        "length": length,
        "dataset_from_index": 0,
        "dataset_to_index": length,
        **shards.add_data(pa.table(data)),
    }
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        features[key], stats[key], clip = probe_clip(raw / f"{camera}.mp4", length, FPS)
        metadata.update(shards.add_video(key, clip))
    shards.finish([INSTRUCTION], [metadata], [stats])
    dump(
        output / "meta/info.json",
        {
            "codebase_version": DATASET_FORMAT,
            "robot_type": "mujoco_g2crsb_o6",
            "fps": FPS,
            "total_episodes": 1,
            "total_frames": length,
            "total_tasks": 1,
            "chunks_size": CHUNK_SIZE,
            "data_files_size_in_mb": DATA_SIZE_MB,
            "video_files_size_in_mb": VIDEO_SIZE_MB,
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": features,
            "splits": {"validation" if review else "train": "0:1"},
        },
    )
    for name in (
        "control-spec.json",
        "independent-acceptance.json",
        "cameras.json",
        "timeline.json",
    ):
        shutil.copyfile(raw / name, output / name)
