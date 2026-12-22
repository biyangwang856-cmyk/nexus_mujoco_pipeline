"""Publish an accepted MuJoCo episode through the platform's LeRobot v3 writer."""

import json

import numpy as np
import pyarrow as pa

from lerobot_layout import CHUNK_SIZE, DATASET_FORMAT, DATA_PATH, VIDEO_PATH
from lerobot_v3 import DATA_SIZE_MB, VIDEO_SIZE_MB, V3Shards, probe_clip
from mujoco_runner import cameras_for, dump
from o6_hand import is_o6_robot

FPS = 50
INSTRUMENT_ACTUATORS = {"centrifuge_tube": ("z32_lid_hinge", "z32_rotor_hinge"), "assemble_crimp_cell": ("press_ram_slide",)}


def stats(array):
    result = {key: np.atleast_1d(fn(array, axis=0)).tolist() for key, fn in
              (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    return {**result, "count": [len(array)]}


def resolve_actuator_qpos_addresses(plant, actuator_indices, actuator_names):
    """Map each robot actuator column to its true MuJoCo joint qpos address without index drift."""
    trnid = getattr(plant.model, "actuator_trnid", None)
    jnt_qposadr = getattr(plant.model, "jnt_qposadr", None)
    addresses = []
    for col, name in zip(actuator_indices, actuator_names, strict=True):
        if trnid is not None and jnt_qposadr is not None:
            joint_id = int(trnid[col, 0])
            if joint_id >= 0:
                addresses.append(int(jnt_qposadr[joint_id]))
                continue
        addresses.append(int(plant.model.joint(name).qposadr[0]))
    return addresses


def export_episode(output, episode, plant, instruction, acceptance, *, robot_id="g2crsb90d"):
    if acceptance["success"] is not True:
        raise ValueError("LeRobot publication requires a physical pass")
    output.mkdir()
    (output / "meta").mkdir()
    instruments = INSTRUMENT_ACTUATORS.get(acceptance["goal"], ())
    with np.load(episode / "trajectory.npz", allow_pickle=False) as raw:
        columns_robot = [i for i,name in enumerate(raw["actuator_names"]) if name not in instruments]
        names = raw["actuator_names"][columns_robot].tolist()
        addresses = resolve_actuator_qpos_addresses(plant, columns_robot, names)
        state = raw["qpos"][:-1, addresses].astype(np.float32)
        action = raw["applied_ctrl"][1:, columns_robot].astype(np.float32)
    state_names, action_names = names.copy(),names.copy()
    if "press_ram_slide" in instruments and not is_o6_robot(robot_id):
        with (episode / "physics.jsonl").open(encoding="utf-8") as record:
            rows = [json.loads(line) for line in record]
        sealed = np.asarray([row["suction_part"] is not None for row in rows[:-1]],dtype=np.float32)
        enabled = np.asarray([row["vacuum_enabled"] for row in rows[1:]],dtype=np.float32)
        state = np.column_stack((state,sealed))
        action = np.column_stack((action,enabled))
        state_names.append("right_vacuum_sealed")
        action_names.append("right_vacuum_enable")
    length = len(state)
    indices = np.arange(length, dtype=np.int64)
    columns = {"observation.state": state, "action": action, "timestamp": indices.astype(np.float32) / FPS,
               "frame_index": indices, "index": indices, "task_index": np.zeros_like(indices),
               "episode_index": np.zeros_like(indices)}
    features, statistics, data = {}, {}, {}
    for key, values in columns.items():
        feature = {"dtype": str(values.dtype), "shape": [1], "names": None}
        if values.ndim == 2:
            width = values.shape[1]
            feature.update(shape=[width], names=state_names if key == "observation.state" else action_names)
            data[key] = pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), width)
        else:
            data[key] = pa.array(values)
        features[key] = feature
        statistics[key] = stats(values)
    shards = V3Shards(output, FPS, None)
    metadata = {"episode_index": 0, "tasks": [instruction], "length": length, "dataset_from_index": 0,
                "dataset_to_index": length, **shards.add_data(pa.table(data))}
    for camera in cameras_for(robot_id):
        key = "observation.images." + camera
        features[key], statistics[key], clip = probe_clip(episode / f"{camera}.mp4", length, FPS)
        metadata.update(shards.add_video(key, clip))
    shards.finish([instruction], [metadata], [statistics])
    dump(output / "meta" / "info.json", {"codebase_version": DATASET_FORMAT, "robot_type": f"mujoco_{robot_id}",
         "total_episodes": 1, "total_frames": length, "total_tasks": 1, "chunks_size": CHUNK_SIZE,
         "data_files_size_in_mb": DATA_SIZE_MB, "video_files_size_in_mb": VIDEO_SIZE_MB, "fps": FPS,
         "splits": {"train": "0:1"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH, "features": features})
    dump(output / "control-spec.json", {"robot_id": robot_id, "actuator_names": names,"observation_fields":state_names,"action_fields":action_names,
         "instrument_actuators_in_raw_only":list(instruments),
         "observation": "measured joint positions, radians or meters by joint type",
         "action": "native actuator command applied over the next 0.02 s, position targets and wheel velocity targets",
         "wheel_actuators": plant.wheel_names, "fps": FPS, "recorded_time_origin_s": 0.02,
         "action_normalization": "native MuJoCo actuator units", "raw_observation_terminal_retained": True})
