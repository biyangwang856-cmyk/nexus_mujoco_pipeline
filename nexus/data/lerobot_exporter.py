"""Publish one accepted episode with the platform's native LeRobot v3 writer."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nexus import enable_legacy_imports
from nexus.core.contracts import EpisodeBundle, check_id

enable_legacy_imports()
import lerobot_layout as layout
import lerobot_v3 as v3


_MANIFEST = "files-manifest.json"
_INDICES = ("frame_index", "index", "episode_index", "task_index")


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _manifest(root: Path) -> dict:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != root / _MANIFEST:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            files.append({"path": path.relative_to(root).as_posix(),
                          "bytes": path.stat().st_size, "sha256": digest})
    return {"files": files}


def _numeric(bundle: EpisodeBundle) -> tuple[pa.Table, dict, dict]:
    indices = np.arange(len(bundle.frames), dtype=np.int64)
    timestamps = np.asarray([frame["time"] for frame in bundle.frames], dtype=np.float64)
    if not np.allclose(timestamps - timestamps[0], indices / bundle.fps,
                       rtol=0, atol=v3.TIME_TOLERANCE_S):
        raise ValueError("Episode timestamps do not match the recording fps")
    values = {"timestamp": (indices / bundle.fps).astype(np.float32),
              "frame_index": indices, "index": indices, "episode_index": np.zeros_like(indices),
              "task_index": np.zeros_like(indices)}
    features = {key: {"dtype": str(array.dtype), "shape": [1], "names": None}
                for key, array in values.items()}
    columns = {key: pa.array(array) for key, array in values.items()}
    for field, key, names in (("state", "observation.state", bundle.state_names),
                              ("action", "action", bundle.action_names)):
        array = np.asarray([frame[field] for frame in bundle.frames], dtype=np.float32)
        if array.ndim != 2 or array.shape[1] == 0 or not np.isfinite(array).all():
            raise ValueError(f"Expected finite, fixed-width {field} vectors")
        width = array.shape[1]
        labels = list(names) if names else [f"{field}_{index}" for index in range(width)]
        if len(labels) != width or len(set(labels)) != width:
            raise ValueError(f"Invalid {field} field names")
        features[key] = {"dtype": "float32", "shape": [width], "names": labels}
        columns[key] = pa.FixedSizeListArray.from_arrays(pa.array(array.ravel()), width)
        values[key] = array
    statistics = {}
    for key, array in values.items():
        statistics[key] = {name: np.atleast_1d(fn(array, axis=0)).tolist()
                           for name, fn in (("min", np.min), ("max", np.max),
                                            ("mean", np.mean), ("std", np.std))}
        statistics[key]["count"] = [len(array)]
    return pa.table(columns), features, statistics


def export_episode(bundle: EpisodeBundle, rendered: Mapping[str, Mapping[str, Path]],
                   output: Path) -> Path:
    """Publish atomically after verifying the numeric shard and every camera clip."""
    if (bundle.acceptance.accepted is not True or not bundle.acceptance.checks
            or not all(bundle.acceptance.checks.values())):
        raise ValueError("LeRobot publication requires an accepted episode")
    if not bundle.frames or not bundle.cameras or bundle.fps <= 0:
        raise ValueError("Expected frames, cameras and a positive fps")
    if len(set(bundle.cameras)) != len(bundle.cameras) or set(rendered) != set(bundle.cameras):
        raise ValueError("Episode and rendered camera names must match")
    table, features, stats = _numeric(bundle)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dataset destination is not empty: {output}")
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        (root / "meta").mkdir()
        # One clip per camera uses the vendor's packet-preserving copy path.
        shards = v3.V3Shards(root, bundle.fps, ffmpeg=None)
        episode = {"episode_index": 0, "tasks": [bundle.instruction], "length": len(table),
                   "dataset_from_index": 0, "dataset_to_index": len(table), **shards.add_data(table)}
        for name in bundle.cameras:
            key = f"observation.images.{check_id(name)}"
            path = Path(rendered[name]["rgb"])
            features[key], stats[key], clip = v3.probe_clip(path, len(table), bundle.fps)
            episode.update(shards.add_video(key, clip))
        shards.finish([bundle.instruction], [episode], [stats])
        _write_json(root / "meta/info.json", {
            "codebase_version": layout.DATASET_FORMAT, "robot_type": bundle.robot,
            "total_episodes": 1, "total_frames": len(table), "total_tasks": 1,
            "chunks_size": layout.CHUNK_SIZE, "data_files_size_in_mb": v3.DATA_SIZE_MB,
            "video_files_size_in_mb": v3.VIDEO_SIZE_MB, "fps": bundle.fps,
            "splits": {"train": "0:1"}, "data_path": layout.DATA_PATH,
            "video_path": layout.VIDEO_PATH, "features": features,
        })
        _write_json(root / "control-spec.json", {
            "robot": bundle.robot, "fps": bundle.fps,
            "recorded_time_origin_s": float(bundle.frames[0]["time"]),
            "observation_fields": features["observation.state"]["names"],
            "action_fields": features["action"]["names"],
            "observation": "Measured robot state at the recorded timestamp",
            "action": "Actuator commands in native units",
            "action_timing": bundle.action_timing,
        })
        _write_json(root / _MANIFEST, _manifest(root))
        verify_dataset(root)
        root.replace(output)
    return output


def verify_dataset(output: Path) -> dict:
    """Read back a single-episode v3 export, checking schema, timing, clips and hashes."""
    root = Path(output)
    info = layout.dataset_info(root)
    length, fps = info["total_frames"], info["fps"]
    if (info["codebase_version"] != layout.DATASET_FORMAT or length <= 0 or fps <= 0
            or info["total_episodes"] != 1 or info["total_tasks"] != 1):
        raise ValueError("Expected a single nonempty v3 episode")
    table = pq.read_table(root / v3.shard_location(layout.DATA_PATH, 0)[0])
    features = info["features"]
    schema = {key: pa.int64() for key in _INDICES}
    schema["timestamp"] = pa.float32()
    for key in ("observation.state", "action"):
        schema[key] = pa.list_(pa.float32(), features[key]["shape"][0])
    if dict(zip(table.column_names, table.schema.types)) != schema:
        raise ValueError("Numeric Parquet schema differs from the expected v3 features")
    tasks = pq.read_table(root / "meta/tasks.parquet")
    episodes = pq.read_table(root / v3.shard_location(layout.EPISODE_PATH, 0)[0])
    if tasks.schema != pa.schema({"task_index": pa.int64(), "task": pa.string()}):
        raise ValueError("Unexpected task schema")
    indices = ("episode_index", "length", "dataset_from_index", "dataset_to_index",
               "data/chunk_index", "data/file_index", "meta/episodes/chunk_index",
               "meta/episodes/file_index")
    required = {key: pa.int64() for key in indices}
    required["tasks"] = pa.list_(pa.string())
    cameras = [key for key, feature in features.items() if feature["dtype"] == "video"]
    if not cameras:
        raise ValueError("Missing video features")
    for key in cameras:
        required.update({f"videos/{key}/chunk_index": pa.int64(), f"videos/{key}/file_index": pa.int64(),
                         f"videos/{key}/from_timestamp": pa.float64(), f"videos/{key}/to_timestamp": pa.float64()})
    actual = dict(zip(episodes.column_names, episodes.schema.types))
    if any(actual.get(key) != dtype for key, dtype in required.items()):
        raise ValueError("Unexpected episode schema")
    if len(table) != length or len(tasks) != 1 or len(episodes) != 1:
        raise ValueError("Unexpected number of Parquet rows")
    episode, = episodes.to_pylist()
    if (any(episode[key] != 0 for key in required if key.endswith(("/chunk_index", "/file_index")))
            or episode["length"] != length or episode["dataset_from_index"] != 0
            or episode["dataset_to_index"] != length or episode["episode_index"] != 0
            or episode["tasks"] != tasks["task"].to_pylist() or tasks["task_index"][0].as_py() != 0):
        raise ValueError("Parquet episode metadata disagrees with its rows")
    indices = np.arange(length)
    for key in _INDICES:
        expected = indices if key in {"frame_index", "index"} else np.zeros_like(indices)
        if not np.array_equal(table[key].to_numpy(), expected):
            raise ValueError(f"Invalid {key} in numeric rows")
    if not np.allclose(table["timestamp"].to_numpy(), indices / fps, rtol=0,
                       atol=v3.TIME_TOLERANCE_S):
        raise ValueError("Parquet timestamps do not match video timing")
    for key in cameras:
        check_id(key.removeprefix("observation.images."))
        path = root / v3.shard_location(layout.VIDEO_PATH, 0, video_key=key)[0]
        feature, _, _ = v3.probe_clip(path, length, fps)
        prefix = f"videos/{key}/"
        if (feature != features[key] or episode[prefix + "from_timestamp"] != 0
                or episode[prefix + "to_timestamp"] != length / fps):
            raise ValueError(f"Video metadata or offsets do not match {key}")
    if json.loads((root / _MANIFEST).read_bytes()) != _manifest(root):
        raise ValueError("Dataset files do not match the manifest")
    return info
