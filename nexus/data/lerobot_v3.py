"""Native LeRobot v3.0 layout, Arrow schemas and frame-weighted statistics."""
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DATASET_FORMAT = "v3.0"
CHUNK_SIZE = 1000
DATA_SIZE_MB = 100
VIDEO_SIZE_MB = 200
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODE_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
MANIFEST = "files-manifest.json"
TIME_TOLERANCE_S = .001
INDICES = ("frame_index", "index", "episode_index", "task_index")
VECTORS = ("observation.state", "action")
TASK_SCHEMA = pa.schema({"task_index": pa.int64(), "task": pa.string()})
LINEAGE_FIELDS = ("seed", "task_hash", "scene_hash", "git_commit", "planner", "parent_episode_id")


def shard(root: Path, pattern: str, chunk: int, file: int, key: str = "") -> Path:
    return root / pattern.format(chunk_index=chunk, file_index=file, video_key=key)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def manifest(root: Path) -> dict:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != root / MANIFEST:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            files.append({"path": path.relative_to(root).as_posix(),
                          "bytes": path.stat().st_size, "sha256": digest})
    return {"files": files}


def write_tasks(path: Path, tasks: list[str]) -> None:
    # LeRobot resolves instructions through the Pandas index, including for Arrow-written files.
    table = pa.table({"task_index": range(len(tasks)), "task": tasks}, schema=TASK_SCHEMA)
    metadata = {"index_columns": ["task"], "column_indexes": [],
                "columns": [{"name": "task_index", "field_name": "task_index",
                             "pandas_type": "int64", "numpy_type": "int64", "metadata": None},
                            {"name": "task", "field_name": "task", "pandas_type": "unicode",
                             "numpy_type": "object", "metadata": None}],
                "creator": {"library": "pyarrow", "version": pa.__version__}}
    pq.write_table(table.replace_schema_metadata({b"pandas": json.dumps(metadata).encode()}), path)


def episode_schema(features: dict) -> pa.Schema:
    schema = {key: pa.int64() for key in ("episode_index", "length", "dataset_from_index",
              "dataset_to_index", "data/chunk_index", "data/file_index",
              "meta/episodes/chunk_index", "meta/episodes/file_index")}
    schema["tasks"] = pa.list_(pa.string())
    for field in (*LINEAGE_FIELDS, "lineage_json"):
        schema[f"nexus/{field}"] = pa.int64() if field == "seed" else pa.string()
    for key, feature in features.items():
        video = feature["dtype"] == "video"
        if video:
            for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                schema[f"videos/{key}/{field}"] = pa.int64() if field.endswith("index") else pa.float64()
        dtype = pa.int64() if key in INDICES else pa.float64()
        for stat in ("min", "max", "mean", "std", "count"):
            value = dtype if stat in ("min", "max") else pa.float64()
            if stat == "count":
                value = pa.int64()
            elif video:
                value = pa.list_(pa.list_(value))
            schema[f"stats/{key}/{stat}"] = pa.list_(value)
    return pa.schema(schema)


def numeric_stats(table: pa.Table) -> dict:
    result = {}
    for key in table.column_names:
        column = table[key]
        values = (column.to_numpy() if key not in VECTORS else
                  column.combine_chunks().values.to_numpy().reshape(len(table), -1))
        if column.null_count or not np.isfinite(values).all():
            raise ValueError(f"Invalid numeric rows in {key}")
        result[key] = {"min": np.atleast_1d(values.min(axis=0)).tolist(),
                       "max": np.atleast_1d(values.max(axis=0)).tolist(),
                       "mean": np.atleast_1d(values.mean(axis=0, dtype=np.float64)).tolist(),
                       "std": np.atleast_1d(values.std(axis=0, dtype=np.float64)).tolist(),
                       "count": [len(table)]}
    return result


class DatasetStats:
    """Merge frame-weighted population moments without retaining prior episodes."""

    def __init__(self):
        self.moments = {}

    def add(self, episode: dict) -> None:
        for key, stats in episode.items():
            n = stats["count"][0]
            mean = np.asarray(stats["mean"])
            m2 = np.square(stats["std"]) * n
            low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
            if key in self.moments:
                count, previous, squares, minimum, maximum = self.moments[key]
                delta = mean - previous
                mean = previous + delta * (n / (count + n))
                m2 += squares + delta**2 * (count * n / (count + n))
                low, high = np.minimum(low, minimum), np.maximum(high, maximum)
                n += count
            self.moments[key] = (n, mean, m2, low, high)

    def result(self) -> dict:
        return {key: {"min": low.tolist(), "max": high.tolist(), "mean": mean.tolist(),
                      "std": np.sqrt(m2 / n).tolist(), "count": [n]}
                for key, (n, mean, m2, low, high) in self.moments.items()}


def probe_clip(path: Path, length: int, fps: int) -> tuple[dict, dict]:
    """Decode every frame, sampling a fixed 64x64 RGB grid for channel statistics."""
    sums, squares = np.zeros(3), np.zeros(3)
    lo, hi = np.full(3, 255), np.zeros(3)
    frames = 0
    with av.open(str(path)) as container:
        if len(container.streams) != 1 or len(container.streams.video) != 1:
            raise ValueError(f"Expected one video stream in {path}")
        stream = container.streams.video[0]
        context = stream.codec_context
        if stream.average_rate != fps or context.name not in {"h264", "hevc"}:
            raise ValueError(f"Unexpected video codec or frame rate in {path}")
        height, width = context.height, context.width
        for frame in container.decode(stream):
            if frames == 0 and not frame.key_frame:
                raise ValueError(f"Recording starts without a keyframe: {path}")
            if frame.pts is None or abs(float(frame.pts * stream.time_base) - frames / fps) > TIME_TOLERANCE_S:
                raise ValueError(f"Invalid timestamp for frame {frames} in {path}")
            if (frame.height, frame.width) != (height, width):
                raise ValueError(f"Video resolution changed in {path}")
            pixels = frame.reformat(width=64, height=64, format="rgb24",
                                    interpolation="POINT").to_ndarray().reshape(-1, 3)
            lo = np.minimum(lo, pixels.min(axis=0))
            hi = np.maximum(hi, pixels.max(axis=0))
            sums += pixels.sum(axis=0)
            squares += np.square(pixels, dtype=np.float64).sum(axis=0)
            frames += 1
        if frames != length:
            raise ValueError(f"Expected {length} frames, decoded {frames} in {path}")
        info = {"video.height": height, "video.width": width, "video.codec": context.name,
                "video.pix_fmt": context.pix_fmt, "video.is_depth_map": False,
                "video.fps": fps, "video.channels": 3, "has_audio": False}
    mean = sums / (length * 64 * 64)
    std = np.sqrt(np.maximum(squares / (length * 64 * 64) - mean**2, 0))
    statistics = {key: (value / 255).reshape(3, 1, 1).tolist()
                  for key, value in (("min", lo), ("max", hi), ("mean", mean), ("std", std))}
    statistics["count"] = [length]
    return {"dtype": "video", "shape": [height, width, 3],
            "names": ["height", "width", "channels"], "info": info}, statistics
