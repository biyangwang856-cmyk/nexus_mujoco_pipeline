"""Publish accepted episodes incrementally into one verified LeRobot dataset."""
from collections.abc import Iterable, Mapping
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nexus.core.contracts import EpisodeBundle, check_id
from . import lerobot_v3 as v3
from .lineage import recording_lineage
from . import reader


Rendered = Mapping[str, Mapping[str, Path]]


def _numeric(bundle: EpisodeBundle, episode: int, task: int, offset: int) -> tuple[pa.Table, dict]:
    indices = np.arange(len(bundle.frames), dtype=np.int64)
    timestamps = np.asarray([frame["time"] for frame in bundle.frames], dtype=np.float64)
    if not np.allclose(timestamps - timestamps[0], indices / bundle.fps,
                       rtol=0, atol=v3.TIME_TOLERANCE_S):
        raise ValueError("Episode timestamps do not match the recording fps")
    values = {"timestamp": (indices / bundle.fps).astype(np.float32), "frame_index": indices,
              "index": indices + offset, "episode_index": np.full_like(indices, episode),
              "task_index": np.full_like(indices, task)}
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
    return pa.table(columns), features


class LeRobotV3Writer:
    """Use as a context manager. Each episode owns one numeric file and one file per camera."""

    def __init__(self, output: Path, chunks_size: int = v3.CHUNK_SIZE, *, split: str = "train"):
        if chunks_size < 1:
            raise ValueError("chunks_size must be positive")
        self.split = split
        self.output = Path(output)
        self.chunks_size = chunks_size
        self.tasks = {}
        self.frames = 0
        self.statistics = v3.DatasetStats()
        self.count = 0
        self.rows = []

    def __enter__(self):
        if self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError(f"Dataset destination is not empty: {self.output}")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.temp = TemporaryDirectory(dir=self.output.parent)
        self.root = Path(self.temp.name)
        (self.root / "meta").mkdir()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                self._publish()
        finally:
            self.temp.cleanup()

    def add_episode(self, bundle: EpisodeBundle, rendered: Rendered) -> None:
        report = bundle.acceptance
        if report.accepted is not True or not report.checks or not all(report.checks.values()):
            raise ValueError("LeRobot publication requires an accepted episode")
        if not bundle.frames or not bundle.cameras or bundle.fps <= 0:
            raise ValueError("Expected frames, cameras and a positive fps")
        if len(set(bundle.cameras)) != len(bundle.cameras) or set(rendered) != set(bundle.cameras):
            raise ValueError("Episode and rendered camera names must match")
        lineage = asdict(bundle.lineage or recording_lineage(bundle))
        if lineage["instruction"] != bundle.instruction:
            raise ValueError("Lineage instruction differs from the episode task")
        index = self.count
        chunk, file = divmod(index, self.chunks_size)
        task_index = self.tasks.setdefault(bundle.instruction, len(self.tasks))
        table, features = _numeric(bundle, index, task_index, self.frames)
        stats = v3.numeric_stats(table)
        path = v3.shard(self.root, v3.DATA_PATH, chunk, file)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, compression="zstd")
        row = {"episode_index": index, "tasks": [bundle.instruction], "length": len(table),
               "dataset_from_index": self.frames, "dataset_to_index": self.frames + len(table),
               "data/chunk_index": chunk, "data/file_index": file,
               "meta/episodes/chunk_index": chunk, "meta/episodes/file_index": 0,
               "nexus/lineage_json": json.dumps(lineage, ensure_ascii=False, allow_nan=False),
               **{f"nexus/{key}": lineage[key] for key in v3.LINEAGE_FIELDS}}
        for name in bundle.cameras:
            key = f"observation.images.{check_id(name)}"
            path = v3.shard(self.root, v3.VIDEO_PATH, chunk, file, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rendered[name]["rgb"], path)
            features[key], stats[key] = v3.probe_clip(path, len(table), bundle.fps)
            row.update({f"videos/{key}/chunk_index": chunk, f"videos/{key}/file_index": file,
                        f"videos/{key}/from_timestamp": 0., f"videos/{key}/to_timestamp": len(table) / bundle.fps})
        if index == 0:
            self.features = features
            self.robot, self.fps, self.timing = bundle.robot, bundle.fps, bundle.action_timing
            v3.write_json(self.root / "control-spec.json", {
                "robot": self.robot, "fps": self.fps, "recorded_time_origin_s": float(bundle.frames[0]["time"]),
                "observation_fields": features["observation.state"]["names"],
                "action_fields": features["action"]["names"],
                "observation": "Measured robot state at the recorded timestamp",
                "action": "Actuator commands in native units", "action_timing": self.timing,
            })
        elif (features, bundle.robot, bundle.fps, bundle.action_timing) != (
                self.features, self.robot, self.fps, self.timing):
            raise ValueError("Episodes must share robot, timing and feature schema")
        with (self.root / "meta/nexus_lineage.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"episode_index": index, **lineage}, ensure_ascii=False) + "\n")
        row.update({f"stats/{key}/{stat}": value for key, group in stats.items()
                    for stat, value in group.items()})
        self.rows.append(row)
        self.frames += len(table)
        self.statistics.add(stats)
        self.count += 1
        if len(self.rows) == self.chunks_size:
            self._flush_metadata()

    def _flush_metadata(self):
        chunk = self.rows[0]["meta/episodes/chunk_index"]
        path = v3.shard(self.root, v3.EPISODE_PATH, chunk, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(self.rows, schema=v3.episode_schema(self.features))
        pq.write_table(table, path, compression="zstd")
        self.rows.clear()

    def _publish(self):
        count = self.count
        if not count:
            raise ValueError("Cannot publish an empty dataset")
        if self.rows:
            self._flush_metadata()
        v3.write_tasks(self.root / "meta/tasks.parquet", list(self.tasks))
        v3.write_json(self.root / "meta/stats.json", self.statistics.result())
        v3.write_json(self.root / "meta/info.json", {
            "codebase_version": v3.DATASET_FORMAT, "robot_type": self.robot,
            "total_episodes": count, "total_frames": self.frames, "total_tasks": len(self.tasks),
            "chunks_size": self.chunks_size, "data_files_size_in_mb": v3.DATA_SIZE_MB,
            "video_files_size_in_mb": v3.VIDEO_SIZE_MB, "fps": self.fps,
            "splits": {self.split: f"0:{count}"}, "data_path": v3.DATA_PATH,
            "video_path": v3.VIDEO_PATH, "features": self.features,
        })
        v3.write_json(self.root / v3.MANIFEST, v3.manifest(self.root))
        reader.verify_dataset(self.root)
        self.root.replace(self.output)


def export_episodes(episodes: Iterable[tuple[EpisodeBundle, Rendered]], output: Path,
                    chunks_size: int = v3.CHUNK_SIZE) -> Path:
    with LeRobotV3Writer(output, chunks_size) as writer:
        for bundle, rendered in episodes:
            writer.add_episode(bundle, rendered)
    return writer.output


def export_episode(bundle: EpisodeBundle, rendered: Rendered, output: Path,
                   chunks_size: int = v3.CHUNK_SIZE) -> Path:
    return export_episodes([(bundle, rendered)], output, chunks_size)
