"""Read and verify Nexus v3.0 datasets directly with Arrow and PyAV."""
from contextlib import nullcontext
from dataclasses import fields
import json
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nexus.core.contracts import Lineage, check_id
from . import lerobot_v3 as v3


def _tasks(root, count):
    table = pq.read_table(root / "meta/tasks.parquet")
    if (table.schema != v3.TASK_SCHEMA or not table.schema.pandas_metadata
            or table.schema.pandas_metadata["index_columns"] != ["task"]):
        raise ValueError("Unexpected task schema")
    tasks = table["task"].to_pylist()
    if (len(tasks) != count or len(set(tasks)) != count or not all(tasks)
            or table["task_index"].to_pylist() != list(range(count))):
        raise ValueError("Invalid task count or task_index")
    return tasks


def _features(features):
    schema = {key: pa.int64() for key in v3.INDICES}
    schema["timestamp"] = pa.float32()
    for key, dtype in schema.items():
        expected = "float32" if dtype == pa.float32() else "int64"
        if features[key] != {"dtype": expected, "shape": [1], "names": None}:
            raise ValueError(f"Invalid feature schema for {key}")
    for key in v3.VECTORS:
        feature = features[key]
        names = feature["names"]
        if (feature["dtype"] != "float32" or not names or feature["shape"] != [len(names)]
                or len(set(names)) != len(names)):
            raise ValueError(f"Invalid vector schema for {key}")
        schema[key] = pa.list_(pa.float32(), len(names))
    cameras = []
    for key in features.keys() - schema.keys():
        if not key.startswith("observation.images.") or features[key]["dtype"] != "video":
            raise ValueError(f"Unexpected feature {key}")
        check_id(key.removeprefix("observation.images."))
        cameras.append(key)
    if not cameras:
        raise ValueError("Missing video features")
    return schema, sorted(cameras)


def _check_lineage(row, record, instruction, index):
    value = json.loads(row["nexus/lineage_json"])
    if (set(value) != {f.name for f in fields(Lineage)}
            or record != {"episode_index": index, **value}
            or value["instruction"] != instruction or type(value["seed"]) is not int
            or not isinstance(value["randomization"], dict) or not isinstance(value["asset_hashes"], dict)
            or not value["planner"] or not re.fullmatch("[0-9a-f]{40}", value["git_commit"])
            or not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in
                       (value["task_hash"], value["scene_hash"], *value["asset_hashes"].values()))
            or any(value[k] != row[f"nexus/{k}"] for k in v3.LINEAGE_FIELDS)):
        raise ValueError(f"Inconsistent lineage for episode {index}")


def _numeric(path, schema, length, fps, index, offset, task):
    table = pq.read_table(path)
    if dict(zip(table.column_names, table.schema.types)) != schema:
        raise ValueError(f"Unexpected numeric schema in {path}")
    if len(table) != length:
        raise ValueError(f"Unexpected number of numeric rows in {path}")
    frames = np.arange(length)
    for key, expected in (("frame_index", frames), ("index", frames + offset),
                          ("episode_index", index), ("task_index", task)):
        if not np.all(table[key].to_numpy() == expected):
            raise ValueError(f"Invalid {key} in {path}")
    if not np.array_equal(table["timestamp"].to_numpy(), (frames / fps).astype(np.float32)):
        raise ValueError(f"Invalid frame timestamp in {path}")
    return table


def _episodes(root, count, size, features):
    schema = v3.episode_schema(features)
    lineage = root / "meta/nexus_lineage.jsonl"
    if not lineage.is_file():
        # Plain LeRobot episodes have neither Nexus columns nor a lineage log.
        schema = pa.schema([field for field in schema if not field.name.startswith("nexus/")])
    with (lineage.open(encoding="utf-8") if lineage.is_file() else nullcontext()) as log:
        for chunk, start in enumerate(range(0, count, size)):
            path = v3.shard(root, v3.EPISODE_PATH, chunk, 0)
            metadata = pq.read_table(path)
            if metadata.schema != schema:
                raise ValueError(f"Unexpected episode schema in {path}")
            if len(metadata) != min(size, count - start):
                raise ValueError(f"Incorrect episode rows in {path}")
            for file, row in enumerate(metadata.to_pylist()):
                if log is None:
                    yield chunk, file, row, None
                    continue
                line = log.readline()
                if not line:
                    raise ValueError("Missing lineage record")
                yield chunk, file, row, json.loads(line)
        if log is not None and log.readline():
            raise ValueError("Extra lineage records")


def _read(root: Path, include_data: bool) -> dict:
    info = json.loads((root / "meta/info.json").read_bytes())
    count, size, fps = info["total_episodes"], info["chunks_size"], info["fps"]
    if (info["codebase_version"] != v3.DATASET_FORMAT or info["data_path"] != v3.DATA_PATH
            or info["video_path"] != v3.VIDEO_PATH
            or info["splits"] not in ({"train": f"0:{count}"}, {"validation": f"0:{count}"})
            or min(count, size, fps, info["total_tasks"], info["total_frames"]) <= 0):
        raise ValueError("Invalid LeRobot v3.0 dataset info")
    features = info["features"]
    schema, cameras = _features(features)
    tasks = _tasks(root, info["total_tasks"])
    task_ids = {name: i for i, name in enumerate(tasks)}
    episodes, lineage, tables = [], [], []
    statistics = v3.DatasetStats()
    offset = 0
    seen = set()
    for chunk, file, row, record in _episodes(root, count, size, features):
        index = chunk * size + file
        length = row["length"]
        if (row["episode_index"] != index or length < 1 or row["dataset_from_index"] != offset
                or row["dataset_to_index"] != offset + length or row["data/chunk_index"] != chunk
                or row["data/file_index"] != file or row["meta/episodes/chunk_index"] != chunk
                or row["meta/episodes/file_index"] != 0):
            raise ValueError(f"Invalid episode index, rows or offsets for episode {index}")
        if len(row["tasks"]) != 1 or row["tasks"][0] not in task_ids:
            raise ValueError(f"Invalid task for episode {index}")
        instruction, = row["tasks"]
        seen.add(instruction)
        if record is not None:
            _check_lineage(row, record, instruction, index)
        path = v3.shard(root, v3.DATA_PATH, chunk, file)
        table = _numeric(path, schema, length, fps, index, offset, task_ids[instruction])
        stats = v3.numeric_stats(table)
        for key in cameras:
            prefix = f"videos/{key}/"
            if (row[prefix + "chunk_index"] != chunk or row[prefix + "file_index"] != file
                    or row[prefix + "from_timestamp"] != 0 or row[prefix + "to_timestamp"] != length / fps):
                raise ValueError(f"Invalid video offsets for {key} in episode {index}")
            path = v3.shard(root, v3.VIDEO_PATH, chunk, file, key)
            feature, stats[key] = v3.probe_clip(path, length, fps)
            if feature != features[key]:
                raise ValueError(f"Video schema differs from {key}")
        for key, group in stats.items():
            if any(row[f"stats/{key}/{stat}"] != value for stat, value in group.items()):
                raise ValueError(f"Invalid stats for {key} in episode {index}")
        if include_data:
            tables.append(table)
            episodes.append(row)
            lineage.append(record)
        statistics.add(stats)
        offset += length
    if offset != info["total_frames"] or seen != set(tasks):
        raise ValueError("Dataset frame or task counts disagree with metadata")
    # All expected paths were opened above. Reject any unreferenced shards.
    files = sum(1 for folder in ("data", "videos", "meta/episodes")
                for p in (root / folder).rglob("*") if p.is_file())
    if files != count * (1 + len(cameras)) + len(range(0, count, size)):
        raise ValueError("Unexpected dataset shards")
    stats = json.loads((root / "meta/stats.json").read_bytes())
    if stats != statistics.result():
        raise ValueError("Dataset stats disagree with decoded episodes")
    manifest = root / v3.MANIFEST
    if (root / "meta/nexus_lineage.jsonl").exists() or manifest.exists():
        if json.loads(manifest.read_bytes()) != v3.manifest(root):
            raise ValueError("Dataset files do not match the manifest")
    result = dict(info=info, tasks=tasks, episodes=episodes, stats=stats, lineage=lineage)
    if include_data:
        result["data"] = pa.concat_tables(tables)
    return result


def verify_dataset(dataset_dir: Path) -> dict:
    """Verify every frame and return info.json without retaining numeric tables."""
    return _read(Path(dataset_dir), include_data=False)["info"]


def read_dataset(dataset_dir: Path) -> dict:
    """Return verified metadata, lineage, task labels and the concatenated Arrow table."""
    return _read(Path(dataset_dir), include_data=True)
