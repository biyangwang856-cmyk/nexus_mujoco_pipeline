"""Content identities for task specifications, scenes and their source assets."""
from dataclasses import asdict
from functools import cache
import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

from nexus import ROOT
from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import AssetSpec, EpisodeBundle, Lineage, SceneSpec, SkillPlan, TaskSpec


@cache
def _git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _digest(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _mjcf_files(path: Path) -> set[Path]:
    """Follow includes relative to their document and compiler asset directories."""
    files = set()
    pending = [path]
    compiler = {}
    while pending:
        document = pending.pop()
        if document in files:
            continue
        files.add(document)
        root = ET.parse(document)
        for node in root.iter("compiler"):
            compiler.update(node.attrib)
        for node in root.iterfind(".//*[@file]"):
            filename = node.attrib["file"]
            if node.tag == "include":
                pending.append((document.parent / filename).resolve())
            elif node.tag == "model":
                files.update(_mjcf_files((document.parent / filename).resolve()))
            else:
                key = "texturedir" if node.tag == "texture" else "meshdir"
                directory = compiler.get(key, compiler.get("assetdir", ""))
                resource = document.parent / directory / filename
                if not resource.is_file():
                    resource = path.parent / directory / filename
                files.add(resource.resolve())
    return files


def _asset_hash(asset: AssetSpec) -> str:
    sources = {"asset.yaml": _file_hash(asset.source_dir / "asset.yaml")}
    models = list(asset.metadata.get("related_mjcf", {}))
    if asset.mjcf:
        models.append(asset.mjcf)
    source = asset.metadata.get("source", "")
    if source.endswith(".xml"):
        models.append(source)
    for name in models:
        directory = asset.source_dir if (asset.source_dir / name).is_file() else ROOT
        for path in _mjcf_files(directory / name):
            sources[path.relative_to(directory).as_posix()] = _file_hash(path)
    for key, name in asset.metadata.items():
        if key in ("manifest", "robot_profile"):
            sources[name] = _file_hash(ROOT / name)
        elif key.endswith("_assets_dir"):
            for path in (ROOT / name).rglob("*"):
                if path.is_file():
                    sources[path.relative_to(ROOT).as_posix()] = _file_hash(path)
    return _digest(sources)


def build_lineage(instruction: str, task: TaskSpec | SkillPlan, scene: SceneSpec, assets: AssetRegistry,
                  seed: int, planner: str, randomization: dict,
                  parent_episode_id: str | None = None) -> Lineage:
    ids = {scene.robot, *(entity.asset for entity in scene.entities)}
    return Lineage(instruction, _digest(asdict(task)), _digest(asdict(scene)), seed,
                   {name: _asset_hash(assets.get(name)) for name in sorted(ids)},
                   _git_commit(), planner, randomization, parent_episode_id)


def recording_lineage(bundle: EpisodeBundle) -> Lineage:
    """External logs have no simulation seed (-1) or registered task and scene specs."""
    scene = _file_hash(bundle.scene_xml) if bundle.scene_xml else None
    return Lineage(bundle.instruction, _digest(bundle.instruction), _digest([bundle.robot, scene]),
                   -1, {}, _git_commit(), "recording")
