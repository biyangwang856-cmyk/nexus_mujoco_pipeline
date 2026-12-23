"""Data exchanged at library, planning, execution and publication boundaries."""
from dataclasses import dataclass, field, fields
import math
from pathlib import Path
import re
from typing import Any, Literal

import yaml

from .errors import ValidationError


def check_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", value):
        raise ValidationError(f"Invalid library identifier: {value!r}")
    return value


def read_spec(path: Path) -> dict:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValidationError(f"Expected a YAML mapping in {path}")
    return doc


def parse_spec(cls, doc: dict):
    schema = {f.name for f in fields(cls)}
    if extra := doc.keys() - schema:
        raise ValidationError(f"Unknown {cls.__name__} fields: {sorted(extra)}")
    try:
        return cls(**doc)
    except TypeError as error:
        raise ValidationError(f"Invalid {cls.__name__}: {error}") from error


def _mappings(spec, *keys):
    for key in keys:
        if not isinstance(getattr(spec, key), dict):
            raise ValidationError(f"{spec.id}: expected a mapping for {key}")


def _strings(values, key, kinds=(list,)):
    if not isinstance(values, kinds) or not all(isinstance(v, str) and v for v in values):
        raise ValidationError(f"Expected a list of nonempty strings for {key}")
    if len(set(values)) != len(values):
        raise ValidationError(f"Duplicate entry in {key}")


def _reference(label: str, ref) -> dict:
    if isinstance(ref, str):
        ref = {"site": ref}
    if not isinstance(ref, dict) or not {"site", "body", "offset"}.intersection(ref):
        raise ValidationError(f"{label}: specify a site, body or local offset")
    for key in ("body", "site", "rim_geom"):
        if key in ref and (not isinstance(ref[key], str) or not ref[key].strip()):
            raise ValidationError(f"{label}: expected a nonempty {key} address")
    for key in ("joints", "roles"):
        if key in ref:
            _strings(ref[key], f"{label}.{key}", (list, tuple))
    if "offset" in ref:
        offset = ref["offset"]
        if (not isinstance(offset, (list, tuple)) or len(offset) != 3
                or not all(type(x) in (int, float) and math.isfinite(x) for x in offset)):
            raise ValidationError(f"{label}: expected three finite coordinates for offset")
    return ref


def _steps(steps):
    if not isinstance(steps, list) or any(not isinstance(s, dict) or not isinstance(s.get("skill"), str)
                                         for s in steps):
        raise ValidationError("Expected steps to be a list of skill calls")


@dataclass(frozen=True)
class AssetSpec:
    id: str
    kind: Literal["robot", "object", "instrument"]
    description: str = ""
    mjcf: str | None = None
    geometry: dict = field(default_factory=dict)
    capabilities: tuple[str, ...] = ()
    cameras: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)
    source_dir: Path | None = None
    tags: tuple[str, ...] = ()
    attributes: dict = field(default_factory=dict)
    footprint: dict = field(default_factory=dict)
    placement: dict = field(default_factory=dict)
    sites: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)
    device: str | None = None
    adapter: str | None = None
    workspace: dict = field(default_factory=dict)
    state_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()

    def __post_init__(self):
        check_id(self.id)
        if self.kind not in ("robot", "object", "instrument"):
            raise ValidationError(f"{self.id}: unknown asset kind {self.kind}")
        for key in ("capabilities", "cameras", "tags", "state_names", "action_names"):
            values = getattr(self, key)
            _strings(values, key, (tuple, list))
            object.__setattr__(self, key, tuple(values))
        _mappings(self, "geometry", "metadata", "attributes", "footprint", "placement",
                  "sites", "controls", "workspace")
        for name in (self.device, self.adapter):
            if name is not None:
                check_id(name)
        for key in ("sites", "controls"):
            refs = {check_id(name): _reference(f"{self.id}.{name}", ref)
                    for name, ref in getattr(self, key).items()}
            object.__setattr__(self, key, refs)

    @classmethod
    def load(cls, path: Path):
        return parse_spec(cls, {**read_spec(path), "source_dir": path.parent.resolve()})


@dataclass(frozen=True)
class SceneEntity:
    asset: str
    name: str

    def __post_init__(self):
        check_id(self.asset)
        check_id(self.name)

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value, value)
        if isinstance(value, dict):
            return parse_spec(cls, value)
        raise ValidationError(f"Expected an asset ID or named instance, got {value!r}")


@dataclass(frozen=True)
class SceneSpec:
    id: str
    robot: str
    description: str = ""
    table: dict = field(default_factory=dict)
    objects: list[SceneEntity] = field(default_factory=list)
    instruments: list[SceneEntity] = field(default_factory=list)
    layout: dict = field(default_factory=dict)
    cameras: list[str] = field(default_factory=list)

    def __post_init__(self):
        check_id(self.id)
        check_id(self.robot)
        _mappings(self, "table", "layout")
        _strings(self.cameras, "cameras")
        if not isinstance(self.description, str):
            raise ValidationError(f"{self.id}: expected a scene description string")
        for key in ("objects", "instruments"):
            entries = getattr(self, key)
            if not isinstance(entries, list):
                raise ValidationError(f"{self.id}: {key} must be a list")
            object.__setattr__(self, key, [SceneEntity.parse(v) for v in entries])
        _strings(["table", *(e.name for e in self.entities)], "scene instance names")
        if self.layout.get("mode", "fixed") not in ("fixed", "random_region"):
            raise ValidationError(f"{self.id}: expected fixed or random_region layout")

    @property
    def entities(self) -> list[SceneEntity]:
        return self.objects + self.instruments


@dataclass(frozen=True)
class TaskSpec:
    id: str
    instruction: str
    robot: str
    scene: str | None = None
    objects: list[str] = field(default_factory=list)
    goal: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    randomization: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)

    def __post_init__(self):
        check_id(self.id)
        check_id(self.robot)
        if self.scene is not None:
            check_id(self.scene)
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValidationError(f"{self.id}: supply a task instruction")
        _mappings(self, "params", "randomization")
        for key in ("objects", "instruments", "goal", "checks"):
            _strings(getattr(self, key), key)
        for name in self.objects + self.instruments + self.checks:
            check_id(name)
        _steps(self.steps)


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    parameters: dict[str, dict] = field(default_factory=dict)
    preconditions: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()

    def instantiate_effects(self, params: dict) -> tuple[str, ...]:
        values = {k: field["default"] for k, field in self.parameters.items() if "default" in field}
        values.update(params)
        return tuple(effect.format(**values) for effect in self.effects)


@dataclass(frozen=True)
class SkillPlan:
    task_id: str
    steps: list[dict[str, Any]]
    planner: Literal["llm", "file", "task"]
    attempts: int = 1
    params: dict = field(default_factory=dict)
    instruction: str = ""
    goal: list[str] = field(default_factory=list)

    def __post_init__(self):
        check_id(self.task_id)
        _steps(self.steps)
        _strings(self.goal, "goal")
        if self.planner not in ("llm", "file", "task"):
            raise ValidationError(f"Unknown planner: {self.planner}")
        if type(self.attempts) is not int or self.attempts < 1 or not isinstance(self.params, dict):
            raise ValidationError(f"{self.task_id}: expected positive attempts and a parameter mapping")


@dataclass(frozen=True)
class Lineage:
    instruction: str
    task_hash: str
    scene_hash: str
    seed: int
    asset_hashes: dict[str, str]
    git_commit: str
    planner: str
    randomization: dict = field(default_factory=dict)
    parent_episode_id: str | None = None


@dataclass(frozen=True)
class GateCheck:
    name: str
    stage: str
    passed: bool
    severity: Literal["blocker", "warning"] = "blocker"
    message: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    hint: str = ""


@dataclass(frozen=True)
class SceneGateReport:
    passed: bool
    checks: dict[str, bool]
    gates: tuple[GateCheck, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def blockers(self) -> list[GateCheck]:
        return [g for g in self.gates if g.severity == "blocker" and not g.passed]

    def warnings(self) -> list[GateCheck]:
        return [g for g in self.gates if g.severity == "warning" and not g.passed]


@dataclass(frozen=True)
class AcceptanceReport:
    accepted: bool
    checks: dict[str, bool]
    details: dict = field(default_factory=dict)


@dataclass
class EpisodeBundle:
    scene_xml: Path | None
    robot: str
    instruction: str
    frames: list[dict[str, Any]]
    cameras: tuple[str, ...]
    acceptance: AcceptanceReport
    fps: int = 50
    state_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()
    action_timing: Literal["at_observation", "next_interval"] = "at_observation"
    lineage: Lineage | None = None
