"""Data exchanged at registry, planning, execution and publication boundaries."""
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Literal

import yaml


def check_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", value):
        raise ValueError(f"Invalid library identifier: {value!r}")
    return value


def read_spec(path: Path) -> dict:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return doc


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

    def __post_init__(self):
        check_id(self.id)
        if self.kind not in ("robot", "object", "instrument"):
            raise ValueError(f"Unknown asset kind: {self.kind}")
        for key in ("capabilities", "cameras"):
            values = getattr(self, key)
            if not isinstance(values, (tuple, list)) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"Invalid {key}")
            object.__setattr__(self, key, tuple(values))
        if not isinstance(self.geometry, dict) or not isinstance(self.metadata, dict):
            raise ValueError("Expected geometry and metadata mappings")

    @classmethod
    def load(cls, path: Path):
        return cls(**read_spec(path), source_dir=path.parent.resolve())


@dataclass(frozen=True)
class SceneSpec:
    id: str
    robot: str
    objects: list[str] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)
    placement: dict = field(default_factory=dict)
    goal: str = ""
    params: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    plugin: str = ""
    description: str = ""

    def __post_init__(self):
        check_id(self.id)
        check_id(self.robot)
        if not isinstance(self.objects, list) or not isinstance(self.instruments, list):
            raise ValueError("Scene objects and instruments must be lists")
        names = [check_id(name) for name in self.objects + self.instruments]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate scene asset")
        if not isinstance(self.params, dict) or not isinstance(self.placement, dict):
            raise ValueError("Invalid scene parameters or placement")
        if self.placement.get("mode", "fixed") not in ("fixed", "random_tabletop"):
            raise ValueError("Unknown placement mode")
        if not isinstance(self.steps, list) or not all(isinstance(s, dict) for s in self.steps):
            raise ValueError("Scene steps must be a list of skill calls")

    def stack_target(self) -> tuple[str, str]:
        placements = [s for s in self.steps if s.get("skill") == "place_on"]
        if len(placements) != 1:
            raise ValueError("A stacking recipe needs one place_on target")
        top, base = placements[0].get("object"), placements[0].get("target")
        if top not in self.objects or base not in self.objects or top == base:
            raise ValueError("Expected two distinct registered scene objects for stacking")
        return top, base

    def goal_facts(self) -> set[str]:
        if self.goal == "stack":
            top, base = self.stack_target()
            return {"empty", f"on:{top}:{base}"}
        return set()


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    parameters: dict[str, dict] = field(default_factory=dict)
    preconditions: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillPlan:
    goal: str
    steps: list[dict[str, Any]]
    params: dict = field(default_factory=dict)
    instruction: str = ""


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
