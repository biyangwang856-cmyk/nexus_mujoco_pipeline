"""Single-source-of-truth loader for L1 YAML physics profiles under ``library/physics/``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from nexus import ROOT
from nexus.core.errors import ValidationError


class PhysicsLibrary:
    """Read-only registry of engine, material, thin-body, and robot physics profiles."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else ROOT / "library" / "physics"
        if not self.root.is_dir():
            raise ValidationError(f"Physics library directory not found: {self.root}")

    def _load(self, rel: str) -> dict[str, Any]:
        path = self.root / rel
        if not path.is_file():
            raise ValidationError(f"Missing physics profile: {path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValidationError(f"Physics profile must be a YAML mapping: {path}")
        return data

    def engine(self) -> dict[str, Any]:
        return self._load("engine.yaml")

    def materials(self) -> dict[str, dict[str, Any]]:
        data = self._load("materials.yaml")
        mats = data.get("materials")
        if not isinstance(mats, dict) or not mats:
            raise ValidationError("materials.yaml must define a non-empty 'materials' mapping")
        return mats

    def material(self, name: str) -> dict[str, Any]:
        mats = self.materials()
        if name not in mats:
            raise ValidationError(f"Unknown physics material {name!r}; available: {sorted(mats)}")
        return mats[name]

    def thin_body_policy(self) -> dict[str, Any]:
        data = self._load("thin_wafer.yaml")
        policy = data.get("thin_body_policy")
        if not isinstance(policy, dict):
            raise ValidationError("thin_wafer.yaml must define 'thin_body_policy'")
        return policy

    def list_robots(self) -> list[str]:
        robots_dir = self.root / "robots"
        if not robots_dir.is_dir():
            return []
        return sorted(p.stem for p in robots_dir.glob("*.yaml"))

    def robot(self, robot_id: str) -> dict[str, Any]:
        return self._load(f"robots/{robot_id}.yaml")
