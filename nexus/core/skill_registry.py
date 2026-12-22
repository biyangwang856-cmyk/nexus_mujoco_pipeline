"""Declarative skill catalog and execution interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import mujoco

from .registry import SKILLS, register_skill
from .errors import ValidationError
from nexus.robots.base import RobotAdapter
from .contracts import SceneSpec, SkillPlan, SkillSpec, TaskSpec


@dataclass
class ExecutionContext:
    robot: RobotAdapter
    model: mujoco.MjModel
    data: mujoco.MjData
    meta: dict
    state: dict = field(default_factory=dict)
    devices: dict = field(default_factory=dict)


@dataclass
class EpisodeEvidence:
    frames: list[dict[str, Any]]
    meta: dict
    settled: list[dict[str, Any]] = field(default_factory=list)


class BaseSkill(ABC):
    spec: SkillSpec

    @abstractmethod
    def execute(self, ctx: ExecutionContext, **params) -> None:
        """Drive the adapter. Raise on failure."""

    def verify(self, evidence: EpisodeEvidence, **params) -> bool:
        """Override to check physical postconditions independently."""
        if self.spec.effects:
            raise ValidationError(f"{self.spec.name} must implement verify() for its declared effects")
        return bool(evidence.frames)


class SkillRegistry:
    def get(self, name: str) -> type[BaseSkill]:
        return SKILLS.get(name)

    def list(self) -> list[SkillSpec]:
        return [self.get(name).spec for name in SKILLS]

    def to_llm_catalog(self, robot_capabilities=None) -> list[dict]:
        return [asdict(s) for s in self.list()
                if robot_capabilities is None or set(s.capabilities).issubset(robot_capabilities)]

    def validate_plan(self, plan: SkillPlan, scene: SceneSpec, assets, capabilities,
                      task: TaskSpec | None = None) -> bool:
        from nexus.planning.validator import validate_plan

        return validate_plan(plan, scene, assets, self, capabilities, task)
