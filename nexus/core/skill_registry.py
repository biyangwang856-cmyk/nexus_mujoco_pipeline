"""Declarative skill catalog and symbolic plan checking."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import mujoco

from .registry import SKILLS, CHECKS, register_skill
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


def _check_parameter(key: str, value: Any, schema: dict):
    types = {"number": (int, float), "integer": (int,), "string": (str,),
             "array": (list,), "boolean": (bool,), "object": (dict,)}
    if type(value) not in types.get(schema.get("type", "string"), ()):
        raise ValidationError(f"Wrong type for {key}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValidationError(f"Invalid value for {key}")
    if type(value) in (int, float):
        if (not math.isfinite(value) or value <= schema.get("exclusiveMinimum", -math.inf)
                or not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)):
            raise ValidationError(f"Invalid range for {key}")
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise ValidationError(f"Invalid length for {key}")
        if "items" in schema:
            for item in value:
                _check_parameter(key, item, schema["items"])


def _addresses(scene, assets):
    objects = {e.name for e in scene.objects}
    instruments = {e.name for e in scene.instruments}
    sites, controls = set(), set()
    placements = {"destination": objects | {"table"}, "container": objects.copy()}
    counts = Counter()
    entries = [(e.name, assets.get(e.asset)) for e in scene.entities]
    for _, spec in entries:
        counts.update((*spec.sites, *spec.controls))
    for instance, spec in entries:
        for keys, group in ((spec.sites, sites), (spec.controls, controls)):
            for key in keys:
                refs = {f"{instance}.{key}"}
                if counts[key] == 1:
                    refs.add(key)
                group.update(refs)
                if instance in instruments and group is sites:
                    for role in keys[key].get("roles", ()):
                        if role in placements:
                            placements[role].update(refs)
    addresses = {"object": objects, "instrument": instruments, "control": controls, "site": sites,
                 "target": objects | instruments | sites | controls | {"table"}, **placements}
    robot = assets.get(scene.robot)
    if "hand" in robot.attributes:
        addresses["hand"] = {robot.attributes["hand"]}
    return addresses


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
        if not plan.steps:
            raise ValidationError(f"{plan.task_id}: empty plan")
        addresses = _addresses(scene, assets)
        if task is not None:
            if task.id != plan.task_id or task.robot != scene.robot or task.scene not in (None, scene.id):
                raise ValidationError(f"Plan {plan.task_id}, task {task.id} and scene {scene.id} do not match")
            if missing := set(task.objects) - addresses["object"]:
                raise ValidationError(f"{scene.id}: missing task objects {sorted(missing)}")
            for name in task.checks:
                CHECKS.get(name)
        facts = {"empty"}
        for i, call in enumerate(plan.steps, 1):
            spec = self.get(call["skill"]).spec
            if missing := set(spec.capabilities).difference(capabilities):
                raise ValidationError(f"{spec.name} requires {sorted(missing)}")
            args = {k: v for k, v in call.items() if k != "skill"}
            if args.keys() - spec.parameters.keys():
                raise ValidationError(f"Unexpected parameters for {spec.name}")
            for key, schema in spec.parameters.items():
                if key not in args:
                    if schema.get("required", True):
                        raise ValidationError(f"Missing {spec.name}.{key}")
                    continue
                _check_parameter(key, args[key], schema)
                role = schema.get("role")
                if role in addresses and args[key] not in addresses[role]:
                    raise ValidationError(f"{scene.id}: unknown or ambiguous {role} {args[key]!r} at step {i}")
            if "object" in args and args["object"] == args.get("target"):
                raise ValidationError("Object cannot target itself")
            required = {predicate.format(**args) for predicate in spec.preconditions}
            if missing := required - facts:
                raise ValidationError(f"Step {i} {spec.name} lacks preconditions: {sorted(missing)}")
            for fact in spec.instantiate_effects(args):
                if fact.startswith("-"):
                    facts.discard(fact[1:])
                else:
                    facts.add(fact)
        expected = set(plan.goal)
        if task is not None:
            expected.update(task.goal)
        if missing := expected - facts:
            raise ValidationError(f"Plan does not establish the task goal: {sorted(missing)}")
        return True
