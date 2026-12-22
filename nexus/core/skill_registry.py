"""Declarative skill catalog and symbolic plan checking."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import inspect
import math
from typing import Any

import mujoco

from nexus.plugins import BUILTINS, load_plugin
from nexus.robots.base import RobotAdapter
from .contracts import SceneSpec, SkillPlan, SkillSpec, check_id


@dataclass
class ExecutionContext:
    robot: RobotAdapter
    model: mujoco.MjModel
    data: mujoco.MjData
    meta: dict
    state: dict = field(default_factory=dict)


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
        return bool(evidence.frames)


_SKILLS: dict[str, type[BaseSkill]] = {}


def register_skill(cls: type[BaseSkill]) -> type[BaseSkill]:
    if (not isinstance(cls, type) or not issubclass(cls, BaseSkill) or inspect.isabstract(cls)
            or not isinstance(getattr(cls, "spec", None), SkillSpec)):
        raise TypeError("Register a concrete BaseSkill with a SkillSpec")
    name = check_id(cls.spec.name)
    if name in _SKILLS and _SKILLS[name] is not cls:
        raise ValueError(f"Duplicate skill: {name}")
    _SKILLS[name] = cls
    return cls


def _check_parameter(key: str, value: Any, schema: dict):
    types = {"number": (int, float), "integer": (int,), "string": (str,),
             "array": (list,), "boolean": (bool,), "object": (dict,)}
    if type(value) not in types.get(schema.get("type", "string"), ()):
        raise ValueError(f"Wrong type for {key}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Invalid value for {key}")
    if type(value) in (int, float):
        if not math.isfinite(value) or not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError(f"Invalid range for {key}")
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise ValueError(f"Invalid length for {key}")
        if "items" in schema:
            for item in value:
                _check_parameter(key, item, schema["items"])


class SkillRegistry:
    def __init__(self):
        from nexus.skills import atomic, dexterous_o6  # noqa: F401 - register built-in classes
        for name in BUILTINS:
            load_plugin(name)

    def get(self, name: str) -> type[BaseSkill]:
        try:
            return _SKILLS[name]
        except KeyError:
            raise ValueError(f"Unknown skill: {name}") from None

    def list(self) -> list[SkillSpec]:
        return [_SKILLS[name].spec for name in sorted(_SKILLS)]

    def to_llm_catalog(self, robot_capabilities=None) -> list[dict]:
        return [asdict(s) for s in self.list()
                if robot_capabilities is None or set(s.capabilities).issubset(robot_capabilities)]

    def validate_plan(self, plan: SkillPlan, scene_spec: SceneSpec, robot_capabilities) -> bool:
        if (not plan.steps or not isinstance(plan.steps, list)
                or (not scene_spec.is_pure and plan.goal != scene_spec.goal)):
            raise ValueError("Empty plan or goal inconsistent with scene")
        facts = {"empty"}
        plugin = scene_spec.plugin
        for i, call in enumerate(plan.steps, 1):
            if not isinstance(call, dict) or not isinstance(call.get("skill"), str):
                raise ValueError(f"Invalid skill call at step {i}")
            spec = self.get(call["skill"]).spec
            if missing := set(spec.capabilities).difference(robot_capabilities):
                raise ValueError(f"{spec.name} requires {sorted(missing)}")
            args = {k: v for k, v in call.items() if k != "skill"}
            if args.keys() - spec.parameters.keys():
                raise ValueError(f"Unexpected parameters for {spec.name}")
            for key, schema in spec.parameters.items():
                if key not in args:
                    if schema.get("required", True):
                        raise ValueError(f"Missing {spec.name}.{key}")
                    continue
                _check_parameter(key, args[key], schema)
                if not plugin and schema.get("role") == "object" and args[key] not in scene_spec.objects:
                    raise ValueError(f"Unknown scene object: {args[key]}")
                if not plugin and schema.get("role") == "target" and args[key] not in scene_spec.targets:
                    raise ValueError(f"Unknown scene target: {args[key]}")
            if "object" in args and args["object"] == args.get("target"):
                raise ValueError("Object cannot target itself")
            required = {predicate.format(**args) for predicate in spec.preconditions}
            if missing := required - facts:
                raise ValueError(f"Step {i} {spec.name} lacks preconditions: {sorted(missing)}")
            for effect in spec.effects:
                fact = effect.format(**args)
                if fact.startswith("-"):
                    facts.discard(fact[1:])
                else:
                    facts.add(fact)
        if plugin:
            return load_plugin(plugin).validate_plan(plan, scene_spec)
        if missing := scene_spec.goal_facts(plan) - facts:
            raise ValueError(f"Plan does not establish the scene goal: {sorted(missing)}")
        return True
