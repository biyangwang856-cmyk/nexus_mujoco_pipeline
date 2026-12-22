"""Check skill calls and simulate their declared effects before execution."""
from collections import Counter
from dataclasses import replace
from fnmatch import fnmatchcase
import math
from typing import Any

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import SceneSpec, SkillPlan, TaskSpec
from nexus.core.errors import RegistryError, ValidationError
from nexus.core.registry import CHECKS
from nexus.core.skill_registry import SkillRegistry


def _check_parameter(key: str, value: Any, schema: dict):
    types = {"number": (int, float), "integer": (int,), "string": (str,),
             "array": (list,), "boolean": (bool,), "object": (dict,)}
    if type(value) not in types.get(schema.get("type", "string"), ()):
        raise ValidationError(f"Wrong type for {key}: expected {schema.get('type', 'string')}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValidationError(f"Invalid value for {key}: {value!r}, expected one of {schema['enum']}")
    if type(value) in (int, float):
        if (not math.isfinite(value) or value <= schema.get("exclusiveMinimum", -math.inf)
                or not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)):
            raise ValidationError(f"Invalid range for {key}: {value!r} violates {schema}")
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise ValidationError(f"Invalid length for {key}: {len(value)} violates {schema}")
        if "items" in schema:
            for item in value:
                _check_parameter(key, item, schema["items"])


def bind_task(task: TaskSpec, scene: SceneSpec) -> TaskSpec:
    """Translate requested asset IDs into the unique instance names used by skill calls."""
    required = set(task.objects + task.instruments)
    names = {e.name for e in scene.entities}
    aliases = {}
    for asset in required - names:
        matches = [e.name for e in scene.entities if e.asset == asset]
        if len(matches) != 1:
            raise ValidationError(f"{scene.id}: missing or ambiguous task asset {asset}")
        aliases[asset] = matches[0]
    if not aliases:
        return task

    def address(value):
        if not isinstance(value, str):
            return value
        name, dot, key = value.partition(".")
        return aliases.get(name, name) + dot + key

    goals = []
    for fact in task.goal:
        predicate, *args = fact.split(":")
        goals.append(":".join([predicate, *map(address, args)]))
    return replace(task, objects=list(map(address, task.objects)), instruments=list(map(address, task.instruments)),
                   goal=goals, params={key: address(value) for key, value in task.params.items()})


def scene_addresses(scene: SceneSpec, assets: AssetRegistry) -> dict[str, set[str]]:
    objects = {e.name for e in scene.objects}
    instruments = {e.name for e in scene.instruments}
    sites, controls = set(), set()
    placements = {"destination": objects | {"table"}, "container": set()}
    devices = {}
    counts = Counter()
    entries = [(e.name, assets.get(e.asset)) for e in scene.entities]
    for _, spec in entries:
        counts.update((*spec.sites, *spec.controls))
    for instance, spec in entries:
        if instance in objects and "container" in spec.tags:
            placements["container"].add(instance)
        if instance in instruments and spec.device:
            devices.setdefault(spec.device, set()).add(instance)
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
                 "target": objects | instruments | sites | controls | {"table"}, **placements,
                 **{f"device:{key}": names for key, names in devices.items()}}
    robot = assets.get(scene.robot)
    if "hand" in robot.attributes:
        addresses["hand"] = {robot.attributes["hand"]}
    return addresses


def validate_plan(plan: SkillPlan, scene: SceneSpec, assets: AssetRegistry, skills: SkillRegistry,
                  capabilities, task: TaskSpec | None = None) -> bool:
    if not plan.steps:
        raise ValidationError(f"{plan.task_id}: empty plan")
    addresses = scene_addresses(scene, assets)
    if task is not None:
        if task.id != plan.task_id or task.robot != scene.robot or task.scene not in (None, scene.id):
            raise ValidationError(f"Plan {plan.task_id}, task {task.id} and scene {scene.id} do not match")
        task = bind_task(task, scene)
        for kind, required in (("object", task.objects), ("instrument", task.instruments)):
            if missing := set(required) - addresses[kind]:
                raise ValidationError(f"{scene.id}: missing task {kind}s {sorted(missing)}")
        if missing := set(task.checks).difference(CHECKS):
            raise ValidationError(f"Unknown task checks: {sorted(missing)}")
        for name in task.checks:
            if missing := set(CHECKS.get(name).required_params) - task.params.keys():
                raise ValidationError(f"{name} requires task parameters {sorted(missing)}")

    facts = {"empty"}
    for i, call in enumerate(plan.steps, 1):
        try:
            spec = skills.get(call["skill"]).spec
        except RegistryError as exc:
            raise ValidationError(f"Step {i}: {exc}") from exc
        label = f"Step {i} {spec.name}"
        if missing := set(spec.capabilities).difference(capabilities):
            raise ValidationError(f"{label} requires {sorted(missing)}")
        args = {k: v for k, v in call.items() if k != "skill"}
        if extra := args.keys() - spec.parameters.keys():
            raise ValidationError(f"{label}: unexpected parameters {sorted(extra)}")
        for key, schema in spec.parameters.items():
            if key not in args:
                if schema.get("required", True):
                    raise ValidationError(f"{label}: missing parameter {key}")
                if "default" not in schema:
                    continue
                args[key] = schema["default"]
            _check_parameter(f"{label}.{key}", args[key], schema)
            role = schema.get("role")
            if role in addresses and args[key] not in addresses[role]:
                raise ValidationError(f"{label}: unknown or ambiguous {role} {args[key]!r} in {scene.id}")
            if "device" in schema and args[key] not in addresses.get(f"device:{schema['device']}", set()):
                raise ValidationError(f"{label}: {args[key]} requires device {schema['device']}")
        if "object" in args and args["object"] == args.get("target"):
            raise ValidationError(f"{label}: object {args['object']} cannot target itself")
        required = {predicate.format(**args) for predicate in spec.preconditions}
        if missing := required - facts:
            raise ValidationError(f"{label} lacks preconditions: {sorted(missing)}")
        for fact in spec.instantiate_effects(args):
            if fact.startswith("-"):
                facts = {current for current in facts if not fnmatchcase(current, fact[1:])}
            else:
                facts.add(fact)

    expected = set(plan.goal)
    if task is not None:
        expected.update(task.goal)
    if missing := expected - facts:
        raise ValidationError(f"Plan does not establish the task goal: {sorted(missing)}")
    return True
