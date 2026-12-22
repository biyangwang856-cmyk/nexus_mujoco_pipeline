"""Translate a request into catalog references, retaining unresolved mentions."""
from dataclasses import dataclass
import json
from typing import Literal

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import check_id, parse_spec
from nexus.core.errors import PlanningError, ValidationError
from nexus.core.registry import CHECKS
from nexus.core.skill_registry import SkillRegistry
from .llm import LLMClient


@dataclass(frozen=True)
class ParsedEntity:
    mention: str
    asset: str | None
    kind: Literal["object", "instrument"]

    def __post_init__(self):
        if not isinstance(self.mention, str) or not self.mention.strip():
            raise ValidationError("Expected a nonempty entity mention")
        if self.kind not in ("object", "instrument"):
            raise ValidationError(f"{self.mention}: expected object or instrument")
        if self.asset is not None:
            check_id(self.asset)


@dataclass(frozen=True)
class ParsedTask:
    id: str
    instruction: str
    robot: str
    scene: str | None
    entities: list[ParsedEntity]
    goal: list[str]
    checks: list[str]
    params: dict

    def __post_init__(self):
        check_id(self.id)
        check_id(self.robot)
        if self.scene is not None:
            check_id(self.scene)
        for key, values in (("goal", self.goal), ("checks", self.checks)):
            if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
                raise ValidationError(f"Expected {key} to be a list of nonempty strings")
            if len(set(values)) != len(values):
                raise ValidationError(f"Duplicate entry in {key}")
        for name in self.checks:
            check_id(name)
        if not isinstance(self.params, dict):
            raise ValidationError("Expected a params mapping")


def _prompt(assets: AssetRegistry) -> str:
    catalog = {
        "assets": [dict(id=a.id, kind=a.kind, description=a.description, tags=a.tags,
                        attributes=a.attributes, sites=list(a.sites), controls=list(a.controls))
                   for a in assets.list()],
        "robots": [dict(id=r.id, capabilities=r.capabilities) for r in assets.list("robot")],
        "effects": {s.name: s.effects for s in SkillRegistry().list() if s.effects},
        "checks": {name: {"required_params": CHECKS.get(name).required_params} for name in CHECKS},
    }
    return (
        'Extract the requested task as one JSON object with exactly these fields: '
        '{"id":"task_id","robot":"robot_id","scene":null,"entities":'
        '[{"mention":"original words","asset":"asset_id","kind":"object"}],'
        '"goal":["fact"],"checks":[],"params":{}}. Use ASCII identifiers starting with a letter. '
        'Use a scene ID only if explicitly named, otherwise null. Choose the requested robot. '
        'Include every required object and instrument once, including destinations and tools. '
        'Use kind "object" or "instrument". For an unavailable asset keep its original mention '
        'and set asset to null. Never substitute another asset. '
        'Express all desired end conditions as positive effect facts with placeholders replaced by '
        'catalog IDs or site/control names. Use only listed checks and supply their required params. '
        'For an unsupported request return {"error":"reason"}. Catalog:\n'
        + json.dumps(catalog, ensure_ascii=False)
    )


def parse_task(instruction: str, assets: AssetRegistry, llm: LLMClient) -> ParsedTask:
    if not instruction.strip():
        raise PlanningError("Supply a nonempty instruction")
    reply = llm.complete_json([{"role": "system", "content": _prompt(assets)},
                               {"role": "user", "content": instruction}])
    if not isinstance(reply, dict):
        raise PlanningError("Expected a JSON task object")
    if "error" in reply:
        raise PlanningError(f"Cannot parse task: {reply['error']}")
    if "instruction" in reply or not isinstance(reply.get("entities"), list):
        raise PlanningError("Expected a JSON task with an entities list and no instruction override")
    entities = []
    try:
        for entry in reply["entities"]:
            if not isinstance(entry, dict):
                raise ValidationError("Expected a JSON object for each entity")
            entities.append(parse_spec(ParsedEntity, entry))
        return parse_spec(ParsedTask, {**reply, "instruction": instruction, "entities": entities})
    except ValidationError as exc:
        raise PlanningError(f"Invalid task JSON: {exc}") from exc
