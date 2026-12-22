"""Resolve parsed references against the selected asset library."""
from nexus.core.contracts import TaskSpec
from nexus.core.errors import MissingAssetError, ValidationError
from nexus.planning.task_parser import ParsedTask
from .asset_registry import AssetRegistry


def resolve_task(parsed: ParsedTask, assets: AssetRegistry) -> TaskSpec:
    registered = {asset.id: asset for asset in assets.list()}
    missing = [] if parsed.robot in registered else [parsed.robot]
    missing.extend(f"{e.mention} ({e.kind})" for e in parsed.entities if e.asset not in registered)
    if missing:
        raise MissingAssetError(missing)
    if registered[parsed.robot].kind != "robot":
        raise ValidationError(f"Expected a robot asset for {parsed.robot}")
    resolved = {"object": [], "instrument": []}
    for entity in parsed.entities:
        asset = registered[entity.asset]
        if asset.kind != entity.kind:
            raise ValidationError(f"{entity.mention}: expected {entity.kind}, got {asset.kind} {asset.id}")
        resolved[entity.kind].append(asset.id)
    return TaskSpec(id=parsed.id, instruction=parsed.instruction, robot=parsed.robot, scene=parsed.scene,
                    objects=resolved["object"], instruments=resolved["instrument"], goal=parsed.goal,
                    checks=parsed.checks, params=parsed.params)
