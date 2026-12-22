"""Join the compiled scene's geom ownership with the registered asset metadata."""

from nexus.assets.asset_registry import AssetRegistry


def build_semantics(model, meta: dict, assets: AssetRegistry) -> dict:
    """Map every geom, including invisible collision geoms, to its owning asset."""
    asset_ids = meta["geom_assets"] if meta else [None] * model.ngeom
    semantics = {}
    for geom_id, (body_id, asset_id) in enumerate(zip(model.geom_bodyid, asset_ids, strict=True)):
        asset = assets.get(asset_id) if asset_id is not None else None
        semantics[str(geom_id)] = {
            "geom_name": model.geom(geom_id).name,
            "body_name": model.body(body_id).name,
            "asset": asset_id,
            "kind": asset.kind if asset else "environment",
            "tags": list(asset.tags) if asset else [],
        }
    return semantics
