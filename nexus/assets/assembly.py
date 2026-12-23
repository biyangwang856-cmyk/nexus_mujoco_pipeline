"""Attach one named asset and its optional physical support to a workcell."""
import mujoco as mj
import numpy as np

from nexus.core.errors import ValidationError
from .asset_registry import load_model_spec, object_bounds
from .lab_parts import tweezer_stand


def _references(targets, prefix, root, name):
    """Translate logical target declarations to their compiled MJCF names."""
    result = {}
    for key, target in targets.items():
        ref = dict(target)
        if "body" in ref:
            ref["body"] = name if ref["body"] == root else prefix + ref["body"]
        for field in ("site", "rim_geom", "joint"):
            if field in ref:
                ref[field] = prefix + ref[field]
        if "joints" in ref:
            ref["joints"] = [prefix + joint for joint in ref["joints"]]
        result[key] = ref
    return result


def attach(model, asset, name, support, positions, surface_z, *, geom_owners=None):
    part = load_model_spec(asset, support=support)
    source = part.worldbody.first_body().name
    native = asset.geometry.get("type") == "lab_part" and name == asset.id
    prefix = "" if native else name + "_"
    body = source if native else name
    meta = {**asset.attributes, "asset": asset.id, "body": body, "device": asset.device,
            "prefix": prefix,
            "sites": _references(asset.sites, prefix, source, body),
            "controls": _references(asset.controls, prefix, source, body)}
    if asset.kind == "object":
        low, high = object_bounds(part.compile(), asset.id)
        meta.update(half_size=np.maximum(-low, high).tolist(), rest_z=float(surface_z - low[2]))
        if support:
            height, radius = support["height"], support["radius"]
            meta.update(support=name + "_stand")
            meta["rest_z"] += height
            model.worldbody.add_geom(name=meta["support"], type=mj.mjtGeom.mjGEOM_CYLINDER,
                                     pos=[0, 0, surface_z + height / 2], size=[radius, height / 2, 0],
                                     rgba=[.2, .38, .47, 1])
    elif support:
        if support["type"] != "tweezer_stand" or asset.placement.get("stand") != support["type"]:
            raise ValidationError(f"Unsupported instrument stand for {name}")
        tweezer_stand(model, positions[name], surface_z)
        meta.update(support=support["type"])
    # MjSpec needs a unique namespace for attached defaults. Keep the names of
    # physical evidence from checked native assemblies when only one is used.
    model.attach(part, prefix=prefix or f"native__{name}__", frame=model.worldbody.add_frame())
    if geom_owners is not None:
        geom_owners.update(dict.fromkeys(part.geoms, asset.id))
    if not native:
        model.body(prefix + source).name = body
        if asset.geometry.get("type") == "primitive":
            model.geom(prefix + source + "_geom").name = name + "_geom"
            if asset.kind == "object":
                model.joint(prefix + source + "_free").name = name + "_free"
    return meta


def restore_native_names(root):
    for element in root.iter():
        for key, value in element.attrib.items():
            if key not in ("class", "childclass") and value.startswith("native__"):
                element.set(key, value.split("__", 2)[-1])
