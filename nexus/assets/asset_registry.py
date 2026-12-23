"""Asset discovery, MuJoCo validation and installation."""
from __future__ import annotations
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from nexus import ROOT
from nexus.core.contracts import AssetSpec
from nexus.core.errors import MissingAssetError, RegistryError, ValidationError
from .sources import validate_capture_asset, validate_lab_asset


def _vector(values, count, label):
    vector = np.asarray(values, dtype=float).reshape(-1)
    if len(vector) != count or not np.isfinite(vector).all():
        raise ValidationError(f"Expected {count} finite values for {label}")
    return vector


def primitive_xml(asset: AssetSpec) -> str:
    geometry = asset.geometry
    shape = geometry.get("shape", "box")
    sizes = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2, "ellipsoid": 3}
    if shape not in sizes:
        raise ValidationError(f"Unsupported primitive: {shape}")
    size = _vector(geometry.get("size"), sizes[shape], "size")
    mass = float(geometry.get("mass", 0))
    friction = _vector(geometry.get("friction", [1, .005, .0001]), 3, "friction")
    color = _vector(geometry.get("rgba", [.6, .6, .6, 1]), 4, "rgba")
    if not np.isfinite(mass) or mass <= 0 or np.any(size <= 0) or np.any(friction < 0):
        raise ValidationError("Invalid primitive mass, size or friction")
    root = ET.Element("mujoco", model=asset.id)
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=asset.id)
    if asset.kind == "object":
        ET.SubElement(body, "freejoint", name=asset.id + "_free")
    ET.SubElement(body, "geom", name=asset.id + "_geom", type=shape, condim="4",
                  size=" ".join(map(str, size)), mass=str(mass), rgba=" ".join(map(str, color)),
                  friction=" ".join(map(str, friction)))
    return ET.tostring(root, encoding="unicode")


def load_model_spec(asset: AssetSpec, *, support: dict | None = None) -> mj.MjSpec:
    if asset.geometry.get("type") == "g2":
        from .g2 import g2_spec
        return g2_spec(asset)
    if asset.geometry.get("type") == "lab_part":
        from .lab_parts import lab_part
        return lab_part(asset, wafer_grip=bool(support and support.get("type") == "tweezer_stand"))
    if asset.geometry.get("type") == "o6_carrier":
        from .o6_carrier import carrier_spec
        return carrier_spec()
    if asset.geometry.get("type") == "chemlab":
        from .chemlab import chemlab_spec
        return chemlab_spec(asset)
    if asset.geometry.get("type") == "primitive":
        return mj.MjSpec.from_string(primitive_xml(asset))
    if not asset.mjcf or not asset.source_dir:
        raise ValidationError(f"{asset.id}: supply geometry.type=primitive or mjcf")
    path = (asset.source_dir / asset.mjcf).resolve()
    if not path.is_relative_to(asset.source_dir) or not path.is_file():
        raise ValidationError("MJCF must be a local file in the asset directory")
    pending, visited = [path], set()
    while pending:
        document = pending.pop()
        if document in visited:
            continue
        visited.add(document)
        for include in ET.parse(document).iter("include"):
            child = (document.parent / include.attrib["file"]).resolve()
            if not child.is_relative_to(asset.source_dir) or not child.is_file():
                raise ValidationError(f"Missing or external MJCF include: {child}")
            pending.append(child)
    model = mj.MjSpec.from_file(str(path))
    # Attachment discards the child's compiler directories. Resolve resources
    # before composing models, then copy them beside the final scene XML.
    for entries, directory in ((model.meshes, model.meshdir), (model.textures, model.texturedir),
                               (model.hfields, model.meshdir)):
        for entry in entries:
            if entry.file:
                source = (path.parent / directory / entry.file).resolve()
                if not source.is_relative_to(asset.source_dir) or not source.is_file():
                    raise ValidationError(f"Missing or external asset dependency: {entry.file}")
                entry.file = str(source)
    return model


def object_bounds(model: mj.MjModel, name: str) -> tuple[np.ndarray, np.ndarray]:
    """World-aligned collision bounds relative to a rigid object's initial origin."""
    if (model.njnt != 1 or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            or model.body(model.jnt_bodyid[0]).name != name or model.neq or model.nu
            or np.any(model.body_gravcomp) or np.any(model.body_parentid[2:] == 0)):
        raise ValidationError(f"{name} must be a passive rigid body with one named root and one free joint")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    collision = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    if not len(collision) or np.any(model.geom_bodyid[collision] == 0):
        raise ValidationError(f"{name} needs collision geometry attached to its free body")
    rot = data.geom_xmat[collision].reshape(-1, 3, 3)
    aabb = model.geom_aabb[collision]
    centers = data.geom_xpos[collision] - data.body(name).xpos + (rot @ aabb[:, :3, None])[:, :, 0]
    extents = (abs(rot) @ aabb[:, 3:, None])[:, :, 0]
    return (centers - extents).min(axis=0), (centers + extents).max(axis=0)


def drop_test(spec: mj.MjSpec, name: str) -> dict:
    low, _ = object_bounds(spec.compile(), name)
    spec.body(name).pos = [0, 0, .06 - low[2]]
    spec.worldbody.add_geom(name="test_floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, .01])
    model = spec.compile()
    if not np.allclose(model.opt.gravity, [0, 0, -9.81]) or not .00001 <= model.opt.timestep <= .01:
        raise ValidationError("Invalid object gravity or timestep")
    data = mj.MjData(model)
    mass = float(model.body_subtreemass[model.body(name).id])
    mj.mj_step(model, data, nstep=round(.08 / model.opt.timestep))
    if not .02 < data.qpos[2] + low[2] < .04:
        raise ValidationError(f"{name} failed free fall")
    mj.mj_step(model, data, nstep=round(.5 / model.opt.timestep))
    if (not np.isfinite(mass) or mass <= 0 or not np.isfinite(data.qpos).all()
            or not data.ncon or np.linalg.norm(data.qvel) > .05 or data.time < .55
            or np.linalg.norm(data.qpos[:2]) > .1 or np.any(data.warning.number)):
        raise ValidationError(f"{name} failed gravity settle")
    return {"mass": mass, "settled": True}


class AssetRegistry:
    def __init__(self, root: Path = ROOT / "library/assets"):
        self.root = Path(root)
        self.discover()

    def discover(self) -> list[AssetSpec]:
        assets = {}
        for path in sorted(self.root.rglob("asset.yaml")):
            spec = AssetSpec.load(path)
            if spec.id in assets:
                raise RegistryError(f"Duplicate asset ID: {spec.id}")
            assets[spec.id] = spec
        self._assets = assets
        return self.list()

    def get(self, asset_id: str) -> AssetSpec:
        if asset_id not in self._assets:
            raise MissingAssetError([asset_id])
        return self._assets[asset_id]

    def list(self, kind: str | None = None) -> list[AssetSpec]:
        return [a for a in self._assets.values() if not kind or a.kind == kind]

    def search(self, query: str, kind: str | None = None) -> list[AssetSpec]:
        return [a for a in self.list(kind) if query.casefold() in f"{a.id} {a.description}".casefold()]

    def validate(self, asset: str | AssetSpec) -> dict:
        spec = self.get(asset) if isinstance(asset, str) else asset
        if "manifest" in spec.metadata:
            return validate_capture_asset(spec)
        if plugin := spec.metadata.get("plugin"):
            if plugin == "battery_lab":
                return validate_lab_asset(spec)
            raise ValidationError(f"Unsupported asset source: {plugin}")
        model_spec = load_model_spec(spec)
        model = model_spec.compile()
        if spec.kind == "object":
            return drop_test(model_spec, spec.id)
        for camera in spec.cameras:
            model.camera(camera)
        return {"bodies": model.nbody, "geoms": model.ngeom}

    def register(self, source_dir: Path, overwrite: bool = False) -> AssetSpec:
        source = Path(source_dir).resolve()
        asset = AssetSpec.load(source / "asset.yaml")
        if any(path.parent != source for path in source.rglob("asset.yaml")):
            raise ValidationError("Submit one asset.yaml per asset directory")
        destination = (self.root / (asset.kind + "s") / asset.id).resolve()
        if asset.id in self._assets and self.get(asset.id).source_dir != destination:
            raise FileExistsError(f"ID already owned by a different library path: {asset.id}")
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        if source == destination:
            self.validate(asset)
            self._assets[asset.id] = asset
            return asset
        if source in destination.parents or destination in source.parents:
            raise ValidationError("Installation source and destination must be separate directories")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as staging:
            copied = Path(staging) / "new"
            shutil.copytree(source, copied)
            self.validate(AssetSpec.load(copied / "asset.yaml"))
            backup = Path(staging) / "old"
            if destination.exists():
                destination.rename(backup)
            try:
                copied.rename(destination)
            except OSError:
                if backup.exists():
                    backup.rename(destination)
                raise
        result = AssetSpec.load(destination / "asset.yaml")
        self._assets[result.id] = result
        return result
