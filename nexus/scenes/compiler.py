"""Compile a portable workcell from assets and a physical layout."""
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from nexus.assets.asset_registry import AssetRegistry, load_model_spec
from nexus.assets.assembly import attach, restore_native_names
from nexus.batch.randomization import apply_randomization, restore_randomization
from nexus.core.contracts import SceneSpec
from nexus.core.errors import SceneGateError, ValidationError
from .gates import SceneGates
from .layout import default_table, place
from .scene_registry import SceneRegistry


def _vec(values):
    return " ".join(map(str, values))


def _camera(root, camera):
    if "xyaxes" in camera:
        axes = camera["xyaxes"]
    else:
        z = np.subtract(camera["eye"], camera["look"], dtype=float)
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        axes = [*x, *np.cross(z, x)]
    name = camera.get("name", "workcell")
    node = root.find(f".//camera[@name='{name}']")
    if node is None:
        raise ValidationError(f"Unknown camera: {name}")
    node.attrib.pop("quat", None)
    node.attrib.update(pos=_vec(camera["eye"]), xyaxes=_vec(axes), fovy=str(camera["fovy"]))


def _bundle_files(root, output):
    """Flatten compiler directories, keeping file-based meshes and textures portable."""
    compiler = root.find("compiler")
    directories = {k: Path(compiler.attrib.pop(k, "")) for k in ("meshdir", "texturedir")}
    for i, node in enumerate(root.findall("./asset/*[@file]")):
        base = directories["texturedir" if node.tag == "texture" else "meshdir"]
        src = base / node.get("file")
        dest = output / "resources" / f"{i}_{src.name}"
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
        node.set("file", dest.relative_to(output).as_posix())


class SceneCompiler:
    def __init__(self, assets: AssetRegistry | None = None):
        self.assets = assets or AssetRegistry()

    def compile(self, scene: SceneSpec | str, output: Path, seed: int = 0,
                *, randomization: dict | None = None, recorded: dict | None = None) -> tuple[Path, dict]:
        if isinstance(scene, str):
            scene = SceneRegistry().get(scene)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        robot = self.assets.get(scene.robot)
        if robot.kind != "robot" or not robot.adapter:
            raise ValidationError(f"{robot.id} requires a robot adapter")
        model = load_model_spec(robot)
        # Keep geom references until all attachments are complete. Later world
        # geoms can renumber earlier bodies' geoms, including unnamed ones.
        geom_owners = dict.fromkeys(model.geoms, robot.id)
        table = default_table() | scene.table
        pos, size = table["pos"], table["size"]
        surface_z = pos[2] + size[2]
        model.worldbody.add_geom(name="table", type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                                 rgba=table.get("rgba", [.56, .57, .53, 1]))
        for light in scene.layout.get("lights", [{"pos": [.4, -.4, 1.4], "dir": [0, .25, -1]}]):
            model.worldbody.add_light(**light)
        objects, instruments = {}, {}
        supports = scene.layout.get("supports", {})
        for entity in scene.entities:
            asset = self.assets.get(entity.asset)
            if asset.kind != ("object" if entity in scene.objects else "instrument"):
                raise ValidationError(f"Incorrect asset kind for {entity.name}")
            group = objects if asset.kind == "object" else instruments
            group[entity.name] = attach(model, asset, entity.name, supports.get(entity.name),
                                        scene.layout.get("positions", {}), surface_z, geom_owners=geom_owners)
        root = ET.fromstring(model.to_xml())
        restore_native_names(root)
        if camera := scene.layout.get("camera"):
            _camera(root, camera)
        _bundle_files(root, output)
        declared_sites = {ref["site"] for info in instruments.values()
                          for ref in info["sites"].values() if "site" in ref}
        meta = dict(id=scene.id, seed=seed, robot=robot.id, adapter=robot.adapter,
                    geom_assets=[geom_owners.get(geom) for geom in model.geoms],
                    cameras=list(scene.cameras or robot.cameras),
                    zones={site.get("name"): list(map(float, site.get("size").split()))
                           for site in root.iter("site")
                           if site.get("name") in declared_sites and site.get("type") == "box"},
                    support="table", objects=objects, instruments=instruments,
                    instrument_supports={i["body"]: i["support"] for i in instruments.values() if "support" in i})
        rng = np.random.default_rng(seed)
        xml = output / "scene.xml"
        if recorded:
            restore_randomization(root, xml, recorded)
            meta["randomization"] = recorded
        else:
            meta["randomization"] = apply_randomization(root, xml, objects, randomization or {}, seed)
        attempts = 50 if scene.layout.get("mode") == "random_region" else 1
        for attempt in range(1, attempts + 1):
            try:
                place(scene.layout, objects, instruments, surface_z, rng, seed)
                # MjSpec serializes at limited precision. Keep the exact sampled coordinates for replay.
                for info in (objects | instruments).values():
                    body = root.find(f".//body[@name='{info['body']}']")
                    body.set("pos", _vec(info["pos"]))
                    if "quat" in info:
                        body.set("quat", _vec(info["quat"]))
                for name, info in objects.items():
                    if "support" in info:
                        stand_z = surface_z + supports[name]["height"] / 2
                        stand = root.find(f".//geom[@name='{info['support']}']")
                        stand.set("pos", _vec([*info["pos"][:2], stand_z]))
                ET.ElementTree(root).write(xml, encoding="utf-8")
                meta["gates"] = SceneGates.verify(xml, meta)
                break
            except SceneGateError as error:
                if attempts == 1:
                    raise
                if attempt == attempts:
                    raise SceneGateError(f"{scene.id} placement failed after {attempt} attempts: {error}") from error
        meta["placement_attempts"] = attempt
        (output / "scene_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        return xml, meta
