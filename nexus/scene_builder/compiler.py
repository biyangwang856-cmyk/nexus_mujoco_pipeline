"""Resolve asset packages, place objects and admit a portable workcell."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from nexus.plugins import load_plugin
from nexus.core.asset_registry import AssetRegistry, load_model_spec, object_bounds
from nexus.core.contracts import SceneSpec, SkillPlan
from nexus.core.scene_registry import SceneRegistry
from .gates import SceneGates
from .lab_parts import lab_part, tweezer_stand
from .o6_carrier import camera_axes, vec


def _place(placement, objects, seed):
    rng = np.random.default_rng(seed)
    randomize = placement.get("mode", "fixed") == "random_tabletop"
    clearance = float(placement.get("min_clearance_m", 0))
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("Invalid placement clearance")
    if randomize:
        region = np.asarray(placement.get("region_xy"), dtype=float)
        if region.shape == (4,):
            region = region.reshape(2, 2)
        if region.shape != (2, 2) or not np.isfinite(region).all() or np.any(region[:, 0] >= region[:, 1]):
            raise ValueError("Invalid placement region_xy, expected [[xmin,xmax],[ymin,ymax]]")
    placed = []
    for name, obj in objects.items():
        radius = np.linalg.norm(obj["half_size"][:2])
        for _ in range(1000 if randomize else 1):
            if randomize:
                point = rng.uniform(region[:, 0], region[:, 1])
            else:
                point = np.asarray(placement.get("positions", {}).get(name), dtype=float)
                if point.shape not in ((2,), (3,)) or not np.isfinite(point).all():
                    raise ValueError(f"Supply placement.positions.{name} as [x,y] or [x,y,z]")
            if all(np.linalg.norm(point[:2] - xy) >= radius + r + clearance for xy, r in placed):
                placed.append((point[:2], radius))
                obj["pos"] = [*point[:2].tolist(), float(point[2]) if len(point) == 3 else obj["rest_z"]]
                break
        else:
            raise ValueError(f"No collision-free placement for {name}")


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
                plan: SkillPlan | None = None) -> tuple[Path, dict]:
        if isinstance(scene, str):
            scene = SceneRegistry().get(scene)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        robot = self.assets.get(scene.robot)
        if robot.kind != "robot":
            raise ValueError(f"{robot.id} is not a robot")
        if scene.plugin:
            plugin = load_plugin(scene.plugin)
            return plugin.build_scene(scene, output, seed, plan or plugin.make_plan(scene))
        model = load_model_spec(robot)
        model.worldbody.add_geom(name="table", type=mj.mjtGeom.mjGEOM_BOX,
                                 pos=[.4, 0, -.025], size=[.6, .5, .025],
                                 rgba=scene.placement.get("table_rgba", [.56, .57, .53, 1]))
        model.worldbody.add_light(pos=[.4, -.4, 1.4], dir=[0, .25, -1])
        objects, parts = {}, {}
        supports = scene.placement.get("supports", {})
        instrument_supports = {}
        for name in scene.objects + scene.instruments:
            asset = self.assets.get(name)
            if asset.kind != ("object" if name in scene.objects else "instrument"):
                raise ValueError(f"Incorrect kind for {name}")
            if asset.kind == "instrument" and name in supports:
                if name != "blab_tweezers" or supports[name].get("type") != "tweezer_stand":
                    raise ValueError(f"Unsupported instrument stand for {name}")
                part = lab_part(asset, wafer_grip=True)
                tweezer_stand(model, scene.placement["positions"][name])
                instrument_supports[asset.metadata["body"]] = "tweezer_stand"
            else:
                part = lab_part(asset) if asset.metadata.get("plugin") == "battery_lab" else load_model_spec(asset)
            parts[name] = part
            if asset.kind == "object":
                low, high = object_bounds(part.compile(), name)
                objects[name] = {"half_size": np.maximum(-low, high).tolist(), "rest_z": float(-low[2])}
        if "case_shell" in objects and self.assets.get("case_shell").metadata.get("plugin") == "battery_lab":
            objects["case_shell"]["inner_radius"] = .009
        _place(scene.placement, objects, seed)
        for name, stand in supports.items():
            if name in scene.instruments:
                continue
            obj = objects[name]
            height, radius = stand["height"], stand["radius"]
            obj["pos"][2] += height
            obj["support"] = name + "_stand"
            model.worldbody.add_geom(name=obj["support"], type=mj.mjtGeom.mjGEOM_CYLINDER,
                                     pos=[*obj["pos"][:2], height/2], size=[radius, height/2, 0],
                                     rgba=[.2, .38, .47, 1])
        for name, part in parts.items():
            if name in objects:
                part.body(name).pos = objects[name]["pos"]
            elif name in scene.placement.get("positions", {}):
                part.worldbody.first_body().pos = scene.placement["positions"][name]
            asset = self.assets.get(name)
            if asset.metadata.get("plugin") == "battery_lab" or asset.geometry.get("type") == "lab_part":
                model.attach(part, prefix=f"lab__{name}__", frame=model.worldbody.add_frame())
                continue
            model.attach(part, prefix=name + "_", frame=model.worldbody.add_frame())
            if name in objects:
                model.body(f"{name}_{name}").name = name
                if self.assets.get(name).geometry.get("type") == "primitive":
                    model.geom(f"{name}_{name}_geom").name = f"{name}_geom"
                    model.joint(f"{name}_{name}_free").name = f"{name}_free"
        root = ET.fromstring(model.to_xml())
        # Preserve the registered sub-body and joint names used in physical evidence.
        for element in root.iter():
            for key, value in element.attrib.items():
                if key not in ("class", "childclass") and value.startswith("lab__"):
                    element.set(key, value.split("__", 2)[-1])
        # MjSpec serializes at limited precision. Keep sampled coordinates exact for replay.
        for name, obj in objects.items():
            root.find(f".//body[@name='{name}']").set("pos", " ".join(map(str, obj["pos"])))
        if camera := scene.placement.get("camera"):
            direction = np.subtract(camera["look"], camera["eye"])
            root.find(".//camera[@name='workcell']").attrib.pop("quat", None)
            root.find(".//camera[@name='workcell']").attrib.update(
                pos=vec(camera["eye"]), xyaxes=camera_axes(direction), fovy=str(camera["fovy"]))
        _bundle_files(root, output)
        xml = output / "scene.xml"
        ET.ElementTree(root).write(xml, encoding="utf-8")
        meta = dict(id=scene.id, goal=scene.goal, seed=seed, robot=robot.id, cameras=list(scene.cameras or robot.cameras),
                    zones={site.get("name"): list(map(float, site.get("size").split()))
                           for site in root.iter("site") if site.get("name", "").endswith("_zone")},
                    support="table", objects=objects, instruments=scene.instruments)
        if instrument_supports:
            meta["instrument_supports"] = instrument_supports
        meta["gates"] = SceneGates.verify(xml, meta)
        (output / "scene_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        return xml, meta
