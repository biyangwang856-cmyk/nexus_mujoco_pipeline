"""Seeded changes to the portable scene, shared by gates, execution and replay."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from nexus.core.errors import ValidationError


_PRIMITIVES = (mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE,
               mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_ELLIPSOID)
_DEFAULTS = {
    "lighting": {"intensity_pct": .3, "direction_deg": 20.},
    "color": {"delta": .12},
    "camera": {"pos_m": .02, "rot_deg": 3.},
    "physics": {"friction_pct": .2, "mass_pct": .2},
}


def _options(config):
    if unknown := config.keys() - _DEFAULTS.keys():
        raise ValidationError(f"Unknown randomization fields: {sorted(unknown)}")
    options = {}
    for key, defaults in _DEFAULTS.items():
        value = config.get(key, False)
        if value is False:
            continue
        if value is True:
            value = {}
        if not isinstance(value, dict) or value.keys() - defaults.keys():
            raise ValidationError(f"Invalid randomization settings for {key}")
        for name, amount in value.items():
            if (type(amount) not in (float, int) or not np.isfinite(amount) or amount < 0
                    or name.endswith("_pct") and amount >= 1):
                raise ValidationError(f"Invalid randomization range for {key}.{name}")
        options[key] = defaults | value
    return options


def _rotation(rng, degrees):
    axis = rng.normal(size=3)
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * rng.uniform(-degrees, degrees), degrees=True)


def _set(node, **vectors):
    values = {key: value.tolist() for key, value in vectors.items()}
    for key, vector in values.items():
        node.set(key, " ".join(map(str, vector)))
    return values


def _scale_mass(body, model, i, factor):
    # Explicit principal axes handle both inferred mass and full inertia tensors.
    inertial = body.find("inertial")
    if inertial is None:
        inertial = ET.SubElement(body, "inertial")
    else:
        inertial.attrib.clear()
    mass = float(model.body_mass[i] * factor)
    inertial.set("mass", str(mass))
    _set(inertial, pos=model.body_ipos[i], quat=model.body_iquat[i],
         diaginertia=model.body_inertia[i] * factor)
    return mass


def apply_randomization(root: ET.Element, xml: Path, objects: dict, config: dict, seed: int) -> dict:
    """Resolve inherited MJCF defaults once. Write sampled attributes into the XML tree."""
    options = _options(config)
    if not options:
        return {}
    ET.ElementTree(root).write(xml, encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(xml))
    world = root.find("worldbody")
    bodies = [world, *world.iter("body")]
    # Keep domain draws independent of placement and of each other.
    lights, cameras, colors, dynamics = np.random.default_rng(seed).spawn(4)
    record = {}
    if light := options.get("lighting"):
        values = record["lighting"] = {}
        for i, node in enumerate(n for body in bodies for n in body.findall("light")):
            direction = _rotation(lights, light["direction_deg"]).apply(model.light_dir[i])
            scale = 1 + lights.uniform(-1, 1) * light["intensity_pct"]
            values[node.get("name", str(i))] = _set(
                node, dir=direction, diffuse=model.light_diffuse[i] * scale,
                ambient=model.light_ambient[i] * scale)
    if camera := options.get("camera"):
        values = record["camera"] = {}
        for i, node in enumerate(n for body in bodies for n in body.findall("camera")):
            pos = model.cam_pos[i] + cameras.uniform(-1, 1, 3) * camera["pos_m"]
            rotation = Rotation.from_quat(model.cam_quat[i], scalar_first=True)
            quat = (rotation * _rotation(cameras, camera["rot_deg"])).as_quat(scalar_first=True)
            for key in ("xyaxes", "axisangle", "euler", "zaxis"):
                node.attrib.pop(key, None)
            values[node.get("name", str(i))] = _set(node, pos=pos, quat=quat)
    roots = {model.body(info["body"]).id for info in objects.values()}
    color, physics = options.get("color"), options.get("physics")
    if color:
        record["color"] = {}
    if physics:
        record["physics"] = {"mass": {}, "friction": {}}
    for i, body in enumerate(bodies):
        is_object = model.body_rootid[i] in roots
        if is_object and physics and model.body_mass[i] > 0:
            factor = 1 + dynamics.uniform(-1, 1) * physics["mass_pct"]
            record["physics"]["mass"][body.get("name", str(i))] = _scale_mass(body, model, i, factor)
        for g, node in enumerate(body.findall("geom"), start=int(model.body_geomadr[i])):
            name = node.get("name", str(g))
            if is_object and physics:
                friction = model.geom_friction[g] * (1 + dynamics.uniform(-1, 1) * physics["friction_pct"])
                record["physics"]["friction"][name] = _set(node, friction=friction)["friction"]
            if (color and (is_object or name == "table") and model.geom_matid[g] == -1
                    and int(model.geom_type[g]) in _PRIMITIVES):
                rgba = model.geom_rgba[g].copy()
                rgba[:3] = np.clip(rgba[:3] + colors.uniform(-1, 1, 3) * color["delta"], 0, 1)
                record["color"][name] = _set(node, rgba=rgba)["rgba"]
    return record


def restore_randomization(root: ET.Element, xml: Path, record: dict) -> None:
    """Apply the realized lineage values before placement and all physical gates."""
    ET.ElementTree(root).write(xml, encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(xml))
    world = root.find("worldbody")
    bodies = [world, *world.iter("body")]
    for key, tag, fields in (("lighting", "light", ("dir", "diffuse", "ambient")),
                             ("camera", "camera", ("pos", "quat"))):
        if key not in record:
            continue
        for i, node in enumerate(n for body in bodies for n in body.findall(tag)):
            values = record[key][node.get("name", str(i))]
            if tag == "camera":
                for attr in ("xyaxes", "axisangle", "euler", "zaxis"):
                    node.attrib.pop(attr, None)
            _set(node, **{field: np.asarray(values[field], dtype=float) for field in fields})
    physics = record.get("physics", {})
    masses, friction = physics.get("mass", {}), physics.get("friction", {})
    colors = record.get("color", {})
    for i, body in enumerate(bodies):
        key = body.get("name", str(i))
        if key in masses:
            _scale_mass(body, model, i, masses[key] / model.body_mass[i])
        for g, node in enumerate(body.findall("geom"), start=int(model.body_geomadr[i])):
            name = node.get("name", str(g))
            if name in friction:
                _set(node, friction=np.asarray(friction[name], dtype=float))
            if name in colors:
                _set(node, rgba=np.asarray(colors[name], dtype=float))
