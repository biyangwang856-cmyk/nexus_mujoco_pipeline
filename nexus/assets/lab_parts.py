"""Extract one registered physical part from a checked battery-lab assembly."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from nexus.core.errors import ValidationError
from nexus import ROOT
from .sources import LAB, _files, _read_checked
from .o6_carrier import vec


def _open_shell(root, body):
    # The source represents a *closed* coin cell. Use its steel silhouette as
    # the floor, and model the open can wall within the same 19 x 3.2 mm envelope.
    root.find(".//mesh").set("scale", "1 1 .125")
    body.find("geom[@name='case_shell_can']").set("pos", "0 0 -.0014")
    floor = body.find("geom[@name='case_shell_body']")
    floor.attrib.update(size=".0095 .0002", pos="0 0 -.0014", mass=".000803", rgba="0 0 0 0")
    for angle in np.arange(32)*np.pi/16:
        ET.SubElement(body, "geom", type="box", size=".00025 .00092 .0014",
                      pos=vec([.00925*np.cos(angle), .00925*np.sin(angle), .0002]),
                      quat=vec([np.cos(angle/2), 0, 0, np.sin(angle/2)]),
                      mass=".000015", material="case_shell_steel")


def _wafer_tweezers(body):
    """Spring-open wafer configuration of the two original 90 mm blades."""
    spread = .21
    arm = body.find("body[@name='tw_arm_b']")
    arm.set("quat", vec(Rotation.from_euler("z", spread).as_quat(scalar_first=True)))
    arm.find("joint").attrib.update(range=vec([-spread, 0]), stiffness=".8", damping=".006", armature=".00001")
    # Stand the bisector upright, with the two gripping faces across world X.
    down = Rotation.from_euler("ZY", [-np.pi/2, np.pi/2])
    body.set("quat", vec((down * Rotation.from_euler("z", -spread/2)).as_quat(scalar_first=True)))
    # Resolve the loaded mesh contacts with a little more compliance than
    # the O6's bare pinch. Chatter at the shank is amplified at the tips.
    for g in body.iter("geom"):
        if g.get("type") == "mesh":
            g.attrib.update(priority="4", condim="6", friction="1.5 .002 .0003",
                            solref=".0015 1", solimp=".995 .995 .0001")
        else:
            g.attrib.update(solref=".001 1", solimp=".999 .999 .0001")
    # Flat, soft wafer-safe shoes on the tapered ends. The inner faces are
    # parallel at the nominal 16 mm aperture. The original tip sites stay live.
    for blade, side, x in ((body, -1, .0885), (arm, 1, .0873)):
        ET.SubElement(blade, "geom", name="tw_pad_" + ("a" if side < 0 else "b"),
                      type="box", size=".0018 .001 .0016", pos=vec([x, side*.0015, 0]),
                      quat=vec(Rotation.from_euler("z", -side*.085).as_quat(scalar_first=True)),
                      rgba=".13 .18 .22 1", mass=".00002", priority="2", condim="6",
                      friction="1 .001 .0003", solref=".001 1", solimp=".94 .94 .0001")


def tweezer_stand(model, position, surface_z):
    x, y, _ = position
    stand = model.worldbody.add_body(name="tweezer_stand", pos=[x, y, surface_z])
    stand.add_geom(name="tweezer_stand", type=mj.mjtGeom.mjGEOM_BOX, size=[.019, .012, .003],
                   pos=[0, 0, .003], rgba=[.24, .46, .52, 1], solref=[.001, 1])
    for side in (-1, 1):
        stand.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[.016, .0015, .009],
                       pos=[0, side*.005, .015], rgba=[.34, .63, .66, 1])


def lab_part(asset, *, wafer_grip=False):
    path = (ROOT / asset.mjcf).resolve()
    if not (path.is_relative_to(LAB) or path.is_relative_to(ROOT / "assets/battery-lab-full")):
        raise ValidationError("Expected a registered battery-lab part")
    source = _read_checked(path, asset.metadata["sha256"])
    files = _files(path, source)
    root = ET.fromstring(source)
    for resource in root.findall("asset/*[@file]"):
        key = resource.get("file")
        if key not in files:
            raise ValidationError(f"Missing lab resource {key}")
        resource.set("file", str(path.parent / key))
    world = root.find("worldbody")
    body = world.find(f"body[@name='{asset.metadata['body']}']")
    if body is None:
        raise ValidationError(f"{asset.id} needs a standalone root body")
    for child in list(world):
        if child != body:
            world.remove(child)
    if wafer_grip:
        _wafer_tweezers(body)
    if asset.kind == "object":
        body.set("name", asset.id)
        for geom in body.findall("geom"):
            geom.attrib.update(solref=".0015 1", solimp=".98 .995 .0001")
        if asset.geometry.get("profile") == "open_shell":
            _open_shell(root, body)
        elif asset.geometry.get("profile") == "rolling_resistance":
            # Rolling resistance keeps the convex dome stable on its pedestal.
            body.find("geom[@name='spring_washer_body']").attrib.update(
                condim="6", friction=".45 .001 .0003")
    # A standalone instrument is passive. Strip the demo station's drive signals.
    for section in ("actuator", "sensor", "keyframe"):
        if (node := root.find(section)) is not None:
            root.remove(node)
    return mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
