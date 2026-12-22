"""Extract one registered physical part from a checked battery-lab assembly."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from nexus import ROOT
from nexus.plugins.battery_lab.assets_bridge import LAB, _files, _read_checked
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


def lab_part(asset):
    path = (ROOT / asset.mjcf).resolve()
    if not (path.is_relative_to(LAB) or path.is_relative_to(ROOT / "assets/battery-lab-full")):
        raise ValueError("Expected a registered battery-lab part")
    source = _read_checked(path, asset.metadata["sha256"])
    files = _files(path, source)
    root = ET.fromstring(source)
    for resource in root.findall("asset/*[@file]"):
        key = resource.get("file")
        if key not in files:
            raise ValueError(f"Missing lab resource {key}")
        resource.set("file", str(path.parent / key))
    world = root.find("worldbody")
    body = world.find(f"body[@name='{asset.metadata['body']}']")
    if body is None:
        raise ValueError(f"{asset.id} needs a standalone root body")
    for child in list(world):
        if child != body:
            world.remove(child)
    if asset.kind == "object":
        body.set("name", asset.id)
        for geom in body.findall("geom"):
            geom.attrib.update(solref=".0015 1", solimp=".98 .995 .0001")
        if asset.id == "case_shell":
            _open_shell(root, body)
    # A standalone instrument is passive. Strip the demo station's drive signals.
    for section in ("actuator", "sensor", "keyframe"):
        if (node := root.find(section)) is not None:
            root.remove(node)
    return mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
