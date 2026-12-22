"""Mount the official O6 on a six-axis position-controlled laboratory wrist."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from nexus import ROOT
from nexus.robots.o6_hand import resolve_o6_assets_dir

AXES = ("x", "y", "z", "yaw", "pitch", "roll")
# Mechanical mounting rotation, wxyz. The thumb faces the index along tool X.
MOUNT = (.49452865, -.14560471, .79090458, -.32971294)


def vec(values):
    return " ".join(map(str, values))


def camera_axes(direction):
    z = -np.asarray(direction, dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    return vec([*x, *np.cross(z, x)])


def carrier_spec():
    directory = resolve_o6_assets_dir(ROOT / "assets")
    root = ET.parse(directory / "linkerhand_o6_right.xml").getroot()
    root.find("compiler").set("meshdir", str(directory / "meshes"))
    option = root.find("option")
    option.remove(option.find("flag"))  # native CCD for thin disc/mesh contact
    option.attrib.update(timestep="0.0005", impratio="100", tolerance="1e-12")
    root.find(".//default/joint").attrib.update(armature=".001", damping=".04", frictionloss="0")
    for joint in root.findall("equality/joint"):
        joint.set("solref", ".002 1")
    for act in root.findall("actuator/position"):
        act.attrib.update(name=act.get("joint"), kp="90", kv=".65")
    world = root.find("worldbody")
    hand = world.find("body")
    world.remove(hand)
    hand.set("quat", vec(MOUNT))
    for body in hand.iter("body"):
        body.set("gravcomp", "1")
    for geom in hand.iter("geom"):
        mesh = geom.get("mesh")
        if mesh.endswith("_col"):
            geom.attrib.update(name=f"rh_{mesh}_geom", rgba="0 0 0 0", condim="6",
                               priority="3", solref=".001 1", solimp=".9999 .9999 .001",
                               friction="1.5 .002 .0003")
        else:
            geom.set("rgba", ".16 .22 .27 1" if "distal" in mesh else ".84 .87 .9 1")
    wrist = ET.SubElement(world, "body", name="carrier", pos=".21 -.04 .235", gravcomp="1")
    for i, name in enumerate(AXES):
        axis = np.eye(3, dtype=int)[i if i < 3 else 5-i]
        ET.SubElement(wrist, "joint", name=name, type="slide" if i < 3 else "hinge",
                      axis=vec(axis), armature=".3" if i < 3 else ".01")
        kp, kv = (30000, 320) if i < 3 else (500, 6)
        ET.SubElement(root.find("actuator"), "position", name="carrier_"+name, joint=name,
                      kp=str(kp), kv=str(kv))
    ET.SubElement(wrist, "geom", type="cylinder", quat=hand.get("quat"),
                  size=".027 .012", mass=".1", rgba=".12 .18 .24 1", contype="0", conaffinity="0")
    wrist.append(hand)
    ET.SubElement(hand, "site", name="tcp_r", pos="0 0 .145", rgba="0 0 0 0")
    ET.SubElement(wrist, "camera", name="wrist", pos=".07 -.155 -.020",
                  xyaxes=camera_axes([.026, .095, -.063]), fovy="62")
    ET.SubElement(world, "camera", name="workcell", pos=".4 -.8 .55",
                  xyaxes=camera_axes([0, .8, -.45]), fovy="45")
    return mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
