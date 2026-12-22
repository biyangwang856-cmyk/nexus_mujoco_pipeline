"""Build a robot-only model from either licensed G2 bundle for a pure stage."""
from xml.etree import ElementTree as ET

import mujoco as mj

from nexus import ROOT
from o6_hand import O6_TCP_IN_BASE_POS, resolve_o6_assets_dir, swap_g2_to_o6_v2


def g2_spec(asset):
    if asset.id == "g2crsb_o6_v2":
        from nexus.plugins.battery_lab.assets_bridge import G2, _read_checked
        path = G2
        root = ET.fromstring(_read_checked(path, asset.metadata["sha256"]))
        world = root.find("worldbody")
        for child in list(world):
            if child.get("name") != "base_link" and child.tag != "camera":
                world.remove(child)
        swap_g2_to_o6_v2(root, resolve_o6_assets_dir(ROOT / "assets"))
    else:
        from nexus.plugins.cell_cycle.assets_bridge import DEFAULT_SOURCE, validate_asset
        validate_asset(asset)
        # Import only the robot component. The captured station has its own
        # objects, drives and timeline, which belong to the legacy plugin.
        path = DEFAULT_SOURCE / "assets/g2_o6.xml"
        root = ET.parse(path).getroot()
        root.tag = "mujoco"
        world = root.find("worldbody")
        for side in ("l", "r"):
            base = world.find(f".//body[@name='{side}h_hand_base_link']")
            if world.find(f".//site[@name='tcp_{side}']") is None:
                ET.SubElement(base, "site", name=f"tcp_{side}", rgba="0 0 0 0",
                              pos=" ".join(map(str, O6_TCP_IN_BASE_POS)))
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler", angle="radian")
    for kind in ("mesh", "texture"):
        folder = compiler.attrib.pop(kind+"dir", "")
        for resource in root.findall(f"asset/{kind}[@file]"):
            source = path.parent / folder / resource.get("file")
            if not source.is_file():
                source = path.parent.parent / folder / resource.get("file")
            resource.set("file", str(source.resolve()))
    if world.find(".//camera[@name='workcell']") is None:
        ET.SubElement(world, "camera", name="workcell", pos="1.7 -1.6 1.7",
                      xyaxes=".8 .6 0 -.24 .32 .92", fovy="52")
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)
    return mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
