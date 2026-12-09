"""Reuse the battery lab MJCF fixtures in the G2 workcell."""

from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

FLOOR = 0.89
CLEANER_HANDOFF = (.50, -.38)
CLEANER_HANDOFF_PAD = "cleaner_handoff_pad"
INPUTS = {
    "ultrasonic_clean": ("ultrasonic_cleaner.xml", "cleaner_practice_parts.xml"),
    "xs205_weigh": ("balance.xml", "cleaner_practice_parts.xml"),
    "pipette_transfer": ("pipette.xml",),
}


def vec(values):
    return " ".join(format(value, ".10g") for value in values)


def place(node, xy, z, rotation):
    node.set("pos", vec((*xy, z)))
    node.set("quat", vec(np.roll(rotation.as_quat(), 1)))
    node.attrib.pop("euler", None)
    return node


def part(parent, name, xy, radius, length, mass):
    body = ET.SubElement(parent, "body", name=name, pos=vec((*xy, FLOOR + length / 2 + .001)))
    ET.SubElement(body, "freejoint", name=f"{name}_free")
    ET.SubElement(body, "geom", type="cylinder", name=f"{name}_collision", size=vec((radius, length / 2)),
                  mass=str(mass), rgba=".95 .68 .28 1", friction="1.4 .008 .0004")
    return body


def cup(world, name, xy, filled):
    base = ET.SubElement(world, "body", name=name, pos=vec((*xy, FLOOR)))
    ET.SubElement(base, "geom", name=name+"_floor", type="cylinder", size=".028 .002", pos="0 0 .002", rgba=".73 .79 .83 1")
    for index, angle in enumerate(np.linspace(0, 2*np.pi, 16, endpoint=False)):
        ET.SubElement(base, "geom", name=f"{name}_wall_{index}", type="box", size=".0012 .0058 .028",
                      pos=vec((.028*np.cos(angle), .028*np.sin(angle), .031)),
                      quat=vec((np.cos(angle/2), 0, 0, np.sin(angle/2))), rgba=".63 .76 .83 .34")
    ET.SubElement(base, "site", name=f"{name}_port", pos="0 0 .027" if filled else "0 0 .052", size=".001", rgba="0 0 0 0")
    ET.SubElement(base, "geom", name=f"{name}_liquid", type="cylinder", size=".026 .0005",
                  pos="0 0 .032" if filled else "0 0 .005", rgba=".12 .59 .93 .55" if filled else ".12 .59 .93 0",
                  contype="0", conaffinity="0", group="2")


def detached_tip(pipette, world):
    tip = pipette.find("body[@name='pipette_tip']")
    pipette.remove(tip)
    tip.remove(tip.find("joint"))
    tip.insert(0, ET.Element("freejoint", name="pipette_tip_free"))
    # Replace the solid collar with a physically hollow press-fit socket. Keep the upstream visual.
    tip.remove(tip.find("geom[@name='pipette_tip_collar_collision']"))
    tip.set("pos", vec((.59, -.28, FLOOR+.055)))
    for index, angle in enumerate(np.linspace(0, 2*np.pi, 16, endpoint=False)):
        ET.SubElement(tip, "geom", name=f"tip_socket_{index}", type="box", size=".00148 .00067 .0052",
                      pos=vec((.00383*np.cos(angle), .00383*np.sin(angle), .0018)),
                      quat=vec((np.cos(angle/2),0,0,np.sin(angle/2))), mass=".00001", rgba="0 0 0 0", friction="1.5 .002 .0001")
    world.append(tip)
    rack = ET.SubElement(world, "body", name="tip_rack", pos=vec((.59, -.28, FLOOR)))
    ET.SubElement(rack, "geom", type="box", size=".034 .031 .004", pos="0 0 .004", rgba=".22 .28 .33 1")
    for index, angle in enumerate(np.linspace(0, 2*np.pi, 8, endpoint=False)):
        ET.SubElement(rack, "geom", name=f"tip_rack_{index}", type="box", size=".005 .003 .020",
                      pos=vec((.0075*np.cos(angle),.0075*np.sin(angle),.032)),
                      quat=vec((np.cos(angle/2),0,0,np.sin(angle/2))), rgba=".22 .28 .33 1", friction=".15 .001 .0001")


def section(root, tag):
    element = root.find(tag)
    return element if element is not None else ET.SubElement(root, tag)


def merge_asset(root, source):
    tree = ET.parse(source).getroot()
    for tag in ("asset", "default", "worldbody"):
        old = tree.find(tag)
        if old is None:
            continue
        for child in old:
            item = deepcopy(child)
            for node in item.iter():
                if "file" in node.attrib:
                    path = (source.parent / node.attrib["file"]).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    node.set("file", str(path))
            section(root, tag).append(item)


def fit_gripper_extensions(root, base):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(base))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    axis = data.site("tcp_r").xmat.reshape(3,3)[:,2]
    world = root.find("worldbody")
    for finger in (1,2):
        body_name = f"gripper_r_support_link{finger}"
        geom = model.geom(f"pad_{body_name}")
        mesh = model.mesh(int(geom.dataid[0]))
        offset = int(mesh.vertadr[0])
        vertices = model.mesh_vert[offset:offset+int(mesh.vertnum[0])] @ data.geom(geom.id).xmat.reshape(3,3).T
        points = vertices + data.geom(geom.id).xpos
        reach = points @ axis
        tip = points[reach > reach.max()-.007].mean(axis=0)
        body = data.body(body_name)
        rot = body.xmat.reshape(3,3)
        anchor = rot.T @ (tip-body.xpos)
        direction = rot.T @ axis
        node = next(node for node in world.iter("body") if node.get("name") == body_name)
        ET.SubElement(node,"geom",name=f"lab_extension_{finger}",type="capsule",size=".0036",
                      fromto=vec((*(anchor-direction*.010),*(anchor+direction*.056))),
                      rgba=".72 .44 .15 1",contype="2",conaffinity="1",mass="0",friction="1.7 .030 .002")


def build_lab_scene(root, assets, goal, *, directory=None, task_plan=None, use_o6=False):
    world = root.find("worldbody")
    for body in list(world.findall("body")):
        if body.get("name") != "base_link":
            world.remove(body)
    sensor = root.find("sensor")
    if sensor is not None:
        root.remove(sensor)
    base_assets = root.find("asset")
    for mesh in list(base_assets.findall("mesh")):
        if mesh.get("name", "").startswith("xpr_"):
            base_assets.remove(mesh)
    sources = assets / "battery-lab"
    if goal not in INPUTS:
        from advanced_lab_scene import configure_advanced

        return configure_advanced(root,sources,assets/"scene-v2"/"scene.xml",directory,goal,task_plan,use_o6=use_o6)
    provenance = {}
    for name in INPUTS[goal]:
        path = sources / name
        with path.open("rb") as stream:
            provenance[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        merge_asset(root, path)
    fixture_frame = Rotation.from_euler("z", -90, degrees=True)
    if goal in ("ultrasonic_clean", "xs205_weigh"):
        fixture_name = "uc_station" if goal == "ultrasonic_clean" else "balance"
        fixture = world.find(f"body[@name='{fixture_name}']")
        xy = (.65, .010) if goal == "ultrasonic_clean" else (.65, -.035)
        if goal == "xs205_weigh":
            fixture_frame = Rotation.from_euler("z", -135, degrees=True)
        deck_z = FLOOR - .075 if goal == "ultrasonic_clean" else FLOOR
        place(fixture, xy, deck_z, fixture_frame)
        if goal == "ultrasonic_clean":
            front_bench = world.find("geom[@name='tabletop']")
            front_bench.set("pos",vec((.475,-.40,FLOOR-.02)))
            front_bench.set("size",".075 .24 .02")
            ET.SubElement(world,"geom",name="cleaner_lower_deck",type="box",pos=vec((.84,0,deck_z-.025)),
                          size=".44 .64 .025",rgba=".21 .23 .25 1",friction=".9 .007 .0007")
            ET.SubElement(world,"geom",name=CLEANER_HANDOFF_PAD,type="box",
                          pos=vec((*CLEANER_HANDOFF,FLOOR+.023)),size=".022 .020 .023",
                          rgba=".16 .45 .39 1",friction="1.1 .010 .001")
            basket = fixture.find("body[@name='uc_basket']")
            ET.SubElement(basket, "geom", name="cleaner_sample_insert", type="box", pos=".095 -.072 .264",
                          size=".029 .018 .002", mass=".026", rgba=".54 .59 .61 1", friction="1 .007 .0003")
            for side in (-1,1):
                ET.SubElement(basket,"geom",name=f"cleaner_sample_insert_leg_{side}",type="box",
                              pos=vec((.095+side*.020,-.072,.217)),size=".003 .015 .047",
                              mass=".009",rgba=".54 .59 .61 1")
            for geom in world.iter("geom"):
                if geom.get("name", "").startswith("pad_gripper_r_support_link"):
                    geom.set("priority","2")
                    geom.set("condim","6")
                    geom.set("friction","2.4 .035 .002")
            dial = fixture.find("body[@name='uc_cap_right']")
            turn = dial.find("joint[@name='uc_turn_right']")
            turn.set("damping", ".009")
            turn.set("frictionloss", ".0026")
            turn.set("armature", ".000035")
            ET.SubElement(dial,"geom",name="cleaner_timer_lever",type="box",pos="0 -.013 .022",
                          size=".005 .004 .022",mass=".002",rgba=".82 .52 .15 1")
            ET.SubElement(dial,"geom",name="cleaner_timer_lever_tip",type="box",pos="0 -.014 .041",
                          size=".007 .004 .006",mass=".002",rgba=".82 .52 .15 1",friction="1.2 .005 .0002")
        if goal == "xs205_weigh":
            fit_gripper_extensions(root, assets / "scene-v2" / "scene.xml")
            door = fixture.find("body[@name='balance_right_door']")
            # A visible slip-on lab handle keeps the G2 pads above the table
            # while retaining the original passive slide rail.
            ET.SubElement(door,"geom",name="xs205_gripper_handle",type="box",pos=".057 -.068 .105",
                          size=".018 .012 .012",mass=".006",rgba=".84 .55 .17 1",friction="1.2 .01 .0001")
            ET.SubElement(door,"geom",name="xs205_handle_bracket",type="box",pos=".023 -.068 .105",
                          size=".021 .008 .007",mass=".004",rgba=".84 .55 .17 1")
        block = world.find("body[@name='uc_block']")
        for child in list(world.findall("body")):
            if child.get("name") in ("uc_pin", "uc_spool"):
                world.remove(child)
        role = "cleaning_part" if goal == "ultrasonic_clean" else "weighing_part"
        block.set("name", role)
        block.find("freejoint").set("name", role + "_free")
        block.find("site[@name='uc_block_grasp']").set("name", role + "_grasp")
        place(block, (.49, -.197 if goal == "ultrasonic_clean" else -.26), FLOOR+.011, Rotation.identity())
    else:
        pipette = world.find("body[@name='pipette']")
        pipette.find("freejoint").set("name", "pipette_free")
        place(pipette, (.46, -.38), FLOOR+.016, Rotation.from_euler("x", -90, degrees=True))
        detached_tip(pipette, world)
        plunger_body = pipette.find("body[@name='pipette_plunger']")
        plunger = plunger_body.find("joint")
        plunger.set("stiffness", "105")
        plunger.set("springref", "0")
        # Clip-on lab extension reaches away from the wrist holding the tool.
        ET.SubElement(plunger_body,"geom",name="pipette_plunger_tab",type="box",pos="-.032 0 .0145",size=".035 .009 .0025",
                      mass=".002",rgba=".16 .39 .68 1",friction="1 .006 .0002")
        ET.SubElement(plunger_body,"site",name="pipette_plunger_tab_site",pos="-.058 0 .017",size=".001",rgba="0 0 0 0")
        cup(world, "water_source", (.57, -.165), True)
        cup(world, "transfer_target", (.55, -.077), False)
    return provenance


def copy_inputs(source, output):
    instruments = (source / "src/battery_lab/assets/instruments").resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(filename for names in INPUTS.values() for filename in names):
        path = instruments / name
        files = [Path(name), *(Path(node.attrib["file"]) for node in ET.parse(path).getroot().iter() if "file" in node.attrib)]
        for file in files:
            target = output / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(instruments / file, target)
    shutil.copy2(source / "NOTICE.md", output / "NOTICE.md")
    for file in ("__init__.py", "controller.py", "device.py"):
        target = output / "cleaner"
        target.mkdir(exist_ok=True)
        shutil.copy2(source / "src/battery_lab/cleaner" / file, target / file)
    shutil.copy2(source / "src/battery_lab/balance.py", output / "balance.py")
    from advanced_lab_scene import copy_advanced_assets

    copy_advanced_assets(source,output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    copy_inputs(args.source, args.output)
