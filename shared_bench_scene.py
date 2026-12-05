"""Assemble one physical workbench from the five calibrated G2 workcells."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from advanced_lab_scene import CENTRIFUGE_DECK, PRESS_DECK, box, load_xml
from lab_scene import FLOOR, build_lab_scene, section, vec
from mujoco_runner import add_camera, dump
from shared_bench_plan import GOALS


# Docks share the operator edge of the stock 2.80 m workbench.
STATIONS = {
    "ultrasonic_clean": 0.105,
    "xs205_weigh": 1.16,
    "pipette_transfer": -0.205,
    "centrifuge_tube": -1.018,
    "assemble_crimp_cell": 0.79,
}
STOCK_MOUNT_HEIGHTS = {
    "uc_station": FLOOR - .075,
    "z32hk": CENTRIFUGE_DECK,
    "press": PRESS_DECK,
}


def robot_only(path):
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str((path.parent / "meshes").resolve()))
    world = root.find("worldbody")
    for node in list(world):
        if node.get("name") not in {"base_link", "floor", "tabletop"}:
            world.remove(node)
    return root


def add_station_coordinates(template, goal, tabletop):
    for child in template.find("worldbody"):
        name = child.get("name")
        if name in {"base_link", "floor", "tabletop", "instrument_lower_deck", "cleaner_lower_deck"}:
            continue
        pos = np.fromstring(child.get("pos", "0 0 0"), sep=" ")
        x = .018 if name in {"pipette", "z32hk"} else 0.
        child.set("pos", vec(pos + [x, STATIONS[goal], tabletop - STOCK_MOUNT_HEIGHTS.get(name, FLOOR)]))
        yield child


def add_unique(root, tag, source):
    if source is None:
        return
    target = section(root, tag)
    for node in source:
        if any(ET.tostring(node) == ET.tostring(old) for old in target if old.tag == node.tag):
            continue
        key = node.get("name", node.get("class"))
        if key and any(old.tag == node.tag and key == old.get("name", old.get("class")) for old in target):
            raise ValueError(f"Conflicting {tag} definition {key}")
        target.append(deepcopy(node))


def add_table(root, stock_path):
    stock = load_xml(stock_path)
    stock_world = stock.find("worldbody")
    world = root.find("worldbody")
    for node in stock.find("asset").findall("material"):
        root.find("asset").append(node)
    root.find("asset/material[@name='backdrop']").set("rgba", ".94 .94 .94 1")
    floor = world.find("geom[@name='floor']")
    floor.set("material", "backdrop")
    floor.attrib.pop("rgba", None)
    floor.set("size", "0 0 .04")
    ET.SubElement(root.find("asset"), "texture", name="white_studio", type="skybox",
                  builtin="gradient", rgb1=".94 .94 .94", rgb2="1 1 1", width="128", height="128")
    world.extend(stock_world.findall("light"))
    table = stock_world.find("body[@name='photo_table']")
    surface = table.find("geom[@name='table_surface']")
    center = np.fromstring(surface.attrib["pos"], sep=" ")
    half_size = np.fromstring(surface.attrib["size"], sep=" ")
    tabletop = float(center[2] + half_size[2])
    table.attrib.update(pos=vec((.40+half_size[1], 0., 0.)), quat=".7071067812 0 0 -.7071067812")
    world.append(table)
    attachments = [n for n in stock_world.findall("frame") if
                   n.find("attach") is not None and n.find("attach").get("model", "").startswith("reagent_bottle_")]
    for index, node in enumerate(attachments):
        ref = node.find("attach").attrib["model"]
        asset = stock.find(f"asset/model[@name='{ref}']")
        asset.set("file", str((stock_path.parent / asset.attrib["file"]).resolve()))
        root.find("asset").append(asset)
        node.set("pos", vec((1.37, -1.19 + index*.215, tabletop-.88)))
        world.append(node)
    return tabletop, 2 * half_size


def arm_tools(root, templates):
    world = root.find("worldbody")
    scale_world = templates["xs205_weigh"].find("worldbody")
    press_world = templates["assemble_crimp_cell"].find("worldbody")
    for index in (1, 2):
        name = f"gripper_r_support_link{index}"
        where = world.find(f".//body[@name='{name}']")
        extension = deepcopy(scale_world.find(f".//geom[@name='lab_extension_{index}']"))
        endpoint = np.fromstring(extension.attrib["fromto"], sep=" ").reshape(2, 3)
        axis = endpoint[1] - endpoint[0]
        axis /= np.linalg.norm(axis)
        joint = "balance_extension_" + str(index)
        sleeve = ET.SubElement(where, "body", name=f"{name}_extension")
        ET.SubElement(sleeve, "joint", name=joint, type="slide", axis=vec(axis), range="-.069 0",
                      damping="2", armature=".0004")
        extension.set("mass", ".003")
        sleeve.append(extension)
        # Only the sliding rod and its mating linkage share space inside the telescopic guide.
        for linkage in ("inner", "outer"):
            ET.SubElement(root.find("contact"), "exclude", body1=sleeve.attrib["name"],
                          body2=f"gripper_r_{linkage}_link{index}")
        ET.SubElement(root.find("actuator"), "position", name=joint, joint=joint,
                      kp="650", kv="5", ctrlrange="-.069 0", forcerange="-30 30")
    for parent in press_world.iter("body"):
        tool = parent.find("body[@name='gripper_r_support_link_suction']")
        if tool is None:
            continue
        tool = deepcopy(tool)
        tool.insert(0, ET.Element("joint", name="press_tool_slide", type="slide", axis="0 0 1",
                                  range="-.078 0", damping="4", armature=".012"))
        world.find(f".//body[@name='{parent.attrib['name']}']").append(tool)
        ET.SubElement(root.find("actuator"), "position", name="press_tool_slide", joint="press_tool_slide",
                      kp="7800", kv="34", ctrlrange="-.078 0", forcerange="-90 90")
        break


def support_pipette(template):
    world = template.find("worldbody")
    holder = world.find("body[@name='pipette']")
    box(holder, "pipette_dock_flange", (0., -.008, .0875), (.039, .014, .0025),
        ".30 .41 .46 1", priority="2", friction="1.3 .015 .001")
    box(holder, "pipette_grip_clip", (0., -.003, .146), (.0195, .0105, .023),
        ".21 .26 .31 1", priority="2", condim="6", friction="1.55 .022 .001")
    # Polymer collar compliance avoids the rigid socket wedging while the
    # stock conic tip and shaft retain their mating dimensions.
    for segment in world.find("body[@name='pipette_tip']").findall("geom"):
        if segment.get("name", "").startswith("tip_socket_"):
            segment.attrib.update(priority="2", solref=".014 1", solimp=".90 .985 .001",
                                  friction="1.7 .008 .00025")
    rack = world.find("body[@name='tip_rack']")
    for rail in rack.findall("geom"):
        if not rail.get("name", "").startswith("tip_rack_"):
            continue
        position = np.fromstring(rail.attrib["pos"], sep=" ")
        # The rack supports the tip collar. Leave a sliding fit at the stem
        # so the fitted tip can lift without pulling against a second clamp.
        position[:2] *= .0083/.0075
        rail.set("pos", vec(position))
    color = ".24 .36 .40 1"
    for name, tip_height in (("water_source", .041), ("transfer_target", .076)):
        cup = world.find(f"body[@name='{name}']")
        cup.find(f"site[@name='{name}_port']").set("pos", vec((0., 0., tip_height)))
        dock = ET.SubElement(world, "body", name=f"{name}_dock", pos=cup.attrib["pos"])
        top = tip_height+.042+.085
        for sign in (-1, 1):
            box(dock, f"{name}_fork_{sign}", (.022, sign*.03, top-.003),
                (.038, .0075, .003), color, friction="1.4 .025 .001",
                solref=".020 1", solimp=".88 .98 .001")
        box(dock, name+"_dock_post", (.057, 0., (top-.006)/2),
            (.008, .015, (top-.006)/2), color)
    world.find(".//geom[@name='water_source_liquid']").set("pos", "0 0 .047")


def camera(parent, name, eye, target, fovy):
    eye = np.asarray(eye)
    backward = eye - target
    backward /= np.linalg.norm(backward)
    right = np.cross([0, 0, 1], backward)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    add_camera(parent, name, eye, (*right, *np.cross(backward, right)), fovy)


def add_cameras(root):
    world = root.find("worldbody")
    camera(world, "overview", (-2.75, -1.12, 2.60), (.68, 0., .74), 37)
    camera(world, "overhead", (.53, 0., 3.53), (.53, 0., .74), 41)
    for goal, y in STATIONS.items():
        camera(world, "workcell_" + goal, (-1.05, y-.36, 1.85), (.60, y-.10, 1.02), 37)
    for side, name in (("l", "left_wrist"), ("r", "right_wrist")):
        hand = next(n for n in world.iter("body") if n.find(f"site[@name='tcp_{side}']") is not None)
        camera(hand, name, (-.046, .013, -.022), (0., 0., .09), 72)


def build_scene(project, plans, output):
    output.mkdir(parents=True, exist_ok=True)
    robot = project / "assets/scene-v2/scene.xml"
    stock = Path(os.environ.get("GENIE_BATTERY_LAB_SOURCE", str(project / "source-battery-lab")))
    source = next((path for path in (stock / "src/battery_lab/assets/asset_table.xml",
                                    stock / "assets/asset_table.xml") if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"Set GENIE_BATTERY_LAB_SOURCE to the battery-lab-mujoco checkout. No asset_table.xml under {stock}.")
    root = robot_only(robot)
    root.set("model", "G2 on one shared battery laboratory table")
    root.find("option").set("timestep", ".0005")
    root.find("visual/global").attrib.update(offwidth="1600", offheight="1000")
    ET.SubElement(root.find("visual"), "rgba", haze=".94 .94 .94 1")
    world = root.find("worldbody")
    world.remove(world.find("geom[@name='tabletop']"))
    base = world.find("body[@name='base_link']")
    base.set("pos", vec((0., STATIONS[GOALS[0]], .04)))
    sources, templates = {}, {}
    tabletop, table_size = add_table(root, source)
    for plan in plans:
        goal = plan["goal"]
        template = robot_only(robot)
        temp_work = output / goal
        temp_work.mkdir(exist_ok=True)
        sources[goal] = build_lab_scene(template, project/"assets", goal, directory=temp_work, task_plan=plan)
        if goal == "xs205_weigh":
            template.find(".//body[@name='weighing_part']/geom[@name='uc_block_core']").set("name", "xs205_sample_core")
        if goal == "ultrasonic_clean":
            workpiece = template.find(".//geom[@name='uc_block_core']")
            workpiece.attrib.update(priority="2", condim="6", friction="2.4 .035 .002")
            # Keep the gripper above the stock tabletop while turning the dial.
            # Both geoms are attached to the existing moving dial, including its press joint.
            lever = template.find(".//geom[@name='cleaner_timer_lever']")
            tip = template.find(".//geom[@name='cleaner_timer_lever_tip']")
            lever.set("pos", vec(np.fromstring(lever.attrib["pos"], sep=" ") + [0.,0.,.0125]))
            lever.set("size", vec(np.fromstring(lever.attrib["size"], sep=" ") + [0.,0.,.0125]))
            tip.set("pos", vec(np.fromstring(tip.attrib["pos"], sep=" ") + [0.,0.,.025]))
        if goal == "pipette_transfer":
            support_pipette(template)
        if goal == "centrifuge_tube":
            # Smooth rotor sleeves retain the existing bore and seating surfaces.
            for geom in template.iter("geom"):
                if "_wall_" in geom.get("name", "") and geom.get("name", "").startswith("z32_well_"):
                    geom.attrib.update(priority="2", friction=".22 .002 .0001")
        for tag in ("asset", "default", "contact", "actuator", "sensor"):
            if tag == "sensor" and goal not in {"assemble_crimp_cell", "centrifuge_tube"}:
                continue
            add_unique(root, tag, template.find(tag))
        world.extend(add_station_coordinates(template, goal, tabletop))
        templates[goal] = template
    # The stock robot had a particle sensor on the XPR204E, which is absent here.
    sensor = root.find("sensor")
    if sensor is not None:
        for node in list(sensor):
            if node.get("name") != "press_contact":
                sensor.remove(node)
    arm_tools(root, templates)
    add_cameras(root)
    ET.indent(root)
    scene = output / "scene.xml"
    ET.ElementTree(root).write(scene, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(scene))
    info = {"scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "table_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "station_y_m": STATIONS, "table_length_m": float(table_size[0]),
            "table_depth_m": float(table_size[1]), "table_thickness_m": float(table_size[2]),
            "table_surface_m": tabletop, "fixture_inputs": sources,
            "nq": model.nq, "nv": model.nv, "nu": model.nu, "geoms": model.ngeom}
    dump(output/"scene-admission.json", info)
    return scene


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build_scene(Path(__file__).resolve().parent, json.loads(args.plan.read_text(encoding="utf-8")), args.output))
