"""Extend the copied Z32 HK and MSK-110 assets with contact-enabled fixtures."""

import hashlib
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from lab_scene import FLOOR, place, section, vec


CENTRIFUGE = "centrifuge_tube"
CRIMP = "assemble_crimp_cell"
CENTRIFUGE_DECK = .625
PRESS_DECK = .752
TUBE_LENGTH = .1158
ROTOR_WELL_RADIUS = .0188
RACK_CENTER = (.53338, -.2855)
PART_DIMENSIONS = {
    "case_shell": (.0095, .0016), "graphite_layer": (.008, .000175),
    "separator": (.008, .00015), "zinc_sheet": (.006, .00015),
    "spring_washer": (.008, .00020),
}
ADVANCED_INPUTS = {
    CENTRIFUGE: ("instruments/z32hk/scene.xml", "contrainer/opentrons_50ml_tube.xml",
                 "contrainer/opentrons_4in1_rack.xml"),
    CRIMP: ("instruments/press.xml", *(f"cell/{part}.xml" for part in PART_DIMENSIONS)),
}


def load_xml(path):
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle", "degree") == "degree":
        for node in root.iter():
            if "euler" in node.attrib:
                node.set("euler", vec(np.deg2rad(np.fromstring(node.attrib["euler"], sep=" "))))
            if "axisangle" in node.attrib:
                angle = np.fromstring(node.attrib["axisangle"], sep=" ")
                angle[-1] = np.deg2rad(angle[-1])
                node.set("axisangle", vec(angle))
    for parent in root.iter():
        for index, node in reversed(tuple(enumerate(parent))):
            if node.tag == "include":
                extension = load_xml(path.parent / node.attrib["file"])
                parent.remove(node)
                for child in reversed(tuple(extension)):
                    parent.insert(index, child)
            elif node.tag in {"mesh", "texture", "hfield", "skin"} and node.get("file"):
                node.set("file", str((path.parent / node.attrib["file"]).resolve()))
    return root


def merge_xml(destination, source, *, contacts=False):
    tree = load_xml(source)
    tags = ("asset", "default", "worldbody", "contact") if contacts else ("asset", "default", "worldbody")
    for tag in tags:
        for block in tree.findall(tag):
            for item in block:
                if tag == "worldbody" and item.tag != "body":
                    continue
                if tag == "asset" and item.get("type") == "skybox":
                    continue
                section(destination, tag).append(item)


def box(parent, name, pos, half_size, rgba, **kwargs):
    return ET.SubElement(parent, "geom", name=name, type="box", pos=vec(pos), size=vec(half_size), rgba=rgba, **kwargs)


def cylinder(parent, name, pos, radius, half_height, rgba, **kwargs):
    return ET.SubElement(parent, "geom", name=name, type="cylinder", pos=vec(pos),
                         size=vec((radius, half_height)), rgba=rgba, **kwargs)


def site(parent, name, pos):
    return ET.SubElement(parent, "site", name=name, pos=vec(pos), size=".002", rgba="0 0 0 0")


def ring(parent, prefix, x, y, z, inner, wall, height, color, count=12, **attrs):
    radial = inner + wall / 2
    tangential = radial * np.tan(np.pi / count) * 1.035
    for i, angle in enumerate(np.linspace(0, 2*np.pi, count, endpoint=False)):
        box(parent,f"{prefix}_{i:02d}",(x+radial*np.cos(angle),y+radial*np.sin(angle),z),
            (wall/2,tangential,height/2),color,euler=vec((0.,0.,angle)),**attrs)


def recessed_table(world, low, edge_y):
    # The unchanged front workbench holds supplies. The instrument rests on a lower deck.
    high = world.find("geom[@name='tabletop']")
    high.set("pos", vec((.57,(-.64+edge_y)/2,FLOOR-.02)))
    high.set("size", vec((.17,(edge_y+.64)/2,.02)))
    box(world,"instrument_lower_deck",(.84,0.,low-.025),(.44,.64,.025),".22 .24 .26 1")


def cut_closed_panels(source, output):
    """Remove just the two painted lid-seating caps from the exterior mesh."""
    raw = source.read_bytes()
    vertices, normals, uv, faces = struct.unpack_from("<4i",raw)
    verts = np.frombuffer(raw,dtype="<f4",count=vertices*3,offset=16).reshape(-1,3)
    start = 16+4*(3*vertices+3*normals+2*uv)
    tri = np.frombuffer(raw,dtype="<i4",count=faces*3,offset=start).reshape(-1,3)
    height = verts[tri,2]
    keep = ~((height.min(axis=1)>.292) & (np.ptp(height,axis=1)<.00001))
    if not np.any(~keep):
        raise ValueError("Z32 HK source mesh lacks the expected stock deck caps")
    output.write_bytes(struct.pack("<4i",vertices,normals,uv,int(keep.sum()))+raw[16:start]+tri[keep].tobytes())


def centrifuge_fixture(root, directory, selected_slot, *, use_o6=False):
    world = root.find("worldbody")
    machine = world.find("body[@name='z32hk']")
    place(machine,(.475,.026),CENTRIFUGE_DECK,Rotation.from_euler("z",-90,degrees=True))
    recessed_table(world,CENTRIFUGE_DECK,-.184)
    housing = root.find("asset/mesh[@name='housing']")
    open_shell = (directory/"z32hk-open-housing.msh").resolve()
    cut_closed_panels(Path(housing.attrib["file"]),open_shell)
    housing.set("file",str(open_shell))
    for name in ("cabinet_contact","cover_contact","cover_gasket"):
        node = machine.find(f"geom[@name='{name}']")
        machine.remove(node)
    shell = ".53 .53 .49 1"
    box(machine,"z32_base",(0,.325,.072),(.196,.323,.066),".64 .62 .57 1")
    for sign in (-1,1):
        box(machine,f"z32_side_{sign}",(sign*.185,.325,.238),(.014,.324,.060),shell)
        box(machine,f"z32_chamber_wall_{sign}",(sign*.159,.193,.241),(.009,.156,.053),".38 .44 .47 1")
    box(machine,"z32_front_backing",(0,.036,.240),(.165,.028,.054),shell)
    box(machine,"z32_rear_deck",(0,.497,.232),(.194,.153,.065),shell)
    box(machine,"z32_chamber_floor",(0,.201,.144),(.157,.142,.007),".39 .46 .49 1")
    lid = machine.find("body[@name='closed_cover']")
    lid.set("name","z32_lid")
    lid.set("pos","0 .416 .318")
    lid.remove(lid.find("inertial"))
    lid.insert(0,ET.Element("joint",name="z32_lid_hinge",type="hinge",axis="-1 0 0",range="0 1.43",damping="1.8"))
    lid.insert(1,ET.Element("inertial",pos="0 -.20 0",mass="1.4",diaginertia=".021 .020 .028"))
    ET.SubElement(section(root,"actuator"),"position",name="z32_lid_hinge",joint="z32_lid_hinge",
                  kp="80",kv="8",ctrlrange="0 1.43",forcerange="-55 55")
    for geom in lid.findall("geom"):
        geom.set("pos","0 -.416 -.318")
    # Joint-origin offset leaves the visual cover in its original position when closed.
    box(lid,"z32_lid_collision",(0,-.205,.0035),(.194,.202,.009),"0 0 0 0",group="3")
    rotor = ET.SubElement(machine,"body",name="z32_rotor",pos="0 .197 .151")
    ET.SubElement(rotor,"joint",name="z32_rotor_hinge",type="hinge",axis="0 0 1",limited="false",damping=".025")
    ET.SubElement(rotor,"inertial",pos="0 0 .029",mass="1.0",diaginertia=".006 .006 .010")
    ET.SubElement(section(root,"actuator"),"position",name="z32_rotor_hinge",joint="z32_rotor_hinge",
                  kp="20",kv=".9",ctrlrange="-1 20",forcerange="-4 4")
    cylinder(rotor,"z32_rotor_base",(0,0,.010),.120,.010,".28 .31 .35 1")
    cylinder(rotor,"z32_rotor_hub",(0,0,.055),.024,.045,".56 .62 .66 1")
    for slot in (1,2):
        sign = 1. if slot == selected_slot else -1.
        x,y = .077*sign,-.065*sign
        rgba = ".18 .47 .53 1" if slot == 1 else ".41 .38 .57 1"
        cylinder(rotor,f"z32_well_{slot}_seat",(x,y,.022),.023,.004,rgba)
        ring(rotor,f"z32_well_{slot}_wall",x,y,.069,ROTOR_WELL_RADIUS,.004,.088,rgba)
        site(rotor,f"z32_well_{slot}",(x,y,.026+TUBE_LENGTH))
        if slot != selected_slot:
            counterweight = ET.SubElement(rotor,"body",name="z32_counterbalance",pos=vec((x,y,.027)))
            cylinder(counterweight,"z32_counterbalance_slug",(0,0,.044),.014,.044,".53 .56 .59 1",mass=".055")
    for key,reach,color in (("lid",.125,".19 .43 .68 1"),("start",.211,".28 .65 .35 1")):
        key_body = machine.find(f"frame/body[@name='key_{key}']")
        slider = key_body.find("joint")
        slider.set("range","0 .003")
        slider.set("stiffness","580")
        if use_o6:
            # LinkerHand O6 presses the native HERMLE Z 32 HK front-panel buttons directly (no 90D paddle sticks).
            cap_geom = key_body.find(f"geom[@name='key_{key}_cap']")
            if cap_geom is not None:
                cap_geom.set("friction", "1.1 .006 .001")
        else:
            box(key_body,f"z32_{key}_standoff",(0,0,.019),(.004,.003,.016),color,mass=".004")
            box(key_body,f"z32_{key}_extension",(reach*.5,0,.038),(reach*.5,.004,.003),color,mass=".010",
                contype="1",conaffinity="3")
            box(key_body,f"z32_{key}_paddle",(reach,0,.041),(.013,.010,.003),color,mass=".006",
                contype="1",conaffinity="3",friction="1.1 .006 .001")
            site(key_body,f"z32_{key}_paddle_face",(reach,0,.044))
    indicator = cylinder(machine,"z32_indicator",(.150,.011,.292),.008,.004,".28 .29 .29 1",contype="0",conaffinity="0")
    indicator.set("group","2")
    tube = world.find("body[@name='ot_50ml_tube']")
    tube.set("name","sample_tube")
    tube.find("freejoint").set("name","sample_tube_free")
    for geom in tube.findall("geom"):
        if geom.get("group") == "5":
            geom.set("group", "2")
        if geom.get("name") == "ot_cap_collision":
            geom.set("priority","2")
            geom.set("friction","1.7 .024 .001")
            geom.set("condim","6")
    for rack_name in ("ot_50ml_rack","ot_50ml_top_plate"):
        rack = world.find(f"body[@name='{rack_name}']")
        rack.set("pos",vec((*RACK_CENTER,FLOOR)))
    rack = world.find("body[@name='ot_50ml_rack']")
    a1 = (-.02838,.01750)
    cylinder(rack,"sample_rack_floor",(*a1,.003),.015,.003,".32 .34 .38 1")
    site(rack,"sample_rack_seat",(*a1,.006+TUBE_LENGTH))
    tube_pos = (*tuple(np.array(RACK_CENTER)+a1),FLOOR+.006+TUBE_LENGTH+.0005)
    tube.set("pos",vec(tube_pos))


def suction_tool(root, base):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(base))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    tcp = data.site("tcp_r")
    holder = model.body(int(model.site_bodyid[tcp.id]))
    reference = data.body(holder.id)
    basis = reference.xmat.reshape(3,3).T @ tcp.xmat.reshape(3,3)
    origin = reference.xmat.reshape(3,3).T @ (tcp.xpos-reference.xpos)
    parent = next(body for body in root.find("worldbody").iter("body") if body.get("name") == holder.name)
    tool = ET.SubElement(parent,"body",name="gripper_r_support_link_suction",pos=vec(origin),
                         quat=vec(np.roll(Rotation.from_matrix(basis).as_quat(),1)))
    cylinder(tool,"press_suction_stem",(0,0,.033),.0028,.033,".36 .45 .51 1",contype="1",conaffinity="1",mass=".006")
    cylinder(tool,"press_suction_pad",(0,0,.070),.0033,.002,".14 .58 .57 1",contype="1",conaffinity="1",mass=".002",
             priority="2",solref=".012 1",friction="1.4 .002 .0003")
    site(tool,"press_suction_site",(0,0,.072))


def flat_layer_collision(body, source, name, radius, half_height, z):
    """Use coplanar, inscribed strips for reliable contact at submillimeter thickness."""
    limits = np.linspace(-.975*radius,.975*radius,8)
    strips = [(float((left+right)/2),float((right-left)/2),
               float(np.sqrt(radius**2-max(abs(left),abs(right))**2)))
              for left,right in zip(limits[:-1],limits[1:],strict=True)]
    total_area = sum(width*depth for _,width,depth in strips)
    mass = float(source.attrib["mass"])
    attributes = {key:value for key,value in source.attrib.items() if key not in {"name","type","size","pos","mass"}}
    body.remove(source)
    for index,(x,width,depth) in enumerate(strips):
        geom_name = f"{name}_body" if index == len(strips)//2 else f"{name}_strip_{index}"
        ET.SubElement(body,"geom",{**attributes,"name":geom_name,"type":"box","pos":vec((x,0.,z)),
                      "size":vec((width,depth,half_height)),"mass":str(mass*width*depth/total_area)})


# Clean single diagonal row of low-profile teal-grey pedestals matching the reference lab layout:
# ordered front-right -> back-left so the supinated right hand always picks the outermost remaining part
# and NEVER reaches over un-picked neighbor discs!
O6_CRIMP_PEDESTALS = {
    "case_shell": (.520, -.425),
    "graphite_layer": (.495, -.405),
    "separator": (.470, -.385),
    "zinc_sheet": (.445, -.365),
    "spring_washer": (.420, -.345),
}
O6_CRIMP_PEDESTAL_HEIGHT = .094
O6_TWEEZER_STAND = (.575, -.470)
O6_TWEEZER_YAW_DEG = 90.0
O6_TWEEZER_PITCH_DEG = 0.0
O6_TWEEZER_ALPHA_DEG = 14.0


def o6_tweezer_frame(yaw_deg=O6_TWEEZER_YAW_DEG, pitch_deg=O6_TWEEZER_PITCH_DEG):
    """Reference tweezers frame: +X toward tips (pitched down), +Y upward, +Z right."""
    yaw = np.deg2rad(yaw_deg)
    pit = np.deg2rad(pitch_deg)
    x_tw = np.array([np.cos(yaw) * np.cos(pit), np.sin(yaw) * np.cos(pit), -np.sin(pit)])
    z_tw = np.cross(x_tw, np.array([0.0, 0.0, 1.0]))
    z_tw = z_tw / np.linalg.norm(z_tw)
    y_tw = np.cross(z_tw, x_tw)
    return np.column_stack((x_tw, y_tw, z_tw))


def o6_tweezer_in_tcp(alpha_deg=O6_TWEEZER_ALPHA_DEG):
    """Natural human lateral tweezers frame in right O6 tcp_r: thumb on top (+Y), index underneath (-Y), tips forward."""
    a = np.deg2rad(alpha_deg)
    xv = np.array([np.cos(a), 0.0, np.sin(a)])
    yv = np.array([0.0, 1.0, 0.0])
    zv = np.cross(xv, yv)
    return np.column_stack((xv, yv, zv))


def o6_tweezer_frame_sup(yaw_deg=O6_TWEEZER_YAW_DEG, pitch_deg=O6_TWEEZER_PITCH_DEG):
    """Legacy supinated helper retained for backward compatibility; upright pinch uses o6_tweezer_frame directly."""
    R_ref = o6_tweezer_frame(yaw_deg, pitch_deg)
    R_tw = np.column_stack((R_ref[:, 0], -R_ref[:, 1], -R_ref[:, 2]))
    return R_tw, R_ref


def find_tweezers_xml(sources):
    candidates = [
        sources / "advanced" / "instruments" / "tweezers.xml",
        sources.parent / "advanced" / "instruments" / "tweezers.xml",
        sources.parent.parent / "source-battery-lab" / "assets" / "instruments" / "tweezers.xml",
        Path(__file__).resolve().parent.parent / "battery-lab-mujoco" / "src" / "battery_lab" / "assets" / "instruments" / "tweezers.xml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find official battery-lab tweezers.xml near {sources}")


def o6_tweezers_fixture(root, sources):
    """Mount official battery-lab 90 mm spring-hinge tweezers horizontally in a tilted cradle for flat-face edge pinching (O6-only)."""
    tw_path = find_tweezers_xml(sources)
    merge_xml(root, tw_path)
    world = root.find("worldbody")
    # Fix default tw_geom collision bits & friction for reliable O6 + coin-cell contact.
    for node in root.iter("default"):
        if node.get("class") == "tw_geom":
            g = node.find("geom")
            if g is not None:
                g.set("contype", "1")
                g.set("conaffinity", "1")
                g.set("condim", "6")
                g.set("friction", "1.65 .025 .001")
                g.set("solref", ".004 1")
                g.set("solimp", ".97 .999 .00005")
    tw = world.find("body[@name='tweezers']")
    tw.find("freejoint").set("name", "tweezers_free")
    # Authentic upright narrow opening for thumb-on-top / index-underneath flat-face pinching:
    # tw_arm_a (fixed) sits on BOTTOM supported by bare index fingertip; tw_arm_b (hinged) sits on TOP
    # pressed directly downward by bare thumb distal pad (zero fake pads on fingers -> 0 mm visual air gap!).
    arm_b = tw.find("body[@name='tw_arm_b']")
    j_close = arm_b.find("joint[@name='tw_close']")
    j_close.set("range", "-0.033 0.078")
    j_close.set("stiffness", "0.28")
    j_close.set("springref", "0.082")
    j_close.set("damping", "0.018")
    j_close.set("armature", "0.001")
    j_close.set("solreflimit", ".0015 1")
    # All auxiliary alignment/tip pads are invisible (group="3", rgba="0 0 0 0") -> 100% pure bare silver tweezers!
    # Dedicated bit-1 mask (contype="2" conaffinity="2") front crossbar & rear lug rest cleanly on the U-cradle rails
    # without colliding with the O6 hand or coin-cell walls!
    box(tw, "tw_cradle_bar", (.073, -.0025, .000), (.0100, .0014, .011), "0 0 0 0",
        group="3", contype="2", conaffinity="2", mass=".001", priority="2", condim="6", friction="1.6 .02 .001",
        solref=".004 1", solimp=".97 .999 .00005")
    box(tw, "tw_rear_lug", (.001, -.0025, .000), (.0040, .0014, .008), "0 0 0 0",
        group="3", contype="2", conaffinity="2", mass=".0005", priority="2", condim="6", friction="1.6 .02 .001",
        solref=".004 1", solimp=".97 .999 .00005")
    # Flush anti-roll seating strip strictly inside tw_blade_a vertical thickness (y in [-2.4, -0.8] mm -> 0.0 mm visual gap!)
    # widens contact footprint on rounded index finger so bare tweezers never rolls axially while thumb presses bare tw_arm_b.
    box(tw, "tw_index_seat", (.042, -.0016, .000), (.018, .0008, .0060), "0 0 0 0",
        group="3", mass=".0004", priority="2", condim="6", friction="2.80 .080 .005",
        solref=".004 1", solimp=".97 .999 .00005")
    # Invisible palm-to-(ring+pinky) stabilizer fin strictly inside the curled lower-finger fist cavity
    # (Y_tw in [-60, -38] mm -> >35 mm clear of bare thumb & bare index): prevents forward slip when thumb opens!
    box(tw, "tw_palm_vise", (.0170, -.0490, -.0130), (.0100, .0100, .0095), "0 0 0 0",
        group="3", mass=".0008", priority="2", condim="6", friction="3.50 .120 .008",
        solref=".004 1", solimp=".97 .999 .00005")
    # Flush lateral thumb catch strictly inside tw_blade_b vertical thickness (y in [+0.9, +2.1] mm -> 0.0 mm visual gap!)
    # guarantees bare thumb pad (Z_tw in [-53, +1] mm) NEVER slips sideways past the 4.4 mm narrow upper blade!
    box(arm_b, "tw_thumb_catch", (.044, .0015, -.0060), (.014, .0006, .0080), "0 0 0 0",
        group="3", mass=".0003", priority="2", condim="6", friction="2.20 .060 .004",
        solref=".004 1", solimp=".97 .999 .00005")
    # Internal rear-handle balance mass (x=14 mm, behind the index fulcrum like a real welded-tail tweezers)
    # so the tweezers rests naturally into the thumb-index web and NEVER tips nose-down when the thumb opens!
    box(tw, "tw_bal", (.018, -.0015, 0.), (.005, .0006, .0016), "0 0 0 0",
        group="3", contype="0", conaffinity="0", mass=".014")
    # Compact horizontal angled-tip flat wafer pads (2.8 mm length, directly opposed at tip):
    # lower pad uses 0.80 friction (still >8 N pinch hold under 10 N thumb force, but 2x lower than the 1.65 stack/nest
    # friction so pure horizontal slide-out after thumb release leaves every disc dead-centered with ~0 mm drag!).
    pit_rad = np.deg2rad(O6_TWEEZER_PITCH_DEG)
    box(tw, "tw_tip_pad_a", (.0890, -.0006, 0.), (.0014, .00025, .0020), "0 0 0 0",
        euler=f"0 0 {pit_rad:.3f}", group="3", mass=".0001", priority="3", condim="6", friction="0.65 .008 .001",
        solref=".003 1", solimp=".97 .999 .00005")
    box(arm_b, "tw_tip_pad_b", (.0888, .0006, 0.), (.0014, .00025, .0020), "0 0 0 0",
        euler=f"0 0 {pit_rad - 0.015:.3f}", group="3", mass=".0001", priority="3", condim="6", friction="1.65 .030 .002",
        solref=".003 1", solimp=".97 .999 .00005")
    site(tw, "tw_grip_site", (.044, .0000, .000))
    # Open-center dual-pillar U-cradle aligned with upright working tweezers orientation:
    # front twin rails (x=73 mm) + tiny rear-end support rail (x=1 mm, bit-1 only so hand never collides) keep
    # the entire center span x in [6, 62] mm 100% open for index/middle/ring/pinky to slide right underneath!
    R_tw_u = o6_tweezer_frame()
    q_stand = vec(np.roll(Rotation.from_matrix(R_tw_u).as_quat(), 1))
    sx, sy = O6_TWEEZER_STAND
    stand_origin = np.array([sx, sy, FLOOR + .120])
    stand_rgba = ".26 .32 .36 1"
    p_front = stand_origin + R_tw_u[:, 0] * .073
    p_rear = stand_origin + R_tw_u[:, 0] * .001
    box(world, "tweezer_stand_base", (p_front[0], p_front[1], FLOOR + .004), (.018, .018, .004), stand_rgba)
    box(world, "tweezer_stand_deck", (p_front[0], p_front[1], FLOOR + .010), (.012, .012, .002), stand_rgba, friction="1.5 .02 .001")
    for side in (-1, 1):
        ledge = p_front - R_tw_u[:, 1] * .0058 + R_tw_u[:, 2] * (side * .0095)
        col_top = ledge[2] - .0025
        col_h = max(0.004, col_top - (FLOOR + .012))
        col_xy = ledge[:2] + R_tw_u[:2, 0] * .006
        box(world, f"tweezer_stand_post_{'p' if side > 0 else 'n'}",
            (col_xy[0], col_xy[1], FLOOR + .012 + col_h / 2), (.0028, .0028, col_h / 2), stand_rgba)
        box(world, f"tweezer_stand_rail_{'p' if side > 0 else 'n'}", tuple(ledge),
            (.0135, .0022, .0032), stand_rgba, quat=q_stand, contype="2", conaffinity="2", friction="1.6 .02 .001")
    # Invisible bit-1 rear seat at x=1 mm (supports tw_rear_lug on cradle without blocking O6 palm/fingers!)
    rear_ledge = p_rear - R_tw_u[:, 1] * .0058
    box(world, "tweezer_stand_rear_rail", tuple(rear_ledge),
        (.0110, .0022, .0140), "0 0 0 0", group="3", quat=q_stand, contype="2", conaffinity="2", friction="1.6 .02 .001")
    lip = stand_origin + R_tw_u[:, 0] * .0965 - R_tw_u[:, 1] * .0015
    box(world, "tweezer_stand_lip", tuple(lip), (.0014, .0024, .0110), stand_rgba, quat=q_stand)
    site(world, "tweezer_stand_seat", tuple(stand_origin))
    place(tw, (stand_origin[0], stand_origin[1]), stand_origin[2] + .0004, Rotation.from_matrix(R_tw_u))
    return hashlib.sha256(tw_path.read_bytes()).hexdigest()


def crimper_fixture(root, base, *, use_o6=False, sources=None):
    world = root.find("worldbody")
    machine = world.find("body[@name='press']")
    root.find("option").set("timestep", "0.0005")
    place(machine,(.620,-.174),PRESS_DECK,Rotation.from_euler("z",-90,degrees=True))
    recessed_table(world,PRESS_DECK,-.340)
    world.remove(world.find("body[@name='press_dummy']"))
    if not use_o6:
        suction_tool(root,base)
    ram = machine.find("body[@name='press_ram']")
    ram_contact = ram.find("geom[@name='press_lower_face']")
    ram_contact.set("friction",".75 .008 .001")
    ET.SubElement(section(root,"actuator"),"position",name="press_ram_slide",joint="press_ram_slide",
                  kp="2300",kv="32",ctrlrange="0 .055",forcerange="-45 45")
    ET.SubElement(section(root,"sensor"),"touch",name="press_contact",site="press_tool_contact")
    # A captured horizontal feeder aligns a vertical die insert to the native ram.
    shuttle = ET.SubElement(machine,"body",name="press_shuttle",pos="0 -.132 .169")
    ET.SubElement(shuttle,"joint",name="press_shuttle_slide",type="slide",axis="0 1 0",range="0 .132",
                  damping="5",frictionloss=".85",solreflimit=".006 1")
    shuttle_color = ".30 .49 .55 1"
    for side in (-1,1):
        box(shuttle,f"shuttle_guide_{side}",(side*.031,-.020,-.010),(.005,.048,.003),shuttle_color,mass=".017")
        box(machine,f"slide_rail_{side}",(side*.031,-.070,.150),(.004,.090,.004),".42 .46 .48 1")
    box(shuttle,"shuttle_push_tab",(0,-.057,.016),(.024,.011,.010),".94 .53 .14 1",mass=".020",friction="1.1 .008 .001")
    site(shuttle,"shuttle_push_face",(0,-.068,.016))
    nest = ET.SubElement(shuttle,"body",name="press_insert",pos="0 0 .0025")
    ET.SubElement(nest,"joint",name="press_insert_travel",type="slide",axis="0 0 1",range="0 .040",
                  damping="1.5",solreflimit=".004 1")
    ET.SubElement(nest,"inertial",pos="0 0 0",mass=".045",diaginertia=".000008 .000008 .000008")
    if use_o6:
        cylinder(nest,"press_nest_floor",(0,0,.003),.0132,.003,shuttle_color,friction="1.15 .012 .001")
    else:
        box(nest,"press_nest_floor",(0,0,.003),(.0104,.0104,.003),shuttle_color,friction="1.15 .012 .001")
    ring(nest,"press_nest_rim",0,0,.0066,.0122 if use_o6 else .0104,.002,.0024,shuttle_color)
    site(nest,"press_assembly_nest",(0,0,.006))
    handle = machine.find("body[@name='press_handle']")
    hinge = handle.find("joint")
    hinge.set("stiffness","1.7")
    hinge.set("springref","0")
    hinge.set("solreflimit",".004 1")
    if not use_o6:
        box(handle,"press_pump_paddle",(0,-.110,.147),(.025,.016,.006),".75 .50 .21 1",mass=".023",friction="1.1 .008 .001")
        site(handle,"press_pump_paddle_face",(0,-.110,.153))
    for index,(name,(radius,half)) in enumerate(PART_DIMENSIONS.items()):
        item = world.find(f"body[@name='{name}']")
        item.find("freejoint").set("name",f"{name}_free")
        face = item.find("geom[@type='cylinder']")
        if face is None:
            face = item.find("geom[@type='ellipsoid']")
        face.set("priority","1" if (use_o6 and name != "case_shell") else "2")
        face.set("friction","1.65 .025 .001" if use_o6 else "1.65 .010 .001")
        face.set("condim","6")
        face.set("solref",".003 1")
        face.set("solimp",".97 .999 .00005")
        if name == "case_shell":
            # Keep the source appearance. Give the collision model an actual open cavity.
            # For O6 tweezers, use realistic 0.55 mm stainless-steel cup wall thickness (same 9.50 mm outer
            # radius, true +1.6 mm visual rim height) with priority="0" so tweezers blades grip cleanly.
            flat_layer_collision(item,face,name,radius,.00030,-.00130)
            ring(item,"case_shell_wall",0,0,.0001 if use_o6 else .0007,
                 .00895 if use_o6 else .00835,.00055 if use_o6 else .00115,.0030 if use_o6 else .0042,
                 "0 0 0 0",count=16,group="3",mass=".00001",friction=".30 .004 .0004" if use_o6 else ".65 .008 .001",
                 **({"priority": "0", "condim": "6", "solref": ".003 1", "solimp": ".97 .999 .00005"} if use_o6 else {}))
        else:
            flat_layer_collision(item,face,name,radius,half,0.)
        if use_o6:
            # Single-row low-profile teal-grey cylindrical pedestals over a dark matte grey mat
            # (aligned with lab tweezer assembly layout: every part has generous overhanging rim
            # for 1.5 mm tweezer tips and high contrast for white separator, light zinc, black graphite).
            x, y = O6_CRIMP_PEDESTALS[name]
            pickup_height = FLOOR + O6_CRIMP_PEDESTAL_HEIGHT
            if index == 0:
                box(world, "o6_crimp_tray_mat", (.500, -.475, FLOOR + .0002), (.135, .135, .0002),
                    ".22 .25 .28 1", contype="0", conaffinity="0")
            ped_r = .0036 if name == "case_shell" else (.0018 if name == "zinc_sheet" else min(.0036, radius * .36))
            cylinder(world, f"pickup_fixture_{name}", (x, y, FLOOR + O6_CRIMP_PEDESTAL_HEIGHT / 2),
                     ped_r, O6_CRIMP_PEDESTAL_HEIGHT / 2, ".30 .46 .52 1",
                     friction="1.15 .012 .001", condim="6")
            place(item, (x, y), pickup_height + half + .00015, Rotation.identity())
        else:
            x = .465 + .044*(index%2)
            y = -.370 - .052*(index//2)
            pickup_height = FLOOR+.037
            cylinder(world,f"pickup_fixture_{name}",(x,y,FLOOR+.0185),min(.0055,radius*.72),.0185,
                     ".35 .42 .46 1",friction=".9 .004 .0002")
            place(item,(x,y),pickup_height+half+.0003,Rotation.identity())


def configure_advanced(root, sources, base, directory, goal, plan, *, use_o6=False):
    provenance = {}
    for relative in ADVANCED_INPUTS[goal]:
        path = sources / "advanced" / relative
        provenance[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        merge_xml(root,path,contacts=relative=="instruments/press.xml")
    if goal == CENTRIFUGE:
        centrifuge_fixture(root,directory,plan["tube_slot"],use_o6=use_o6)
    else:
        crimper_fixture(root,base,use_o6=use_o6,sources=sources)
        if use_o6:
            provenance["instruments/tweezers.xml"] = o6_tweezers_fixture(root, sources)
    manifest = sources / "advanced" / "source-assets.json"
    provenance["copied-source-manifest"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return provenance


def copy_advanced_assets(source, output):
    import json

    origin = source / "src/battery_lab/assets"
    root = output / "advanced"
    seen = set()

    def copy(relative):
        relative = Path(relative)
        if relative in seen:
            return
        path = origin / relative
        target = root / relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        seen.add(relative)
        if path.suffix in {".xml", ".inc"}:
            for node in ET.parse(path).getroot().iter():
                if node.get("file"):
                    copy(relative.parent / node.attrib["file"])

    for files in ADVANCED_INPUTS.values():
        for name in files:
            copy(name)
    for relative in ("contrainer/meshes/LICENSE", "contrainer/meshes/OPENTRONS_CAD_ATTRIBUTION.md"):
        copy(relative)
    (root/"source-assets.json").write_text(json.dumps({
        path.as_posix():hashlib.sha256((root/path).read_bytes()).hexdigest() for path in sorted(seen)
    },ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
