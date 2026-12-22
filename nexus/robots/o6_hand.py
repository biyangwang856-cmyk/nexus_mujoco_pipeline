"""LinkerHand O6 (G2_crsB_o6_v2) MuJoCo MJCF mounting, primitives, and contact helpers."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

O6_ROBOT_IDS = frozenset({"g2crsb_o6", "g2crsb_o6_v2"})
O6_ACTIVE_SUFFIXES = (
    "thumb_cmc_yaw",
    "thumb_cmc_pitch",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
)
O6_PASSIVE_SUFFIXES = (
    "thumb_ip",
    "index_dip",
    "middle_dip",
    "ring_dip",
    "pinky_dip",
)
# Official LinkerHand O6 MJCF equality couplings: (active_suffix, ratio, passive_upper_limit).
O6_MIMIC_COUPLINGS = {
    "thumb_ip": ("thumb_cmc_pitch", 1.86, 1.08),
    "index_dip": ("index_mcp_pitch", 0.89, 1.43),
    "middle_dip": ("middle_mcp_pitch", 0.89, 1.43),
    "ring_dip": ("ring_mcp_pitch", 0.89, 1.43),
    "pinky_dip": ("pinky_mcp_pitch", 0.89, 1.43),
}
O6_JOINT_LIMITS = {
    "thumb_cmc_yaw": (0.0, 1.36),
    "thumb_cmc_pitch": (0.0, 0.58),
    "index_mcp_pitch": (0.0, 1.60),
    "middle_mcp_pitch": (0.0, 1.60),
    "ring_mcp_pitch": (0.0, 1.60),
    "pinky_mcp_pitch": (0.0, 1.60),
}
# Verified G2_crsB_o6_v2 hand primitives (order matches O6_ACTIVE_SUFFIXES).
O6_PRIMITIVES = {
    "open": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    "pinch_open": (1.32, 0.00, 0.10, 0.10, 0.00, 0.00),
    "pinch_close": (1.32, 0.50, 1.30, 1.30, 0.00, 0.00),
    "tube_wrap_open": (1.32, 0.00, 0.10, 0.10, 0.10, 0.10),
    "tube_wrap_close": (1.32, 0.54, 1.30, 1.30, 1.25, 1.10),
    "well_pinch_open": (1.32, 0.00, 0.20, 0.20, 0.00, 0.00),
    "well_pinch_close": (1.32, 0.56, 1.58, 1.58, 0.00, 0.00),
    "well_pinch_tucked_open": (1.32, 0.00, 0.20, 0.20, 1.45, 1.45),
    "well_pinch_tucked_close": (1.32, 0.56, 1.58, 1.58, 1.45, 1.45),
    "poke_index": (1.20, 0.45, 0.00, 1.45, 1.45, 1.45),
    "hook_edge": (0.55, 0.12, 0.35, 0.35, 0.35, 0.35),
    "palm_press": (0.00, 0.58, 0.22, 0.22, 0.22, 0.22),
    "fist": (1.20, 0.45, 1.35, 1.35, 1.35, 1.35),
}
O6_HAND_MOUNT_POS = (0.0, 0.0, 0.007)
O6_TCP_IN_BASE_POS = (0.0, 0.0, 0.145)  # 0.007 + 0.145 = 0.152 m from arm_{l,r}_end_link
O6_DORSAL_CAM_POS = (-0.062, 0.0, 0.042)
O6_DORSAL_CAM_PITCH_DEG = 12.0
O6_HEAD_CAM_POS = (0.125, 0.0, 0.035)
O6_HEAD_CAM_PITCH_DEG = 44.0
O6_HEAD_CAM_FOVY = 65
LEGACY_90D_PREFIXES = {
    "l": ("idx31_", "idx32_", "idx33_", "idx34_", "idx35_", "idx36_"),
    "r": ("idx71_", "idx72_", "idx73_", "idx74_", "idx75_", "idx76_"),
}


def is_o6_robot(robot_id):
    return str(robot_id or "") in O6_ROBOT_IDS


def side_prefix(side):
    if side not in ("l", "r"):
        raise ValueError(f"Unsupported hand side: {side}")
    return f"{side}h_"


def o6_actuator_names(side):
    prefix = side_prefix(side)
    return tuple(f"{prefix}{suffix}" for suffix in O6_ACTIVE_SUFFIXES)


def is_o6_model(actuator_names):
    names = set(actuator_names)
    return "rh_thumb_cmc_yaw" in names or "lh_thumb_cmc_yaw" in names


def is_o6_hand_body(name, side=None):
    if side is None:
        return name.startswith("lh_") or name.startswith("rh_")
    return name.startswith(side_prefix(side))


def is_o6_finger_pad_body(name, side):
    prefix = side_prefix(side)
    return name.startswith(prefix) and name != f"{prefix}hand_base_link"


def o6_pad_geom_names(side):
    """Return representative opposing collision geom names (thumb vs opposing index/middle)."""
    prefix = side_prefix(side)
    return (f"{prefix}thumb_distal_col_geom", f"{prefix}index_distal_col_geom")


def o6_poke_geom_name(side):
    """Return the extended index fingertip collision geom used for poke_index panel presses."""
    return f"{side_prefix(side)}index_distal_col_geom"


def o6_coupled_qpos(targets, side="r"):
    """Expand active O6 joint targets with underactuated passive mimic joints for kinematic scratch queries."""
    prefix = side_prefix(side)
    full = dict(targets)
    for passive_suffix, (active_suffix, ratio, upper) in O6_MIMIC_COUPLINGS.items():
        active_key = f"{prefix}{active_suffix}"
        if active_key in targets:
            full[f"{prefix}{passive_suffix}"] = float(np.clip(float(targets[active_key]) * ratio, 0.0, upper))
    return full


def o6_grip_targets(closure, side="r", profile="pinch_3finger"):
    """Map scalar closure in [0, 1] or named primitive to 6-DOF active O6 targets."""
    prefix = side_prefix(side)
    if profile in ("pinch_3finger", "tube_wrap", "well_pinch", "well_pinch_tucked"):
        c = float(np.clip(closure, 0.0, 1.0))
        bounds = {
            "pinch_3finger": ("pinch_open", "pinch_close"),
            "tube_wrap": ("tube_wrap_open", "tube_wrap_close"),
            "well_pinch": ("well_pinch_open", "well_pinch_close"),
            "well_pinch_tucked": ("well_pinch_tucked_open", "well_pinch_tucked_close"),
        }
        lo_key, hi_key = bounds[profile]
        lo = np.asarray(O6_PRIMITIVES[lo_key], dtype=float)
        hi = np.asarray(O6_PRIMITIVES[hi_key], dtype=float)
        values = (1.0 - c) * lo + c * hi if c > 1e-4 else np.asarray(O6_PRIMITIVES["open"], dtype=float)
    elif profile in O6_PRIMITIVES:
        values = np.asarray(O6_PRIMITIVES[profile], dtype=float)
    else:
        raise ValueError(f"Unknown LinkerHand O6 primitive: {profile}")
    targets = {}
    for suffix, val in zip(O6_ACTIVE_SUFFIXES, values, strict=True):
        low, high = O6_JOINT_LIMITS[suffix]
        targets[f"{prefix}{suffix}"] = float(np.clip(val, low, high))
    return targets


def o6_grip_fraction(plant, side="r"):
    """Read normalized pinch closure [0, 1] from index MCP pitch on an O6 hand."""
    name = f"{side_prefix(side)}index_mcp_pitch"
    hi = O6_PRIMITIVES["pinch_close"][2]
    return float(np.clip(plant.q(name) / hi, 0.0, 1.0))


def o6_finger_loads(plant, object_body, side="r"):
    """Sum opposing contact normal forces: [thumb_force_n, opposing_fingers_force_n]."""
    import mujoco

    prefix = side_prefix(side)
    thumb_bodies = {f"{prefix}thumb_metacarpals", f"{prefix}thumb_distal"}
    opposing_bodies = {
        f"{prefix}index_proximal", f"{prefix}index_distal",
        f"{prefix}middle_proximal", f"{prefix}middle_distal",
        f"{prefix}ring_proximal", f"{prefix}ring_distal",
        f"{prefix}pinky_proximal", f"{prefix}pinky_distal",
    }
    loads = [0.0, 0.0]
    wrench = np.empty(6)
    for index, contact, _names, bodies in plant.contacts():
        if object_body not in bodies or contact.efc_address < 0:
            continue
        other = set(bodies) - {object_body}
        hit_thumb = bool(other & thumb_bodies)
        hit_opposing = bool(other & opposing_bodies)
        if not (hit_thumb or hit_opposing):
            continue
        mujoco.mj_contactForce(plant.model, plant.data, index, wrench)
        normal = max(0.0, float(wrench[0]))
        if hit_thumb:
            loads[0] += normal
        if hit_opposing:
            loads[1] += normal
    return loads


def o6_loaded_grip(plant, object_body, side="r", min_force=0.05):
    thumb_n, finger_n = o6_finger_loads(plant, object_body, side)
    return thumb_n >= min_force and finger_n >= min_force


def resolve_o6_assets_dir(assets_root):
    """Locate official LinkerHand O6 MJCF files (linkerhand_o6_{left,right}.xml)."""
    candidates = []
    env_dir = os.environ.get("GENIE_O6_ASSETS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if assets_root is not None:
        base = Path(assets_root)
        candidates.extend([
            base / "linkerhand_o6",
            base / "hands" / "linkerhand_o6",
            base.parent / "assets" / "linkerhand_o6",
        ])
    for candidate in candidates:
        if (candidate / "linkerhand_o6_left.xml").is_file() and (candidate / "linkerhand_o6_right.xml").is_file():
            return candidate
    raise FileNotFoundError(
        "LinkerHand O6 MJCF directory not found. Place linkerhand_o6_{left,right}.xml and meshes/ "
        "under assets/linkerhand_o6/ or set GENIE_O6_ASSETS_DIR."
    )


def _section(root, tag):
    node = root.find(tag)
    if node is None:
        node = ET.SubElement(root, tag)
    return node


def _vec(values):
    return " ".join(f"{float(v):.9f}" for v in values)


def _head_camera_xyaxes(pitch_down_deg=O6_HEAD_CAM_PITCH_DEG):
    """Compute upright egocentric G2 head camera axes on head_link3 (+X forward, +Y left, +Z up)."""
    rad = np.deg2rad(float(pitch_down_deg))
    look = np.array([np.cos(rad), 0.0, -np.sin(rad)], dtype=float)
    cam_x = np.array([0.0, -1.0, 0.0], dtype=float)
    cam_y = np.cross(-look, cam_x)
    cam_y /= np.linalg.norm(cam_y)
    return (*cam_x, *cam_y)


def _dorsal_wrist_camera_xyaxes(pitch_deg=O6_DORSAL_CAM_PITCH_DEG):
    """Compute upright dorsal-mounted wrist camera axes looking toward +Z fingertips with downward pitch."""
    # In arm_{l,r}_end_link frame: +X is palm-outward, -X is dorsal (back of hand), +Z is wrist->fingertips.
    # Camera looks along +Z tilted by +pitch_deg toward +X (inward toward fingertips); camera +Y (up) points
    # along -X (dorsal out), so fingers naturally sit at the bottom of the image upright.
    rad = np.deg2rad(float(pitch_deg))
    look = np.array([np.sin(rad), 0.0, np.cos(rad)], dtype=float)
    look /= np.linalg.norm(look)
    up_hint = np.array([-1.0, 0.0, 0.0], dtype=float)
    x_axis = np.cross(look, up_hint)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(-look, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    return (*x_axis, *y_axis)


def _collect_subtree_body_names(body):
    names = set()
    for node in body.iter("body"):
        nm = node.get("name")
        if nm:
            names.add(nm)
    return names


def _strip_legacy_90d_gripper(root, side):
    world = root.find("worldbody")
    end_link = next((b for b in world.iter("body") if b.get("name") == f"arm_{side}_end_link"), None)
    if end_link is None:
        raise ValueError(f"Expected body arm_{side}_end_link in G2 scene XML")
    removed_bodies = set()
    removed_joints = set()
    for child in list(end_link):
        if child.tag == "body" and child.get("name", "").startswith(f"gripper_{side}_"):
            removed_bodies.update(_collect_subtree_body_names(child))
            for joint in child.iter("joint"):
                if joint.get("name"):
                    removed_joints.add(joint.get("name"))
            end_link.remove(child)
        elif child.tag == "site" and child.get("name") == f"tcp_{side}":
            end_link.remove(child)
        elif child.tag == "camera" and child.get("name") == ("left_wrist" if side == "l" else "right_wrist"):
            end_link.remove(child)

    prefixes = LEGACY_90D_PREFIXES[side]
    actuator = root.find("actuator")
    if actuator is not None:
        for node in list(actuator):
            name = node.get("name", "")
            joint = node.get("joint", "")
            if name.startswith(prefixes) or joint in removed_joints:
                actuator.remove(node)

    equality = root.find("equality")
    if equality is not None:
        for node in list(equality):
            if any(node.get(attr) in removed_joints for attr in ("joint1", "joint2")) or any(
                node.get(attr) in removed_bodies for attr in ("body1", "body2")
            ):
                equality.remove(node)

    contact = root.find("contact")
    if contact is not None:
        for node in list(contact):
            if node.get("body1") in removed_bodies or node.get("body2") in removed_bodies:
                contact.remove(node)
    return end_link


def swap_g2_to_o6_v2(root, o6_assets_dir):
    """Replace G2 90D parallel grippers and palm brackets with dual LinkerHand O6 + dorsal 12-deg wrist cameras."""
    o6_dir = Path(o6_assets_dir).resolve()
    asset_section = _section(root, "asset")
    default_section = _section(root, "default")
    actuator_section = _section(root, "actuator")
    equality_section = _section(root, "equality")
    contact_section = _section(root, "contact")

    existing_defaults = {node.get("class") for node in default_section.iter("default") if node.get("class")}
    cam_xyaxes = _dorsal_wrist_camera_xyaxes(O6_DORSAL_CAM_PITCH_DEG)

    # Mount egocentric G2 head camera on head_link3 (matching real G2 / Isaac Sim 3-camera layout).
    world = root.find("worldbody")
    if world is not None:
        head_body = next(
            (b for name in ("head_link3", "head_link2", "head_base_link")
             for b in world.iter("body") if b.get("name") == name),
            None,
        )
        if head_body is not None:
            for existing in list(head_body.findall("camera")):
                if existing.get("name") == "head":
                    head_body.remove(existing)
            ET.SubElement(
                head_body,
                "camera",
                name="head",
                pos=_vec(O6_HEAD_CAM_POS),
                xyaxes=_vec(_head_camera_xyaxes(O6_HEAD_CAM_PITCH_DEG)),
                fovy=str(O6_HEAD_CAM_FOVY),
            )

    for side, hand_file, cam_name in (
        ("l", o6_dir / "linkerhand_o6_left.xml", "left_wrist"),
        ("r", o6_dir / "linkerhand_o6_right.xml", "right_wrist"),
    ):
        end_link = _strip_legacy_90d_gripper(root, side)
        hand_root = ET.parse(hand_file).getroot()
        compiler = hand_root.find("compiler")
        mesh_base = (hand_file.parent / (compiler.get("meshdir", "meshes") if compiler is not None else "meshes")).resolve()
        prefix = side_prefix(side)

        # 1. Merge default classes once.
        src_default = hand_root.find("default")
        if src_default is not None:
            for item in list(src_default):
                cls = item.get("class")
                if cls and cls not in existing_defaults:
                    default_section.append(item)
                    existing_defaults.add(cls)

        # 2. Namespace mesh assets per hand to avoid lh/rh collisions.
        mesh_rename = {}
        src_asset = hand_root.find("asset")
        if src_asset is not None:
            for mesh in list(src_asset.findall("mesh")):
                old_name = mesh.attrib["name"]
                new_name = f"o6_{side}_{old_name}"
                mesh_rename[old_name] = new_name
                mesh.set("name", new_name)
                if mesh.get("file"):
                    mesh.set("file", str((mesh_base / mesh.attrib["file"]).resolve()))
                asset_section.append(mesh)

        # 3. Attach hand base body to arm_{side}_end_link at exact 7 mm flange offset.
        hand_world = hand_root.find("worldbody")
        hand_base = hand_world.find(f"body[@name='{prefix}hand_base_link']")
        if hand_base is None:
            raise ValueError(f"Expected {prefix}hand_base_link in {hand_file}")
        hand_base.set("pos", _vec(O6_HAND_MOUNT_POS))
        for geom in hand_base.iter("geom"):
            old_mesh = geom.get("mesh")
            if old_mesh in mesh_rename:
                geom.set("mesh", mesh_rename[old_mesh])
            # Give distal collision geoms stable names for distance queries.
            cls = geom.get("class", "")
            if cls == "hand_linkerhand_o6_collision" and not geom.get("name") and old_mesh:
                geom.set("name", f"{prefix}{old_mesh}_geom")
            if cls == "hand_linkerhand_o6_collision" and old_mesh and old_mesh != "hand_base_col":
                geom.set("friction", "1.6 0.02 0.001")
                geom.set("condim", "6")
                geom.set("solref", "0.008 1")
        for site_node in list(hand_base.findall("site")):
            if site_node.get("name") == "wrist_mount":
                site_node.set("name", f"{prefix}wrist_mount")

        # Named TCP and primitive anchor sites (matching G2_crsB_o6_v2 URDF: 0.007 + 0.145 = 0.152 m).
        ET.SubElement(hand_base, "site", name=f"tcp_{side}", pos=_vec(O6_TCP_IN_BASE_POS), size="0.003", rgba="0 0 0 0")
        ET.SubElement(hand_base, "site", name=f"palm_press_{side}", pos="0.036 0.0 0.145", size="0.003", rgba="0 0 0 0")
        end_link.append(hand_base)

        # 4. Mount compact dorsal 12-deg wrist camera on -X side of arm_{side}_end_link (zero palm protrusion).
        ET.SubElement(
            end_link,
            "camera",
            name=cam_name,
            pos=_vec(O6_DORSAL_CAM_POS),
            xyaxes=_vec(cam_xyaxes),
            fovy="62",
        )

        # 5. Merge 6 active actuators with joint-matching names and compliant contact gains.
        src_act = hand_root.find("actuator")
        if src_act is not None:
            for act in list(src_act):
                joint_name = act.attrib["joint"]
                act.set("name", joint_name)
                act.set("kp", "60")
                act.set("kv", "2.5")
                actuator_section.append(act)

        # 6. Merge underactuated mimic equality constraints (1.86 thumb, 0.89 four fingers) with stable solref.
        src_eq = hand_root.find("equality")
        if src_eq is not None:
            for eq in list(src_eq):
                eq.set("solref", "0.008 1")
                eq.set("solimp", "0.95 0.99 0.001 0.5 2")
                equality_section.append(eq)

        # 7. Merge self-collision exclusions plus wrist flange exclusion.
        ET.SubElement(contact_section, "exclude", body1=f"arm_{side}_end_link", body2=f"{prefix}hand_base_link")
        src_con = hand_root.find("contact")
        if src_con is not None:
            for ex in list(src_con):
                contact_section.append(ex)

    return root


# Public names for adapters sharing the primitive/closure interface.
O6_PROFILES = frozenset(O6_PRIMITIVES) | {"pinch_3finger", "tube_wrap", "well_pinch", "well_pinch_tucked"}


def o6_thumb_and_opposing_contacts(plant, object_body, side="r", min_force=.05):
    """Require both groups to be carrying normal load on the same body."""
    return min(o6_finger_loads(plant, object_body, side)) > min_force
