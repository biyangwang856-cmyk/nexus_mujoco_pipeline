"""Translate the original USD model geometry to an independent MuJoCo scene."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade


TABLE_Z = 0.89
SCALE_ORIGIN = (0.66, 0.06, TABLE_Z)
VIAL_XY = (0.52, -0.285)
VIAL_HALF_HEIGHT = 0.0275
DISH_RADIUS = 0.039
DISH_Z = 0.112
PARTICLE_MASS = 0.00125
PARTICLE_COUNT = 12
RAIL_RANGE = 0.109


def fmt(values):
    return " ".join(f"{float(x):.9g}" for x in values)


def add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {key: str(value) for key, value in attrs.items()})


def box(parent, name, low, high, **kwargs):
    low, high = np.asarray(low), np.asarray(high)
    return add(parent, "geom", name=name, type="box", pos=fmt((high + low) / 2),
               size=fmt(np.maximum((high - low) / 2, 0.0005)), **kwargs)


def quaternion(mat):
    q = Rotation.from_matrix(np.asarray(mat)[:3, :3].T).as_quat()
    return fmt(np.roll(q, 1))


def color(prim, default):
    authored = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if authored:
        return (*authored[0], default[-1])
    try:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = mat.ComputeSurfaceSource()[0]
        for key in ("diffuseColor", "base_color", "diffuse_color_constant"):
            value = shader.GetInput(key).Get()
            if value is not None and len(value) == 3:
                return (*value, default[-1])
    except (AttributeError, TypeError, RuntimeError):
        pass
    return default


class Scene:
    def __init__(self, output):
        self.output = output
        self.mesh_dir = output / "meshes"
        self.mesh_dir.mkdir(parents=True, exist_ok=True)
        self.xml = ET.Element("mujoco", model="g2_90d_xpr204e")
        add(self.xml, "compiler", angle="radian", meshdir="meshes", autolimits="true")
        add(self.xml, "option", timestep="0.002", integrator="implicitfast",
            solver="Newton", cone="elliptic", iterations="80", impratio="10")
        visual = add(self.xml, "visual")
        add(visual, "global", offwidth="1280", offheight="720")
        add(visual, "quality", shadowsize="2048")
        add(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.4 0.4 0.4")
        default = add(self.xml, "default")
        add(default, "geom", solref="0.008 1", solimp="0.92 0.99 0.001",
            friction="0.8 0.02 0.001", condim="4")
        self.assets = add(self.xml, "asset")
        self.world = add(self.xml, "worldbody")
        self.contacts = add(self.xml, "contact")
        self.actuators = add(self.xml, "actuator")
        self.sensors = add(self.xml, "sensor")
        self.metadata = {"robot_joint_names": [], "source_hashes": {}}

    def mesh(self, prim, matrix, parent, name, rgba):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        counts = mesh.GetFaceVertexCountsAttr().Get()
        if len(points) < 4 or len(indices) < 6:
            return None
        faces = []
        offset = 0
        reverse = (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
                   or np.linalg.det(matrix[:3, :3]) < 0)
        for count in counts:
            ring = indices[offset:offset + count]
            for i in range(1, count - 1):
                tri = (ring[0], ring[i], ring[i + 1])
                if reverse:
                    tri = tri[::-1]
                if len(set(tri)) == 3:
                    faces.append(tri)
            offset += count
        if not faces:
            return None
        used, inverse = np.unique(np.asarray(faces), return_inverse=True)
        vertices = points[used]
        if len(vertices) < 4:
            return None
        # Some colored labels and thin plates are coplanar. MuJoCo's mesh
        # compiler needs volume, so colliders and the displayed reading use
        # separate primitives rather than extruding labels.
        if np.linalg.matrix_rank(vertices - vertices.mean(0), tol=2e-6) < 3:
            return None
        path = self.mesh_dir / f"{name}.obj"
        with path.open("w", encoding="ascii") as out:
            out.writelines("v " + fmt(v) + "\n" for v in vertices)
            out.writelines("f " + fmt(f + 1) + "\n" for f in inverse.reshape(-1, 3))
        add(self.assets, "mesh", name=name, file=path.name, maxhullvert="32")
        add(parent, "geom", type="mesh", mesh=name, name=f"visual_{name}",
            contype="0", conaffinity="0", mass="0", group="2", rgba=fmt(rgba))
        return np.min(vertices, axis=0), np.max(vertices, axis=0)

    def robot(self, path):
        usd = Usd.Stage.Open(str(path))
        cache = UsdGeom.XformCache()
        rigid = {str(p.GetPath()): p for p in usd.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        matrices = {name: np.asarray(cache.GetLocalToWorldTransform(p))
                    for name, p in rigid.items()}
        child_joints = {}
        for prim in usd.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            p0, p1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if p0 and p1:
                child_joints[str(p1[0])] = str(p0[0]), joint
        by_parent = {}
        for child, (parent, _) in child_joints.items():
            by_parent.setdefault(parent, []).append(child)
        root = "/genie/base_link"
        if set(rigid) - set(child_joints) != {root}:
            raise ValueError("G2 USD must have one rooted articulation")
        robot_visuals = {key: [] for key in rigid}
        for prim in usd.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            owner = prim.GetParent()
            while owner and str(owner.GetPath()) not in rigid:
                owner = owner.GetParent()
            if owner and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible":
                robot_visuals[str(owner.GetPath())].append(prim)

        def generate(name, parent):
            link = rigid[name]
            link_name = link.GetName()
            parent_path, joint = child_joints.get(name, (None, None))
            matrix = matrices[name] if parent_path is None else matrices[name] @ np.linalg.inv(matrices[parent_path])
            body = add(parent, "body", name=link_name, pos=fmt(matrix[3, :3]), quat=quaternion(matrix))
            mass_api = UsdPhysics.MassAPI(link)
            mass = float(mass_api.GetMassAttr().Get() or 0)
            inertia = np.asarray(mass_api.GetDiagonalInertiaAttr().Get() or (0., 0., 0.))
            com = np.asarray(mass_api.GetCenterOfMassAttr().Get() or (0., 0., 0.))
            axes = mass_api.GetPrincipalAxesAttr().Get()
            if not np.isfinite(com).all():
                com = np.zeros(3)
            # The USD was authored with an anchored 1000 kg root. The mobile
            # G2 asset shipped beside it specifies 73 kg and these base inertias.
            if name == root:
                mass = 73.0
                inertia = np.array([1.295194, 1.778283, 2.471865])
                com = np.array([-0.003487, 0.006148, 0.096659])
                axes = None
                add(body, "freejoint", name="mobile_base")
            if mass > 0:
                mass_axes = fmt((axes.GetReal(), *axes.GetImaginary())) if axes else "1 0 0 0"
                if not np.isfinite(inertia).all() or np.min(inertia) <= 0 or 2 * np.max(inertia) > np.sum(inertia):
                    inertia = np.repeat(max(1e-6, 0.002 * mass), 3)
                    mass_axes = "1 0 0 0"
                add(body, "inertial", pos=fmt(com), quat=mass_axes, mass=mass, diaginertia=fmt(inertia))
            if joint and joint.GetPrim().IsA(UsdPhysics.RevoluteJoint):
                self.robot_joint(body, joint)
            if link_name in ("gripper_r_center_link", "gripper_l_center_link"):
                side = link_name[8]
                add(body, "site", name=f"tcp_{side}", size="0.008", rgba="0.2 0.8 0.3 0", group="4")
                add(body, "camera", name=f"wrist_{side}", pos="0 0.045 -0.09",
                    xyaxes="-1 0 0 0 1 0", fovy="65")
            is_wheel = "wheel" in link_name and link_name.endswith("_link2")
            if is_wheel:
                add(body, "geom", name=f"col_{link_name}", type="cylinder", size="0.0708 0.034",
                    quat="0.70710678 0.70710678 0 0", contype="2", conaffinity="1",
                    friction="1.4 0.02 0.001", rgba="0.15 0.15 0.15 0", group="3", mass="0")
            for index, prim in enumerate(robot_visuals[name]):
                mesh_name = f"g2_{link_name}_{index}"
                dark = any(part in link_name for part in ("gripper", "wheel", "head"))
                rgba = color(prim, (0.16, 0.17, 0.19, 1.) if dark else (0.74, 0.77, 0.81, 1.))
                local = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(matrices[name])
                extent = self.mesh(prim, local, body, mesh_name, rgba)
                if not extent or is_wheel or ("wheel" in link_name and link_name.endswith("_link1")):
                    continue
                if "gripper" in link_name and "support" in link_name:
                    add(body, "geom", type="mesh", name=f"pad_{link_name}", mesh=mesh_name,
                        group="3", rgba="0.23 0.25 0.29 0", contype="2", conaffinity="1",
                        friction="1.5 0.03 0.002", mass="0")
                else:
                    add(body, "geom", type="mesh", name=f"col_{mesh_name}", mesh=mesh_name,
                        group="3", rgba="0.5 0.2 0.2 0", contype="2", conaffinity="3", mass="0")
            for child in by_parent.get(name, []):
                generate(child, body)

        generate(root, self.world)
        # Neighboring model housings and four-bar linkage members are
        # intentionally interpenetrating CAD volumes. Keep collisions with
        # fixtures, payload, opposite arm and distant links.
        excluded = set()
        for key, (parent, _) in child_joints.items():
            ancestor = parent
            for _depth in range(2):
                left, right = sorted((ancestor.rsplit("/",1)[-1], key.rsplit("/",1)[-1]))
                excluded.add((left, right))
                if ancestor not in child_joints:
                    break
                ancestor = child_joints[ancestor][0]
        for side in "lr":
            gripper = [p.rsplit("/", 1)[-1] for p in rigid if f"gripper_{side}_" in p or f"arm_{side}_end" in p]
            for i, left in enumerate(gripper):
                for right in gripper[i+1:]:
                    excluded.add(tuple(sorted((left, right))))
        # The convex hull of the CAD chassis skirts fills the wheel wells.
        # Wheels still collide against ground and external objects, and
        # the chassis still collides against the environment.
        for key in rigid:
            if "wheel" in key and key.endswith("_link2"):
                excluded.add(("base_link", key.rsplit("/",1)[-1]))
        excluded.add(("body_link5", "head_link3"))
        for left, right in sorted(excluded):
            add(self.contacts, "exclude", body1=left, body2=right)

    def robot_joint(self, body, joint):
        prim = joint.GetPrim()
        name = prim.GetName()
        axis = {"X": (1,0,0), "Y": (0,1,0), "Z": (0,0,1)}[str(prim.GetAttribute("physics:axis").Get())]
        rotation = joint.GetLocalRot1Attr().Get()
        axis = rotation.Transform(Gf.Vec3f(*axis)) if rotation else axis
        low, high = (prim.GetAttribute("physics:" + attr + "Limit").Get() for attr in ("lower","upper"))
        limited = math.isfinite(low) and math.isfinite(high)
        grip = "gripper" in name
        arm = "_arm_" in name
        wheel = "wheel" in name
        attrs = {"range": fmt(np.deg2rad([low, high]))} if limited else {"limited": "false"}
        add(body, "joint", name=name, type="hinge", axis=fmt(axis),
            pos=fmt(joint.GetLocalPos1Attr().Get()), damping="0.16" if grip else "2",
            armature="0.001" if grip else "0.08", **attrs)
        if wheel and not limited:
            add(self.actuators, "velocity", name=name, joint=name, kv="10",
                forcerange="-35 35", ctrlrange="-5 5")
        elif grip:
            add(self.actuators, "position", name=name, joint=name, kp="12", kv="0.45",
                forcerange="-1.8 1.8", ctrlrange=attrs["range"])
        else:
            kp, kv, limit = (1900, 85, 130) if arm else (7000, 230, 420)
            add(self.actuators, "position", name=name, joint=name, kp=kp, kv=kv,
                forcerange=f"{-limit} {limit}", ctrlrange=attrs["range"])
        self.metadata["robot_joint_names"].append(name)

    def balance(self, source):
        usd = Usd.Stage.Open(str(source))
        cache = UsdGeom.XformCache()
        scale = add(self.world, "body", name="xpr204e", pos=fmt(SCALE_ORIGIN), euler=f"0 0 {-math.pi/2}")
        right = add(scale, "body", name="xpr_right_door")
        add(right, "inertial", pos="0.081 0.022 0.20", mass="0.105",
            diaginertia="0.00052 0.00039 0.00020")
        add(right, "joint", name="right_door_slide", type="slide", axis="0 1 0",
            range=fmt((0, RAIL_RANGE)), frictionloss="0.17", damping="0.12",
            solreflimit="0.01 1", margin="0")
        pan = add(scale, "body", name="xpr_pan")
        # Pan is a rigid support on a force sensor. The touch sensing volume
        # covers its whole support surface and excludes the draft shield.
        add(pan, "geom", type="cylinder", name="pan_support",
            pos="0 0.01825 0.110", size="0.045 0.002", rgba="0.64 0.67 0.70 1",
            contype="1", conaffinity="3")
        add(pan, "site", type="cylinder", name="pan_touch",
            pos="0 0.01825 0.112", size="0.044 0.004", rgba="0 0 0 0")
        add(self.sensors, "touch", name="pan_load_N", site="pan_touch")
        for index, prim in enumerate(usd.Traverse()):
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
                continue
            n = prim.GetName()
            moving = "/door_right/" in str(prim.GetPath())
            # Readout geometry is generated procedurally from the force
            # sensor. Exclude the model asset's static decorative digits.
            if "runtime_display" in n:
                continue
            rgba = color(prim, (0.76, 0.79, 0.82, 1.))
            if "glass" in n:
                rgba = (0.55, 0.75, 0.83, 0.17)
            if "tft" in n:
                rgba = (0.025, 0.08, 0.10, 1.)
            parent = right if moving else scale
            ext = self.mesh(prim, np.asarray(cache.GetLocalToWorldTransform(prim)),
                            parent, f"xpr_{index}_{n}", rgba)
            if not ext:
                continue
            if moving or any(key in n for key in (
                "front_glass__glass", "door_left__glass", "door_top__glass",
                "housing__upper_shell", "housing__lower_shell", "terminal_housing__shell",
                "rear_wall", "rear_panel", "rear_glass")):
                box(parent, "col_" + n, *ext, contype="1", conaffinity="3",
                    group="3", rgba="0.3 0.4 0.5 0", mass="0")
                if "door_right__handle" in n:
                    add(right, "site", name="door_handle", pos=fmt((ext[0]+ext[1])/2),
                        size="0.006", rgba="0 0 0 0")
        self.readout(scale)

    @staticmethod
    def readout(scale):
        display = add(scale, "body", name="scale_display", pos="0 -0.224 0.045", euler="0.225 0 0")
        segments = [(0, 0.009), (0.004, 0.0045), (0.004,-0.0045),
                    (0,-0.009), (-0.004,-0.0045), (-0.004,0.0045), (0,0)]
        for digit_index in range(4):
            for segment_index, (x,y) in enumerate(segments):
                horizontal = segment_index in (0,3,6)
                add(display, "geom", name=f"digit_{digit_index}_{segment_index}", type="box",
                    pos=fmt((0.012*(digit_index-1.5)+x, y, 0.002)),
                    size="0.0034 0.00055 0.0002" if horizontal else "0.00055 0.0036 0.0002",
                    rgba="0.20 0.88 0.71 0", contype="0", conaffinity="0")
        add(display, "geom", name="reading_decimal", pos="-0.012 -0.009 0.002", type="sphere",
            size="0.0008", rgba="0.20 0.88 0.71 1", contype="0", conaffinity="0")

    def containers(self, vial_file):
        usd = Usd.Stage.Open(str(vial_file))
        vial_material = UsdGeom.Cylinder.Get(usd, "/Asset/entity/body")
        r, h = float(vial_material.GetRadiusAttr().Get()), float(vial_material.GetHeightAttr().Get())
        if not math.isclose(h / 2, VIAL_HALF_HEIGHT):
            raise ValueError("Vial dimensions changed")
        vial_rgba = fmt(color(vial_material.GetPrim(), (0.4, 0.16, 0.035, 1)))
        vial = add(self.world, "body", name="sample_vial",
                   pos=fmt((*VIAL_XY, TABLE_Z+h/2+0.0003)))
        add(vial, "freejoint", name="vial_free")
        add(vial, "inertial", pos="0 0 -0.006", mass="0.08",
            diaginertia="0.000024 0.000024 0.000009")
        add(vial, "geom", name="vial_floor", type="cylinder", pos=f"0 0 {-h/2+0.0015}",
            size=fmt((r, 0.0015)), rgba=vial_rgba)
        add(vial, "site", name="vial_mouth", pos=fmt((0,0,h/2)), size="0.003", rgba="0 0 0 0")
        self.container_wall(vial, "vial", r, 0.0027, h, 0., vial_rgba, segments=20)

        xy = (SCALE_ORIGIN[0]+0.01825, SCALE_ORIGIN[1])
        dish = add(self.world, "body", name="petri_dish", pos=fmt((*xy, TABLE_Z+DISH_Z+0.0003)))
        add(dish, "freejoint", name="dish_free")
        add(dish, "inertial", pos="0 0 0.003", mass="0.012", diaginertia="0.000005 0.000005 0.000009")
        add(dish, "geom", name="dish_floor", type="cylinder", pos="0 0 0.0013",
            size=fmt((DISH_RADIUS,0.0013)), rgba="0.69 0.83 0.84 0.82")
        self.container_wall(dish, "dish", DISH_RADIUS, 0.0016, 0.009, 0.0045,
                            "0.66 0.83 0.85 0.80", segments=32)
        z_base = TABLE_Z + h/2 - h/2 + 0.0058
        for i in range(PARTICLE_COUNT):
            ring, step = divmod(i, 6)
            a = 2 * math.pi * step / 6 + ring * math.pi / 6
            pos = (*np.asarray(VIAL_XY) + 0.0077 * np.array([math.cos(a),math.sin(a)]),
                   z_base + ring*0.0054)
            particle = add(self.world, "body", name=f"sample_{i:02d}", pos=fmt(pos))
            add(particle, "freejoint", name=f"sample_free_{i:02d}")
            add(particle, "geom", type="sphere", name=f"grain_{i:02d}", size="0.0026",
                mass=PARTICLE_MASS/PARTICLE_COUNT, friction="0.44 0.01 0.0002",
                rgba="0.96 0.74 0.08 1", solref="0.008 1")

    @staticmethod
    def container_wall(parent, name, radius, thickness, height, z, rgba, segments):
        # An overlapping ring of short wall segments keeps an actual hollow
        # interior. A single convex mesh would close the mouth.
        center = radius - thickness / 2
        tangential_half = radius * math.tan(math.pi/segments) * 1.04
        for i in range(segments):
            angle = 2*math.pi*i/segments
            add(parent, "geom", name=f"{name}_wall_{i:02d}", type="box", rgba=rgba,
                pos=fmt((center*math.cos(angle), center*math.sin(angle), z)),
                size=fmt((thickness/2,tangential_half,height/2)),
                euler=fmt((0,0,angle)))

    def room(self):
        add(self.world, "light", pos="0.2 -1.2 2.9", dir="0.1 0.4 -1", diffuse="0.8 0.8 0.8")
        add(self.world, "light", pos="1 1.4 2.5", dir="-0.2 -0.5 -1", diffuse="0.55 0.55 0.55")
        add(self.world, "geom", name="floor", type="plane", size="5 5 0.1",
            rgba="0.33 0.39 0.44 1", friction="1.2 0.02 0.001")
        box(self.world, "tabletop", (0.40,-0.64,TABLE_Z-0.04), (1.28,0.64,TABLE_Z),
            rgba="0.64 0.66 0.68 1")
        for i, (x,y) in enumerate(((0.46,-0.56),(0.46,0.56),(1.22,-0.56),(1.22,0.56))):
            box(self.world, f"leg_{i}", (x-0.027,y-0.027,0), (x+0.027,y+0.027,TABLE_Z-0.04),
                rgba="0.27 0.31 0.34 1")
        add(self.world, "camera", name="wide", pos="-1.3 -1.8 1.65",
            xyaxes="0.79 -0.62 0 0.24 0.31 0.92", fovy="44")
        add(self.world, "camera", name="balance_close", pos="0.20 -0.68 1.48",
            xyaxes="0.87 -0.49 0 0.29 0.51 0.81", fovy="35")

    def save(self, hashes):
        ET.indent(self.xml)
        ET.ElementTree(self.xml).write(self.output / "scene.xml", encoding="utf-8")
        self.metadata["source_hashes"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in hashes}
        self.metadata["measurements"] = {
            "dish_radius_m": DISH_RADIUS, "door_travel_m": RAIL_RANGE,
            "simulated_inert_sample_mass_kg": PARTICLE_MASS, "particle_count": PARTICLE_COUNT,
        }
        (self.output / "scene_provenance.json").write_text(json.dumps(self.metadata, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    g2 = args.asset_root / "robot/G2_crsB_90d/robot_fix.usda"
    xpr = args.asset_root / "objects/chemlab/chemlab_mt_xpr204e/Aligned.usda"
    vial = args.asset_root / "objects/chemlab/chemlab_medicine_vial/Aligned.usda"
    scene = Scene(args.output)
    scene.room()
    scene.robot(g2)
    scene.balance(xpr)
    scene.containers(vial)
    scene.save([g2, *sorted(g2.parent.glob("configuration/*.usd")), xpr, vial])


if __name__ == "__main__":
    main()
