"""Build the two G2 tasks from copied benchmark visuals and compound colliders."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from build_scene import Scene, TABLE_Z, add, color, fmt


ASSETS = {
    "phone": ("benchmark_phone_000", (0.53, -0.27), 0.0, 0.145, (0.08, 0.13, 0.19, 1)),
    "phone_box": ("benchmark_packaging_box_001", (0.54, -0.090), 0.0, 0.12, (0.86, 0.83, 0.77, 1)),
    "pen": ("benchmark_pen_021", (0.56, -0.255), -np.pi/2, 0.019, (0.18, 0.22, 0.28, 1)),
    "cap": ("benchmark_cap_w002", (0.56, 0.255), -np.pi/2, 0.007, (0.26, 0.57, 0.77, 1)),
}
TASK_ASSETS = {"phone_in_box": ("phone", "phone_box"), "cap_pen": ("pen", "cap")}


def camera(world, name, eye, target):
    z = np.asarray(eye)-np.asarray(target)
    z /= np.linalg.norm(z)
    x = np.cross((0.,0.,1.), z)
    x /= np.linalg.norm(x)
    add(world, "camera", name=name, pos=fmt(eye), xyaxes=fmt((*x,*np.cross(z,x))), fovy=34)


def build_object(scene, name, inputs):
    asset, xy, yaw, mass, fallback = ASSETS[name]
    path = inputs / asset / "Aligned.usda"
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    visuals, colliders = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        if prim.GetName().startswith("collider"):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ matrix[:3,:3] + matrix[3,:3]
            if len(points) != 8:
                raise ValueError(f"Expected a box collider in {prim.GetPath()}")
            colliders.append((points.min(axis=0), points.max(axis=0)))
        elif prim.GetName() == "visual":
            visuals.append((prim,matrix))
    if not visuals or not colliders:
        raise ValueError(f"Incomplete compound asset {asset}")
    low = np.min([v[0] for v in colliders],axis=0)
    high = np.max([v[1] for v in colliders],axis=0)
    # Rest the cap on its open rim. The exposed closed end supports a
    # horizontal grasp and a different wrist orientation during insertion.
    rotation=(Rotation.from_euler("z",-np.pi/2)*Rotation.from_euler("y",np.pi/2)
              if name=="cap" else Rotation.from_euler("z",yaw))
    corners=np.asarray(list(product(*zip(low,high))))
    floor_z=rotation.apply(corners)[:,2].min()
    body = add(scene.world,"body",name=name,pos=fmt((*xy,TABLE_Z-floor_z+0.0003)),
               quat=fmt(np.roll(rotation.as_quat(),1)))
    add(body,"freejoint",name=f"{name}_free")
    dims = high-low
    inertia = mass/12 * (np.dot(dims,dims)-dims*dims)
    add(body,"inertial",pos=fmt((low+high)/2),mass=mass,diaginertia=fmt(inertia))
    for idx,(lo,hi) in enumerate(colliders):
        add(body,"geom",name=f"collision_{name}_{idx}",type="box",pos=fmt((lo+hi)/2),
            size=fmt((hi-lo)/2),rgba="0 0 0 0",group=3,mass=0,
            friction="0.85 0.007 0.0008",contype=1,conaffinity=3)
    for idx,(prim,matrix) in enumerate(visuals):
        if not scene.mesh(prim,matrix,body,f"{name}_visual_{idx}",color(prim,fallback)):
            raise ValueError(f"Failed to export visual for {asset}")
    return {"asset":asset,"initial_xy":xy,"bbox":[low.tolist(),high.tolist()],
            "colliders":[[a.tolist(),b.tolist()] for a,b in colliders],
            "source":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def build(args):
    args.output.mkdir(parents=True,exist_ok=False)
    scene = Scene(args.output)
    scene.xml = ET.parse(args.base).getroot()
    scene.xml.set("model", f"g2_90d_{args.task}")
    scene.assets, scene.world = scene.xml.find("asset"), scene.xml.find("worldbody")
    for body in list(scene.world.findall("body")):
        if body.get("name") != "base_link":
            scene.world.remove(body)
    scene.xml.remove(scene.xml.find("sensor"))
    for mesh in list(scene.assets.findall("mesh")):
        if mesh.get("name").startswith("xpr_"):
            scene.assets.remove(mesh)
        else:
            src=args.base.parent/"meshes"/mesh.get("file")
            shutil.copy2(src,scene.mesh_dir/src.name)
    camera(scene.world,"workcell",(1.19,-0.70,1.50),(0.53,-0.045,0.98))
    objs = {name:build_object(scene,name,args.inputs) for name in TASK_ASSETS[args.task]}
    ET.indent(scene.xml)
    ET.ElementTree(scene.xml).write(args.output/"scene.xml",encoding="utf-8")
    provenance={"task":args.task,"objects":objs,"table_z":TABLE_Z,
                "robot_scene_sha256":hashlib.sha256(args.base.read_bytes()).hexdigest()}
    (args.output/"finemanip.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--task",choices=TASK_ASSETS,required=True)
    build(p.parse_args())
