"""Build a portable MJCF with the pipeline's original G2/O6 battery assets."""

import argparse
from contextlib import chdir
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .fixtures import add_fixtures, fmt, place, RESERVE, SLOTS
from .sensor import add_sensor
from .source import digest, verify

HERE = Path(__file__).resolve().parent
KEEP = {*RESERVE, *(s[0] for s in SLOTS), "tweezers", "pipette", "pipette_tip"}
DT = ".00025"


def save_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def load_source(source):
    if digest(source) != "627b7cb326f77d34da09feff6fbd4be80f8683c77e0cd5960755b84fb098a327":
        raise ValueError("Expected the reviewed scene_coin_cell_clear_wet_grasp_fork.xml")
    root = ET.parse(source).getroot()
    root.set("model", "G2_O6_real_coin_cell")
    root.find("option").set("timestep", DT)
    root.remove(root.find("keyframe"))
    root.remove(root.find("equality"))  # Both inactive welds in the earlier file.
    w = root.find("worldbody")
    w[:] = [b for b in w if b.get("name") in KEEP]
    actuators = root.find("actuator")
    actuators[:] = [a for a in actuators if a.get("name").startswith("pipette_")]
    names = {a.get("name") for a in root.iter()}
    for ref in root.findall("asset/model"):
        names.update(a.get("name") for a in ET.parse(source.parent / ref.get("file")).iter())
    contacts = root.find("contact")
    contacts[:] = [
        p for p in contacts if all(p.get(k) in names for k in ("body1", "body2", "geom1", "geom2"))
    ]
    a = root.find("asset")
    used = {v for e in w.iter() for k, v in e.items() if k in ("mesh", "material")}
    used.update(e.get("material") for e in root.find("default").iter())
    used.update(e.get("texture") for e in a if e.get("name") in used)
    a[:] = [e for e in a if e.get("name") in used]
    return root


def copy_sources(root, source, path):
    sources = {}
    for file in [root.find("include"), *root.findall("asset/model")]:
        src = (source.parent / file.get("file")).resolve()
        sub = ET.parse(src).getroot()
        folder = file.get("name", "bench")
        if folder == "bench":
            sub.find("asset/material[@name='bench_epoxy']").set("rgba", ".147 .141 .15 1")
        if folder == "g2_o6":
            # Resolve only the parent/child timestep conflict. Preserve robot dynamics.
            sub.find("option").set("timestep", DT)
        for item in sub.iter():
            if "file" not in item.attrib:
                continue
            f = (src.parent / item.get("file")).resolve()
            dst = Path("assets") / folder / Path(item.get("file")).name
            item.set("file", dst.relative_to("assets").as_posix())
            sources[dst] = f
        out = Path("assets") / f"{folder}.xml"
        (path / out.parent).mkdir(parents=True, exist_ok=True)
        save_xml(sub, path / out)
        file.set("file", out.as_posix())
    for item in root.find("asset"):
        if "file" in item.attrib:
            f = (source.parent / item.get("file")).resolve()
            dst = Path("assets/tabletop") / f.name
            sources[dst] = f
            item.set("file", dst.as_posix())
    for dst, src in sources.items():
        target = path / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def camera(w, name, eye, target, fovy):
    z = np.subtract(eye, target)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    ET.SubElement(
        w,
        "camera",
        name=name,
        pos=fmt(eye),
        xyaxes=fmt(np.r_[x, np.cross(z, x)]),
        fovy=str(fovy),
    )


def lighting(root):
    w = root.findall("worldbody")[-1]
    w[:] = [e for e in w if e.tag in ("geom", "frame", "light")]
    w.findall("frame")[1].set("pos", ".616 -.32 .85")
    sky = root.find("asset/texture[@name='room_light']")
    sky.attrib.update(rgb1=".58 .65 .73", rgb2=".89 .91 .93")
    root.find("visual/global").attrib.update(
        offwidth="2560", offheight="1440", azimuth="25", elevation="-25"
    )
    root.find("visual/map").attrib.update(znear=".002", shadowscale="1.3", shadowclip="1.06")
    root.find("visual/quality").attrib.update(offsamples="4")
    root.find("statistic").attrib.update(center=".32 -.04 .91", extent="1.43")
    root.find("visual/headlight").attrib.update(ambient=".4 .4 .42", diffuse=".27 .27 .27")
    w.find("light").attrib.update(
        pos=".1 .26 2.2",
        dir=".25 -.24 -.935",
        diffuse=".44 .43 .41",
        specular=".25 .24 .23",
    )
    w.findall("light")[1].attrib.update(diffuse=".21 .22 .23")
    ET.SubElement(
        w,
        "light",
        name="front_box",
        pos="-.1 .05 1.42",
        dir="1 .12 -.35",
        directional="true",
        diffuse=".34 .34 .34",
        specular=".28 .28 .28",
        castshadow="false",
    )
    camera(w, "overview", (1.83, 1.57, 1.81), (0.20, -0.028, 0.91), 43)
    camera(w, "reference", (0.117, 0.039, 1.197), (0.515, -0.023, 0.975), 63)
    camera(w, "rack", (0.278, 0.042, 0.984), (0.520, 0.017, 0.893), 21)
    camera(w, "bench", (0.187, -0.048, 1.153), (0.439, -0.035, 0.865), 36)
    camera(w, "press_detail", (0.211, -0.141, 1.125), (0.615, -0.352, 0.994), 45)
    camera(w, "tools", (0.202, 0.02, 1.09), (0.5, 0.043, 0.956), 35)
    camera(w, "assembly", (0.254, -0.22, 0.98), (0.416, -0.095, 0.859), 32)
    camera(w, "g2", (1.68, 0.45, 1.76), (0.248, -0.009, 1.134), 43)
    camera(w, "transfer", (0.176, 0.085, 1.153), (0.453, -0.028, 0.944), 42)
    camera(w, "plan", (0.439, 0, 1.357), (0.44, -0.00001, 0.85), 42)


def key(root, model, name, poses):
    d = mj.MjData(model)
    d.joint("press_unload_slide").qpos[0] = 0.0091
    for pose in poses:
        for n, q in pose["qpos"].items():
            d.joint(n).qpos[:] = q
    mj.mj_forward(model, d)
    adr = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    d.ctrl[:] = np.clip(
        d.actuator_length + (d.qfrc_bias[adr] - d.qfrc_passive[adr]) / model.actuator_gainprm[:, 0],
        *model.actuator_ctrlrange.T,
    )
    d.ctrl[:2] = 0
    for pose in poses:
        for n, u in pose["ctrl"].items():
            d.actuator(n).ctrl[:] = u
    ET.SubElement(root.find("keyframe"), "key", name=name, qpos=fmt(d.qpos), ctrl=fmt(d.ctrl))


def build(source, out):
    out.mkdir(parents=True)
    root = load_source(source)
    copy_sources(root, source, out)
    lighting(root)
    w, a = root.find("worldbody"), root.find("asset")
    add_fixtures(w, a, out)
    add_sensor(w, a)
    # Raw, unactuated MJCF inspection pose. Both active keyframes override these.
    place(w, "pipette", (441, 334, 861.70), (0.5, 0.5, 0.5, 0.5))
    place(w, "pipette_tip", (411, 334, 853.96), (0.5, 0.5, 0.5, 0.5))
    path = out / "scene.xml"
    save_xml(root, path)
    with chdir(out):
        m = mj.MjModel.from_xml_path(path.name)
    ET.SubElement(root, "keyframe")
    left = json.loads((HERE / "left.json").read_text())
    key(root, m, "pickup", [left])
    right = json.loads((HERE / "right.json").read_text())
    key(root, m, "approach", [left, right])
    save_xml(root, path)
    verify(out, scene_only=True)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="Authorized MJCF with its referenced assets")
    parser.add_argument("output", type=Path, help="New station folder")
    args = parser.parse_args()
    build(args.template.resolve(), args.output.resolve())
