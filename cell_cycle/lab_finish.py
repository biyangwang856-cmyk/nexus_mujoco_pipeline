"""Render-only materials and lighting for the documented G2 work cell.

All shading, shadow maps, specular highlights and reflections are evaluated
by MuJoCo's OpenGL renderer. Fixed finishes are generated before upload.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import mujoco as mj

from .lab_room import add_room, finish_room
from .lab_chrome import apply_chrome


def _s(values):
    return " ".join(f"{x:.7g}" for x in values)


def prepare(root):
    """Set up independent MJCF for visualization, without modifying scene.xml."""
    add_room(root)
    world = root.findall("worldbody")[-1]
    for elem in world.findall("light"):
        world.remove(elem)

    # Broad overhead lighting plus a weaker opposing ceiling bank and a wall bounce.
    def bank(name, pos, direction, diffuse, spec, shadow=False, directional=True):
        ET.SubElement(
            world,
            "light",
            name=name,
            pos=_s(pos),
            dir=_s(direction),
            directional=str(directional).lower(),
            diffuse=_s(diffuse),
            specular=_s(spec),
            castshadow=str(shadow).lower(),
            cutoff="34" if shadow else "78",
            exponent="2.2",
            attenuation=".88 .045 .026",
        )

    bank(
        "key_strip",
        (0.29, 0.26, 2.06),
        (0.215, -0.306, -1),
        (0.226, 0.231, 0.235),
        (0.375, 0.38, 0.39),
        True,
        False,
    )
    bank(
        "back_strip",
        (0.95, -0.84, 1.95),
        (-0.47, 0.62, -1),
        (0.125, 0.13, 0.136),
        (0.522, 0.536, 0.55),
        False,
    )
    bank(
        "ceiling",
        (-0.45, -0.32, 2.1),
        (0.47, 0.23, -1),
        (0.202, 0.199, 0.196),
        (0.155, 0.15, 0.14),
    )
    bank(
        "bounce",
        (1.65, 0.32, 1.52),
        (-1, -0.27, -0.06),
        (0.145, 0.146, 0.142),
        (0.085, 0.087, 0.092),
    )
    bank(
        "cabinet",
        (0.33, -0.05, 1.72),
        (1, -0.31, -0.35),
        (0.095, 0.094, 0.09),
        (0.115, 0.112, 0.112),
        False,
        False,
    )
    bank(
        "strip_edge",
        (0.22, 0.7, 1.53),
        (0.32, -1, -0.21),
        (0.097, 0.096, 0.093),
        (0.242, 0.242, 0.246),
    )
    bank(
        "softbox",
        (-0.31, 0.16, 1.4),
        (1, -0.23, -0.21),
        (0.155, 0.154, 0.15),
        (0.39, 0.39, 0.393),
    )
    # Continue the tripod lead to the rear edge of the table.
    cable = world.find("body[@name='env_room']")
    pts = np.array(
        [
            [0.7093, 0.3881, 0.85165],
            [0.795, 0.484, 0.85165],
            [0.876, 0.31, 0.85165],
            [0.888, 0.045, 0.85165],
        ]
    )

    def wire(a, b):
        ET.SubElement(
            cable,
            "geom",
            type="capsule",
            fromto=_s((*a, *b)),
            size=".00161",
            material="rgbd_rubber",
            group="2",
            contype="0",
            conaffinity="0",
            mass="0",
        )

    prev = pts[0]
    for t in np.linspace(0, 1, 27)[1:]:
        here = (
            np.array([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3])
            @ pts
        )
        wire(prev, here)
        prev = here
    for t in np.linspace(0, 1, 22)[1:]:
        here = np.array(
            [0.888 + 0.112 * t, 0.045 - 0.246 * t, 0.85165 + 0.026 * np.sin(np.pi * t)]
        )
        wire(prev, here)
        prev = here
    wire(prev, (1.015, -0.215, 0.846))
    wire((1.015, -0.215, 0.846), (1.024, -0.23, 0.02))
    asset = root.findall("asset")[-1]
    # Fine pore grain on the vertical insulation face, beneath the original straps.
    ET.SubElement(
        asset,
        "material",
        name="eps_front",
        texture="pore_grain",
        specular=".045",
        shininess=".09",
    )
    ET.SubElement(
        root.find(".//body[@name='foam_magazine']"),
        "geom",
        type="box",
        name="lab_eps_face",
        pos="-.031033 -.022 .026",
        size=".12598 .02598 .000043",
        quat=".5 .5 .5 .5",
        material="eps_front",
        contype="0",
        conaffinity="0",
        mass="0",
        group="2",
    )
    for name, rgb, spec, gloss in [
        ("o6_nylon", (0.102, 0.105, 0.114), 0.47, 0.21),
        ("o6_grip", (0.116, 0.117, 0.124), 0.295, 0.14),
        ("g2_white", (0.736, 0.771, 0.792), 0.345, 0.42),
        ("g2_motor", (0.131, 0.135, 0.145), 0.258, 0.29),
        ("g2_trim", (0.50, 0.53, 0.57), 0.38, 0.41),
        ("g2_window", (0.10, 0.126, 0.156), 0.48, 0.49),
    ]:
        ET.SubElement(
            asset,
            "material",
            name=name,
            rgba=_s((*rgb, 1)),
            specular=str(spec),
            shininess=str(gloss),
        )
    for name, w, h in [
        ("phenolic", 1536, 2048),
        ("vinyl", 512, 512),
        ("blade_satin", 1024, 128),
        ("pore_grain", 1536, 320),
    ]:
        ET.SubElement(
            asset,
            "texture",
            name=name,
            type="2d",
            builtin="flat",
            width=str(w),
            height=str(h),
            rgb1="1 1 1",
        )


def _pixels(m, key):
    tex = m.texture(key)
    i = int(tex.adr[0])
    h, w, c = [int(k[0]) for k in (tex.height, tex.width, tex.nchannel)]
    return m.tex_data[i : i + w * h * c].reshape(h, w, c)[:, :, :3]


def _grain(rng, h, w, a, b):
    # Interpolated noise is defined in surface coordinates. It never follows the camera.
    z = rng.standard_normal((a + 1, b + 1), dtype=np.float32)
    i = np.arange(h, dtype=np.float32) * (a / h)
    j = np.arange(w, dtype=np.float32) * (b / w)
    u, v = i.astype(np.int32), j.astype(np.int32)
    i, j = (i - u)[:, None].astype(np.float32), (j - v).astype(np.float32)
    x = z[:, v] * (1 - j) + z[:, v + 1] * j
    return x[u] * (1 - i) + x[u + 1] * i


def _bench(m):
    rng = np.random.default_rng(4781)
    pix = _pixels(m, "phenolic")
    h, w = pix.shape[:2]
    # Slightly worn charcoal resin, neutral in the light and dark grey in shadow.
    k = 194 + rng.normal(0, 3.8, (h, w)).astype(np.float32)
    k += _grain(rng, h, w, 10, 7) * 4.3 + _grain(rng, h, w, 78, 47) * 1.45
    k += _grain(rng, h, w, 1024, 57) * 1.6
    for _ in range(1600):
        r, c = rng.integers(h), rng.integers(w)
        n = int(min(95, rng.exponential(8) + 1))
        j = np.arange(n)
        rr = np.clip(r + (j * rng.normal(0, 0.35)).astype(int), 0, h - 1)
        cc = np.clip(c + j, 0, w - 1)
        k[rr, cc] += np.sin(j * np.pi / n) * rng.uniform(-13, 21)
    k += np.minimum(0, rng.standard_normal((h, w), dtype=np.float32) + 2.8) * 26
    # Local darkening at the bases of fixed objects on the worktop.
    x = np.linspace(0.32, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(0.51, -0.51, h, dtype=np.float32)[:, None]
    for cx, cy, a, b, strength, reach in [
        (0.616, -0.320, 0.073, 0.099, 0.73, 0.033),
        (0.530, -0.022, 0.041, 0.126, 0.62, 0.012),
        (0.397, -0.148, 0.024, 0.027, 0.60, 0.0065),
        (0.355, -0.018, 0.0145, 0.0428, 0.30, 0.004),
        (0.444, -0.045, 0.0145, 0.0428, 0.39, 0.005),
        (0.389, 0.041, 0.0082, 0.0082, 0.35, 0.005),
        (0.620, 0.202, 0.019, 0.019, 0.17, 0.055),
    ]:
        d = np.hypot(
            np.maximum(np.abs(x - cx) - a, 0), np.maximum(np.abs(y - cy) - b, 0)
        )
        k *= 1 - strength * (
            0.63 * np.exp(-d / (0.18 * reach)) + 0.37 * np.exp(-d / reach)
        )
    k *= 1 - 0.16 * ((x - 0.53) ** 2 + (y + 0.032) ** 2)
    k += _grain(rng, h, w, 11, 6) * 5.25
    pix[:] = np.clip(k, 0, 255).astype("uint8")[:, :, None]
    table = m.material("bench_epoxy")
    table.texid[1] = m.texture("phenolic").id
    table.texrepeat[:] = [1, 1]
    table.texuniform[0] = 0
    table.reflectance[0] = 0.019
    tape = _pixels(m, "vinyl")
    h, w = tape.shape[:2]
    a = 209 + _grain(rng, h, w, 24, 5) * 6 + _grain(rng, h, w, 88, 75) * 3
    a += rng.normal(0, 3, (h, w))
    tape[:] = np.clip(a, 0, 255).astype("uint8")[:, :, None]
    mat = m.material("tape")
    mat.texid[1] = m.texture("vinyl").id
    mat.texuniform[0] = 1
    mat.texrepeat[:] = [29, 13]
    front = _pixels(m, "pore_grain")
    h, w = front.shape[:2]
    z = 219 + _grain(rng, h, w, 100, 458) * 11 + _grain(rng, h, w, 108, 19) * 6
    z += rng.normal(0, 6.4, (h, w)) + _grain(rng, h, w, 240, 13) * 4
    z -= np.maximum(_grain(rng, h, w, 138, 683) - 1, 0) * 42
    side = np.linspace(-0.126, 0.126, w, dtype=np.float32)[None, :]
    # Subtle ambient shading at tape seams and the support surface.
    for k in range(5):
        offset = np.abs(side - (0.0718 - 0.0319 * k))
        z -= 20 * np.exp(-np.abs(offset - 0.009) / 0.00074)
    z -= 56 * np.exp(-np.arange(h, dtype=np.float32)[:, None] / 13)
    front[:] = np.clip(z[:, :, None] * [1, 0.994, 0.983], 0, 255).astype(np.uint8)


def blade_uv(root, assets):
    """Add a UV channel to copies of the blade OBJ streams, leaving vertices and polygons intact."""
    blobs = {}
    for key in ("a", "b"):
        geom = root.find(f".//mesh[@name='tw_blade_{key}']")
        src = Path(geom.get("file"))
        lines = assets[src.as_posix()].decode("ascii").splitlines()
        verts = np.asarray(
            [
                [float(x) for x in line.split()[1:]]
                for line in lines
                if line.startswith("v ")
            ]
        )
        uv = [
            f"vt {x:.8f} {y:.8f}"
            for x, y in zip(
                0.004 + 0.992 * verts[:, 0] / verts[:, 0].max(),
                0.5 + verts[:, 2] / 0.0089,
            )
        ]
        out = []
        for line in lines:
            if line.startswith("f "):
                if uv:
                    out.extend(uv)
                    uv = []
                line = "f " + " ".join(i + "/" + i for i in line.split()[1:])
            out.append(line)
        new = f"lab_{src.name}"
        geom.set("file", new)
        blobs[new] = ("\n".join(out) + "\n").encode("ascii")
    return blobs


def _blade(m):
    pic = _pixels(m, "blade_satin")
    h, w = pic.shape[:2]
    u = np.arange(w, dtype=np.float32) / w
    v = np.arange(h, dtype=np.float32)[:, None] / h
    rng = np.random.default_rng(8817)
    z = np.interp(
        u,
        [0, 0.12, 0.32, 0.47, 0.56, 0.66, 0.82, 0.96, 1],
        [173, 226, 149, 206, 125, 178, 197, 235, 173],
    )
    z = (
        z
        + 23 * np.cos(2 * np.pi * (v * 1.34 + 0.6 * u))
        + 23 * np.exp(-(((u - 0.68 - 0.12 * v) / 0.027) ** 2))
    )
    z += _grain(rng, h, w, 110, 7) * 4.8 + rng.normal(0, 3, (h, w))
    # Dark handle band above the bare working end, as in the filmed forceps.
    band = (u > 0.254 + 0.003 * v) & (u < 0.541 - 0.004 * v)
    z[band] = z[band] * 0.106 + 3
    pic[:] = np.clip(z[:, :, None] * [0.986, 0.991, 1.0], 0, 255).astype(np.uint8)
    mat = m.material("tweezers_satin")
    mat.texid[1] = m.texture("blade_satin").id
    mat.rgba[:3] = (0.866, 0.868, 0.868)
    mat.emission[0] = 0.095


def _smooth(m, idx):
    """Blend duplicate STL corner normals on gentle curves, keeping hard rims."""

    def part(prefix):
        start = getattr(m, "mesh_" + prefix + "adr")[idx]
        return slice(start, start + getattr(m, "mesh_" + prefix + "num")[idx])

    vert = m.mesh_vert[part("vert")]
    normal = m.mesh_normal[part("normal")]
    if len(normal) != len(vert) or not len(normal):
        return
    f = part("face")
    if not np.array_equal(m.mesh_face[f], m.mesh_facenormal[f]):
        return
    key = (
        np.ascontiguousarray((vert * 1e6).round().astype(np.int32)).view("V12").ravel()
    )
    groups = np.unique(key, return_inverse=True)[1].ravel()
    avg = np.column_stack([np.bincount(groups, weights=val) for val in normal.T])
    avg /= np.maximum(1e-12, np.linalg.norm(avg, axis=1, keepdims=True))
    proposed = avg[groups]
    same = np.einsum("ij,ij->i", normal, proposed) > 0.938
    normal[same] = proposed[same]
    if m.mesh(idx).name.endswith("link6_0"):
        # Separate the cylindrical skin from its flat end caps.
        r = vert[:, :2]
        dist = np.linalg.norm(r, axis=1)
        wall = (np.abs(normal[:, 2]) < 0.11) & (dist > 0.032)
        normal[wall, :2] = r[wall] / dist[wall, None]
        normal[wall, 2] = 0


def finish(m):
    h = m.vis.headlight
    h.ambient[:] = [0.408, 0.41, 0.418]
    h.diffuse[:] = [0.145, 0.146, 0.148]
    h.specular[:] = [0.065, 0.065, 0.07]
    m.vis.quality.shadowsize = 4096
    m.vis.quality.numslices = 56
    m.vis.map.shadowclip = 1.26
    m.vis.map.znear = 0.006
    m.vis.map.shadowscale = 1.02
    m.vis.map.zfar = 5.5
    m.vis.map.fogstart = 1.2
    m.vis.map.fogend = 4.6
    m.vis.rgba.fog[:] = [0.645, 0.653, 0.656, 1]
    for name, rgb, spec, gloss in [
        ("bench_epoxy", (0.294, 0.289, 0.294), 0.091, 0.38),
        ("foam", (0.85, 0.85, 0.865), 0.045, 0.13),
        ("eps_edge", (0.71, 0.704, 0.699), 0.083, 0.11),
        ("tape", (0.071, 0.071, 0.077), 0.345, 0.34),
        ("marker", (0.815, 0.814, 0.802), 0.07, 0.25),
        ("red", (0.651, 0.116, 0.127, 0.53), 0.39, 0.31),
        ("red_trim", (0.69, 0.097, 0.09), 0.41, 0.29),
        ("blue", (0.101, 0.404, 0.635, 0.49), 0.42, 0.30),
        ("blue_trim", (0.075, 0.446, 0.682), 0.44, 0.36),
        ("tweezers_satin", (0.625, 0.612, 0.592), 0.965, 0.34),
        ("pipette_white", (0.814, 0.824, 0.83), 0.212, 0.34),
        ("pipette_blue", (0.113, 0.212, 0.353), 0.224, 0.29),
        ("pipette_nozzle_black", (0.08, 0.102, 0.155), 0.236, 0.25),
        ("pipette_tip_plastic", (0.828, 0.799, 0.568, 0.66), 0.351, 0.44),
        ("white_disc_paper", (0.92, 0.927, 0.91), 0.042, 0.095),
        ("review_steel", (0.70, 0.702, 0.694), 0.94, 0.40),
        ("review_spacer_face", (0.686, 0.669, 0.65), 0.755, 0.32),
        ("graphite_dark", (0.383, 0.382, 0.374), 0.49, 0.33),
        ("steel_tray", (0.54, 0.54, 0.54), 0.825, 0.53),
        ("press_rubber", (0.084, 0.087, 0.091), 0.219, 0.255),
        ("press_case_blue", (0.197, 0.353, 0.544), 0.324, 0.45),
        ("fluid", (0.681, 0.769, 0.797, 0.46), 0.92, 0.68),
    ]:
        mat = m.material(name)
        mat.rgba[: len(rgb)] = rgb
        mat.specular[0] = spec
        mat.shininess[0] = gloss
    m.material("press_panel").emission[0] = 0.174
    m.material("press_meter").emission[0] = 0.046
    _bench(m)
    _blade(m)
    apply_chrome(m)
    m.geom("outflow").rgba[:3] = (0.714, 0.815, 0.842)
    m.geom("wetting").rgba[:3] = (0.316, 0.446, 0.49)
    for idx in range(m.ngeom):
        g = m.geom(idx)
        if g.group[0] >= 3 or g.type[0] != mj.mjtGeom.mjGEOM_MESH:
            continue
        i = int(g.dataid[0])
        name = m.mesh(i).name
        if name.startswith(("rh_", "lh_")) and name.endswith("_vis"):
            part = "o6_grip" if "distal" in name else "o6_nylon"
        elif name.startswith("g2_"):
            if g.rgba[0] > 0.5 or name.endswith(("link6_0", "link7_0")):
                part = "g2_white"
            elif g.rgba[0] > 0.3:
                part = "g2_trim"
            elif "head" in name:
                part = "g2_window"
            else:
                part = "g2_motor"
        else:
            continue
        g.matid[0] = m.material(part).id
        g.rgba[:] = [0.5, 0.5, 0.5, 1]
        _smooth(m, i)
    return finish_room(m)
