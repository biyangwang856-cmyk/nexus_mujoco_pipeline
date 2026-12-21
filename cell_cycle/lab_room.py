"""A fixed laboratory surround for the station's render-only MJCF copy."""

from math import pi, sin
import xml.etree.ElementTree as ET
import numpy as np


def _vec(v):
    return " ".join(f"{x:.7g}" for x in v)


def add_room(root):
    """Append static scenery. Existing floor collision, workbench and lights stay intact."""
    world = root.findall("worldbody")[-1]
    if world.find("body[@name='env_room']") is not None:
        return
    room = ET.SubElement(world, "body", name="env_room")
    count = 0

    def part(tag, kind, rgb, **attrs):
        nonlocal count
        count += 1
        ET.SubElement(
            room,
            "geom",
            name=f"env_{tag}_{count:03d}",
            type=kind,
            contype="0",
            conaffinity="0",
            mass="0",
            group="2",
            rgba=_vec((*rgb, 1)),
            **{k: _vec(v) for k, v in attrs.items()},
        )

    def box(tag, x, y, z, w, d, h, rgb):
        part(tag, "box", rgb, pos=(x, y, z), size=(w / 2, d / 2, h / 2))

    def disk(tag, x, y, z, r, h, rgb):
        part(tag, "cylinder", rgb, pos=(x, y, z), size=(r, h / 2))

    def wire(tag, a, b, r, rgb):
        part(tag, "capsule", rgb, fromto=(*a, *b), size=(r,))

    plaster = (0.825, 0.827, 0.80)
    slab = (0.596, 0.632, 0.642)
    grout = (0.506, 0.551, 0.565)
    plinth = (0.43, 0.488, 0.501)
    white = (0.888, 0.89, 0.861)
    metal = (0.59, 0.643, 0.653)
    rim = (0.665, 0.703, 0.706)
    surface = (0.335, 0.382, 0.402)
    milk = (0.777, 0.809, 0.791)
    cap = (0.207, 0.405, 0.53)
    rubber = (0.145, 0.157, 0.164)

    # Vinyl tiles over the original plane, with a coved grey base around the room.
    box("subfloor", 0.27, 0, -0.005, 3.76, 3.70, 0.012, grout)
    box("vinyl", 0.27, 0, 0.0014, 3.76, 3.74, 0.002, slab)
    for s in (-1, 1):
        x = 0.27 + s * 1.89
        box("endwall", x, 0, 1.43, 0.06, 3.84, 2.9, plaster)
        box("endbase", x - s * 0.037, 0, 0.054, 0.015, 3.74, 0.106, plinth)
        box("sidewall", 0.27, s * 1.885, 1.43, 3.75, 0.07, 2.9, plaster)
        box("sidebase", 0.27, s * 1.844, 0.054, 3.74, 0.014, 0.106, plinth)

    # Recessed low cabinets on the far wall; a narrow sliding cupboard above.
    def cabinet(x, y, width, count, s):
        box("toe", x, y, 0.069, 0.412, width - 0.08, 0.132, plinth)
        box("cabinet", x, y, 0.478, 0.45, width, 0.706, metal)
        box("counter", x + s * 0.015, y, 0.844, 0.51, width + 0.018, 0.031, surface)
        box("upstand", x - s * 0.205, y, 0.885, 0.02, width, 0.054, surface)
        for i in range(count):
            v = y + width * ((i + 0.5) / count - 0.5)
            box(
                "door",
                x + s * 0.234,
                v,
                0.478,
                0.019,
                width / count - 0.006,
                0.698,
                milk,
            )
            box("handle", x + s * 0.26, v, 0.768, 0.021, 0.137, 0.012, surface)
            for k in (-1, 1):
                box(
                    "bracket",
                    x + s * 0.25,
                    v + k * 0.062,
                    0.768,
                    0.029,
                    0.01,
                    0.012,
                    surface,
                )

    cabinet(-1.35, 0.635, 1.984, 5, 1)
    box("cupboard", -1.419, 0.844, 1.572, 0.305, 1.432, 0.616, rim)
    for j in range(3):
        y = 0.844 + (j - 1) * 0.474
        box("frame", -1.262, y, 1.572, 0.025, 0.467, 0.608, white)
        box("frosted", -1.247, y, 1.585, 0.006, 0.408, 0.505, (0.522, 0.624, 0.642))
        box("latch", -1.238, y - 0.169, 1.324, 0.021, 0.057, 0.012, metal)

    # Flush lab door and high observation window, away from the close-up sight lines.
    box("jamb", 0.136, -1.839, 1.067, 0.943, 0.032, 2.134, metal)
    box("door", 0.136, -1.818, 1.043, 0.864, 0.019, 2.077, (0.677, 0.734, 0.738))
    box("glazing_frame", 0.136, -1.804, 1.591, 0.48, 0.017, 0.587, rim)
    box("obscured_glass", 0.136, -1.793, 1.591, 0.44, 0.011, 0.547, (0.49, 0.60, 0.638))
    box("kickplate", 0.136, -1.801, 0.171, 0.789, 0.012, 0.224, metal)
    box("escutcheon", -0.19, -1.80, 1.03, 0.045, 0.024, 0.146, metal)
    wire("lever", (-0.19, -1.78, 1.048), (-0.19, -1.736, 1.048), 0.009, surface)
    wire("lever", (-0.19, -1.736, 1.048), (-0.066, -1.736, 1.048), 0.01, surface)

    def bottle(x, y, z, h, r, tone, lid):
        disk("bottle", x, y, z + h * 0.355, r, h * 0.71, tone)
        disk("shoulder", x, y, z + h * 0.735, r * 0.92, h * 0.055, tone)
        disk("neck", x, y, z + h * 0.811, r * 0.60, h * 0.11, tone)
        disk("lid", x, y, z + h * 0.93, r * 0.72, h * 0.14, lid)
        disk("label", x, y, z + h * 0.397, r + 0.0006, h * 0.375, white)
        disk("label_band", x, y, z + h * 0.541, r + 0.0009, h * 0.031, lid)

    def tray(x, y, z, w, d, h, tone):
        box("bin", x, y, z + h * 0.5, w, d, h, tone)
        box("bin_lip", x, y, z + h, w + 0.007, d + 0.007, 0.009, rim)
        box(
            "card",
            x - w * 0.5 - 0.001,
            y,
            z + h * 0.60,
            0.003,
            d * 0.43,
            h * 0.32,
            white,
        )
        box(
            "card",
            x + w * 0.5 + 0.001,
            y,
            z + h * 0.60,
            0.003,
            d * 0.43,
            h * 0.32,
            white,
        )

    for j in range(3):
        bottle(
            -1.30, 0.82 + 0.093 * j, 0.8595, (0.178, 0.177, 0.145)[j], 0.034, milk, cap
        )
    tray(-1.289, 0.408, 0.8595, 0.265, 0.324, 0.133, (0.535, 0.68, 0.716))

    # Separate service counter and slotted white steel shelf, well past x=1.
    cabinet(1.885, -0.639, 1.64, 4, -1)
    for x in (1.576, 1.913):
        for y in (-1.075, -0.109):
            box("foot", x, y, 0.864, 0.053, 0.053, 0.009, metal)
            if x > 1.6:
                box("upright", x, y, 1.267, 0.031, 0.037, 0.815, white)
                continue
            # The front flanges are punched through. A recessed web is visible
            # through each of the twenty slots, even from an oblique camera.
            box("web", x + 0.010, y, 1.267, 0.005, 0.033, 0.815, (0.29, 0.325, 0.329))
            for s in (-1, 1):
                box("return", x, y + s * 0.01725, 1.267, 0.031, 0.0025, 0.815, rim)
                box(
                    "rail",
                    x - 0.014,
                    y + s * 0.01125,
                    1.267,
                    0.003,
                    0.0135,
                    0.815,
                    white,
                )
            low = 0.8595
            for j in range(21):
                high = 0.887 + 0.039 * j - 0.008 if j < 20 else 1.6745
                box(
                    "punch",
                    x - 0.014,
                    y,
                    0.5 * (low + high),
                    0.003,
                    0.009,
                    high - low,
                    white,
                )
                low = high + 0.016
            box("post_cap", x, y, 1.675, 0.031, 0.037, 0.002, white)
    for z in (1.173, 1.596):
        box("rack", 1.745, -0.592, z, 0.367, 0.928, 0.024, white)
        box("hem", 1.567, -0.592, z - 0.016, 0.013, 0.928, 0.012, rim)
        box("rack_lip", 1.925, -0.592, z + 0.022, 0.01, 0.928, 0.042, milk)
        for y in (-1.047, -0.137):
            box("crossrail", 1.745, y, z - 0.024, 0.34, 0.02, 0.026, rim)
    tray(1.766, -0.867, 0.8595, 0.271, 0.302, 0.13, (0.56, 0.694, 0.739))
    tray(1.766, -0.867, 1.185, 0.282, 0.316, 0.145, milk)
    for j in range(3):
        bottle(
            1.736,
            -0.62 + 0.098 * j,
            0.8595,
            0.148 + 0.026 * j,
            0.034,
            milk,
            cap if j < 2 else metal,
        )
    bottle(1.786, -0.575, 1.185, 0.204, 0.046, milk, cap)
    bottle(1.792, -0.462, 1.185, 0.164, 0.035, milk, metal)
    # Instrument power unit with a vented face and patch leads routed to the wall.
    box("service_unit", 1.76, -0.286, 0.907, 0.212, 0.222, 0.095, (0.60, 0.648, 0.649))
    box("bezel", 1.652, -0.286, 0.907, 0.008, 0.211, 0.083, milk)
    for k in range(5):
        box("grille", 1.646, -0.335, 0.888 + k * 0.009, 0.004, 0.074, 0.003, surface)
    box("switch", 1.644, -0.208, 0.906, 0.009, 0.023, 0.028, surface)
    box("raceway", 2.106, -0.43, 1.011, 0.048, 1.43, 0.07, milk)
    for j in range(2):
        y = 0.003 - 0.106 * j
        box("socket", 2.079, y, 1.011, 0.012, 0.078, 0.065, white)
        box("plug", 2.045, y, 1.011, 0.059, 0.032, 0.032, rubber)
        # Rounded wire paths with a slight free sag between supports.
        prev = None
        for i in range(17):
            t = i / 16
            a = pi * t
            pt = (
                2.017 - 0.176 * t - 0.083 * sin(a),
                y - (0.235 + 0.055 * j) * t + 0.086 * sin(a),
                1.011 - 0.085 * t - (0.087 + 0.01 * j) * sin(a) ** 2,
            )
            if prev:
                wire("lead", prev, pt, 0.0032, rubber)
            prev = pt

    assets = root.findall("asset")[-1]
    declared = set()
    for geo in room:
        tag = geo.get("name")[4:].rsplit("_", 1)[0]
        if tag not in (
            "endwall",
            "sidewall",
            "door",
            "vinyl",
            "rack",
            "counter",
            "frosted",
            "bin",
        ):
            continue
        x, y, z = map(float, geo.get("pos").split())
        a, b, c = map(float, geo.get("size").split())
        key = tag
        w, h = 160, 192
        if tag == "endwall" or (tag == "door" and c < 0.5) or tag in ("bin", "frosted"):
            geo.set("xyaxes", "0 1 0 0 0 1")
            geo.set("size", _vec((b, c, a)))
        elif tag in ("sidewall", "door"):
            geo.set("xyaxes", "-1 0 0 0 0 1")
            geo.set("size", _vec((a, c, b)))
            if tag == "door":
                key = "entry"
        if tag in ("endwall", "sidewall"):
            key += "_neg" if (x if tag == "endwall" else y) < 0 else "_pos"
            w, h = 384, 288
        if tag == "vinyl":
            w = h = 512
        if tag == "counter":
            w, h = 256, 768
            key += "_neg" if x < 0 else "_pos"
        if tag == "rack":
            w, h = 160, 384
            key += "_top" if z > 1.5 else "_low"
        key = "env_" + key
        geo.set("material", key)
        if key not in declared:
            ET.SubElement(
                assets,
                "texture",
                type="2d",
                name=key,
                builtin="flat",
                width=str(w),
                height=str(h),
                rgb1="1 1 1",
            )
            ET.SubElement(
                assets,
                "material",
                name=key,
                texture=key,
                specular=".055",
                shininess=".22",
            )
            declared.add(key)


def finish_room(m):
    """Bake stationary contact shading into local UV coordinates before GPU upload."""
    rng = np.random.default_rng(771)
    room = m.body("env_room")
    start = int(room.geomadr[0])
    geoms = [m.geom(i) for i in range(start, start + int(room.geomnum[0]))]
    done = set()
    for g in geoms:
        idx = int(g.matid[0])
        if idx < 0 or idx in done:
            continue
        done.add(idx)
        name = m.material(idx).name
        if not name.startswith("env_"):
            continue
        key = name[4:]
        t = m.texture(name)
        offset, h, w, n = [int(v[0]) for v in (t.adr, t.height, t.width, t.nchannel)]
        image = m.tex_data[offset : offset + h * w * n].reshape(h, w, n)
        a, b, c = g.size
        gx, gy, gz = g.pos
        u = np.linspace(-a, a, w, dtype=np.float32)[None, :]
        v = np.linspace(b, -b, h, dtype=np.float32)[:, None]
        shade = np.full((h, w), 0.984, np.float32)

        def shadow(dist, strength, reach):
            shade[:] *= 1 - strength * np.exp(-np.maximum(0, dist) / reach)

        def rect(dx, dy, rx, ry, strength, reach):
            d = np.hypot(np.maximum(0, np.abs(dx) - rx), np.maximum(0, np.abs(dy) - ry))
            shadow(d, strength, reach)

        if "wall" in key:
            z = gz + v
            shadow(1.85 - np.abs(u), 0.225, 0.255)
            shadow(z - 0.11, 0.24, 0.31)
            shadow(2.75 - z, 0.155, 0.37)
            shade *= 0.92 + 0.08 * np.exp(
                -(((z - 1.7) / 0.9) ** 2) - ((u + 0.2) / 1.8) ** 2
            )
            if key == "endwall_neg":
                rect(u - 0.635, z - 0.41, 0.992, 0.45, 0.38, 0.124)
                rect(u - 0.844, z - 1.572, 0.716, 0.308, 0.32, 0.142)
            if key == "endwall_pos":
                rect(u + 0.639, z - 0.41, 0.82, 0.45, 0.33, 0.161)
                rect(u + 0.592, z - 1.30, 0.49, 0.41, 0.105, 0.19)
                rect(u + 0.43, z - 1.01, 0.708, 0.035, 0.19, 0.021)
                for level in (1.173, 1.596):
                    rect(u + 0.592, z - level, 0.47, 0.02, 0.16, 0.082)
            if key == "sidewall_neg":
                rect(gx - u - 0.136, z - 1.067, 0.47, 1.068, 0.196, 0.072)
        elif key == "vinyl":
            x, y = gx + u, gy + v
            shadow(1.85 - np.abs(y), 0.36, 0.16)
            shadow(1.86 - np.abs(u), 0.36, 0.16)
            rect(x + 1.35, y - 0.635, 0.224, 0.992, 0.50, 0.109)
            rect(x - 1.885, y + 0.639, 0.224, 0.82, 0.50, 0.109)
            shade *= 1 - 0.087 * np.exp(-(((u / 0.60 + 0.5) % 1 - 0.5) ** 2) / 0.000035)
            shade *= 1 - 0.087 * np.exp(-(((v / 0.60 + 0.5) % 1 - 0.5) ** 2) / 0.000035)
        elif key.startswith(("counter", "rack")):
            x, y = gx + u, gy + v
            shadow((a - u if gx > 0 else a + u) - 0.03, 0.35, 0.124)
            for other in geoms:
                ox, oy, oz = other.pos
                rx, ry, rz = other.size
                tag = other.name[4:].rsplit("_", 1)[0]
                if not (abs(ox - gx) < a and abs(oy - gy) < b + 0.04):
                    continue
                if tag == "bottle" and abs(oz - ry - gz - c) < 0.002:
                    dist = np.hypot(x - ox, y - oy) - rx
                    shadow(dist, 0.58, 0.010)
                    shadow(dist, 0.28, 0.045)
                elif tag == "bin" and abs(oz - ry - gz - c) < 0.003:
                    rect(x - ox, y - oy, rz, rx, 0.52, 0.011)
                    rect(x - ox, y - oy, rz, rx, 0.31, 0.060)
                elif (
                    tag in ("foot", "service_unit", "rail", "upright")
                    and abs(oz - gz) <= rz + c + 0.002
                ):
                    rect(x - ox, y - oy, rx, ry, 0.6, 0.021)
        else:
            shadow(a - np.abs(u), 0.11, 0.014)
            shadow(b - np.abs(v), 0.174, 0.023)
            shadow(v + b, 0.15, 0.126)
            if key == "door":
                shadow(b - v, 0.22, 0.051)
                rect(u, v - 0.278, 0.064, 0.005, 0.21, 0.014)
            if key == "entry":
                rect(u - 0.326, v + 0.013, 0.035, 0.075, 0.22, 0.021)
            if key == "frosted":
                shade *= 0.94 + 0.044 * np.cos(11 * u + 4 * v)
        shade += rng.standard_normal((h, w), dtype=np.float32) * 0.004
        image[:, :, :3] = np.clip(shade * 255, 0, 255).astype(np.uint8)[:, :, None]
    return m
