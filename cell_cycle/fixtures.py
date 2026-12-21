"""Fixed fixtures for the 112.7 s real-robot recording. Dimensions here are mm."""

from math import pi, sin, cos
from xml.etree.ElementTree import SubElement as add

import numpy as np
from PIL import Image

# Body, Y, outer radius, axial envelope, insertion and outward normal sign.
SLOTS = [
    ("assembly_cup", 66, 9.600, 2.20, 5.8, -1),
    ("white_disc", 34, 8.000, 0.30, 5.0, -1),
    ("metal_spacer", 2, 8.000, 0.35, 5.0, -1),
    ("closing_cup", -30, 10.208, 2.61, 6.1, 1),
]
RESERVE = ["small_pale_disc", "box_disc", "dished_ring"]
TRAY_X = {"blue": 355, "red": 444}
TOP = 902
SLOT_X = 520
PAD = (397, -148, 877.4)
DISH = (389, 41, 852.4)


def fmt(v):
    return " ".join(f"{x:.13g}" for x in v)


def mm(v):
    return fmt(np.asarray(v) * 0.001)


def place(world, name, pos, quat=(1, 0, 0, 0)):
    body = world.find(f'body[@name="{name}"]')
    body.set("pos", mm(pos))
    body.set("quat", fmt(quat))


def geom(body, name, xyz, dims, mat, *, kind="box", visual=False, **attrs):
    if visual:
        attrs.update(contype="0", conaffinity="0", group="2", mass="0")
    else:
        attrs.update(
            priority="2",
            solref=".0015 1",
            solimp=".995 .999 .00004",
            friction=".68 .001 .00002",
        )
    size = mm(np.array(dims) * 0.5) if kind == "box" else mm(dims)
    return add(
        body,
        "geom",
        type=kind,
        name=name,
        material=mat,
        pos=mm(xyz),
        size=size,
        **attrs,
    )


def site(body, name, xyz):
    add(body, "site", name=name, pos=mm(xyz), size=".00045", group="4", rgba="0 0 0 0")


def materials(asset, dest):
    # A tile of stippled expanded foam. UVs are in physical units.
    rng = np.random.default_rng(198)
    grain = rng.normal(0, 7.0, (512, 512))
    for s, w in [(2, 5), (4, 4), (8, 3)]:
        grain += rng.normal(0, w, (512 // s, 512 // s)).repeat(s, 0).repeat(s, 1)
    v = np.clip(grain + 195, 0, 255).astype("uint8")
    Image.fromarray(np.stack([v, v, v], axis=-1)).save(dest / "foam.png")
    add(asset, "texture", type="2d", name="foam_grain", file="foam.png")
    add(
        asset,
        "material",
        name="foam",
        texture="foam_grain",
        texuniform="true",
        texrepeat="13 13",
        specular=".06",
        shininess=".08",
    )
    for name, rgba, spec, shine in [
        ("tape", ".058 .058 .066 1", ".43", ".36"),
        ("eps_edge", ".72 .737 .74 1", ".10", ".1"),
        ("liner", ".22 .24 .26 1", ".14", ".16"),
        ("blue", ".045 .53 .84 .43", ".55", ".46"),
        ("red", ".77 .106 .067 .50", ".54", ".46"),
        ("blue_trim", ".035 .48 .82 1", ".57", ".48"),
        ("red_trim", ".78 .10 .055 1", ".58", ".48"),
        ("fluid", ".65 .82 .87 .60", ".95", ".64"),
        ("steel_tray", ".47 .50 .53 1", ".8", ".48"),
        ("marker", " .93 .93 .91 1", ".05", ".09"),
    ]:
        add(asset, "material", name=name, rgba=rgba, specular=spec, shininess=shine)


def magazine(world):
    # The lower base stops below the deepest recess. The cheeks and bridges
    # tile the upper slab around each cut, so no invisible solid fills a slot.
    rack = add(world, "body", name="foam_magazine", pos=mm((SLOT_X, 0, 850)))
    geom(rack, "foam_core", (10, -22, 22), (82, 252, 44), "foam")
    prev = 104
    for idx, (name, y, radius, thick, depth, sign) in enumerate(SLOTS, 1):
        half = radius + 0.5
        gap = thick + 0.095
        prefix = f"slot_{idx}"
        geom(
            rack,
            prefix + "_bridge",
            (10, (prev + y + half) / 2, 48),
            (82, prev - y - half, 8),
            "foam",
        )
        prev = y - half
        for label, edge, inner in [("near", -31, -gap / 2), ("far", 51, gap / 2)]:
            geom(
                rack,
                prefix + "_" + label,
                ((inner + edge) / 2, y, 48),
                (abs(edge - inner), 2 * half, 8),
                "foam",
            )
        if name.endswith("cup"):
            geom(
                rack,
                prefix + "_floor",
                (0, y, 48 - depth / 2),
                (gap, 2 * half, 8 - depth),
                "liner",
            )
        else:
            # Two tangential contacts form a shallow V to prevent free rolling.
            geom(
                rack,
                prefix + "_floor",
                (0, y, 47.7 - depth / 2),
                (gap, 2 * half, 7.4 - depth),
                "liner",
            )
            for j, angle in enumerate([-0.38, 0.38]):
                geom(
                    rack,
                    prefix + f"_seat_{j}",
                    (
                        0,
                        y + (radius + 0.5) * sin(angle),
                        52 - depth + radius - (radius + 0.5) * cos(angle),
                    ),
                    (gap, 3, 1),
                    "liner",
                    euler=fmt((angle, 0, 0)),
                )
        # Each shell is defined from its back face, flat sheets from their midplane.
        origin = -sign * thick / 2 if name.endswith("cup") else 0.0
        z = TOP - depth + radius + 0.012
        c = np.sqrt(0.5)
        place(world, name, (SLOT_X + origin, y, z), (c, 0, sign * c, 0))
        site(rack, prefix + "_pick", (0, y, z - 850 + radius - 2.2))
        site(rack, prefix + "_entry", (0, y, z - 850 + radius + 10))
    geom(rack, "end_block", (10, (-148 + prev) / 2, 48), (82, 148 + prev, 8), "foam")
    for i in range(10):
        geom(
            rack,
            f"foam_laminate_{i}",
            (10, -22, 2.3 + 4.2 * i),
            (82.21, 252.22, 0.49),
            "eps_edge",
            visual=True,
        )
    for i, (y, width) in enumerate(
        [(49.8, 18), (18.2, 19), (-14, 18), (-46, 21), (-86, 22)]
    ):
        for side, x in [("front", -31.26), ("back", 51.26)]:
            geom(
                rack,
                f"strap_{i}_{side}",
                (x, y, 26),
                (0.36, width, 52),
                "tape",
                visual=True,
            )
        # Tape stops short of each slot. Visual strip stays outside the cavity.
        for side, x0, x1 in [("a", -31.45, -2), ("b", 2, 51.45)]:
            geom(
                rack,
                f"strap_{i}_{side}",
                ((x1 + x0) / 2, y, 52.12),
                (x1 - x0, width, 0.24),
                "tape",
                visual=True,
            )
    return rack


def assembly_pad(world):
    x, y, z = PAD
    pad = add(world, "body", name="assembly_block", pos=mm((x, y, 850)))
    geom(pad, "pad_foam", (0, 0, 13.45), (48, 54, 26.9), "foam")
    geom(pad, "pad_face", (0, 0, 27.15), (48, 54, 0.5), "tape")
    for i, (cy, dy) in enumerate([(-25, 4), (0, 15), (25, 4)]):
        for j, x0 in enumerate((-24.16, 24.16)):
            geom(
                pad,
                f"pad_tape_{i}_{j}",
                (x0, cy, 13.55),
                (0.32, dy, 27.1),
                "tape",
                visual=True,
            )
        geom(pad, f"pad_tab_{i}", (-28, cy, 0.14), (8, dy, 0.28), "tape", visual=True)
    for i, cy in enumerate((-27.18, 27.18)):
        geom(
            pad, f"pad_side_{i}", (0, cy, 13.55), (48, 0.36, 27.1), "tape", visual=True
        )
    for k in range(4):
        p = k * pi / 2
        geom(
            pad,
            f"pad_registration_{k}",
            (15 * cos(p), 15 * sin(p), 27.411),
            (2.8, 12, 0.02),
            "marker",
            visual=True,
            euler=fmt((0, 0, p)),
        )
    site(pad, "assembly_target", (0, 0, z - 850))


def trays(world):
    for col, x in TRAY_X.items():
        y = -18 if col == "blue" else -45
        b = add(world, "body", name=col + "_organizer", pos=mm((x, y, 850)))
        edge = col + "_trim"
        floor = geom(b, col + "_floor", (0, 0, 0.8), (29, 85.6, 1.6), col)
        if col == "blue":
            floor.attrib.update(solref=".002 1", solimp=".95 .99 .0001")
        for i, s in enumerate((-1, 1)):
            geom(b, col + f"_wall_{i}", (s * 13.75, 0, 9.05), (1.5, 85.6, 14.9), col)
        for i, cy in enumerate((-42, -14, 14, 42)):
            geom(b, col + f"_partition_{i}", (0, cy, 9.05), (26, 1.6, 14.9), col)
        for i, cy in enumerate((28, 0, -28)):
            p = f"{col}_{i}"
            # Separate transparent snap-on lids, forming two real supports for the tweezers.
            geom(b, p + "_lid", (0, cy, 17.05), (29.5, 27.75, 1.10), col)
            geom(b, p + "_tab", (-15.25, cy, 15.65), (1.3, 10, 2.4), edge, visual=True)
            geom(
                b,
                p + "_pin",
                (14.68, cy, 16.36),
                (0.76, 8.6),
                edge,
                kind="cylinder",
                euler="1.570796327 0 0",
                visual=True,
            )
            for j, a in enumerate((-1, 1)):
                geom(
                    b,
                    p + f"_rib_{j}",
                    (0, cy + a * 12.6, 17.63),
                    (27, 1.2, 0.09),
                    edge,
                    visual=True,
                )
            for j, a in enumerate((-1, 1)):
                geom(
                    b,
                    p + f"_side_rib_{j}",
                    (13.5 * a, cy, 17.63),
                    (1, 26.5, 0.09),
                    edge,
                    visual=True,
                )
            site(b, p + "_bin", (0, cy, 1.6))
            if col == "blue":
                place(world, RESERVE[i], (x, y + cy, 851.61 + (0.15 if i < 2 else 0)))
    # Tool along local X with the jaws pointing away from the operator.
    place(
        world,
        "tweezers",
        (341.098, -10.993, 872.12),
        (0.9866655, 0.000737, 0.010453, -0.162423),
    )
    site(world, "tweezer_return", (391, -28, 871.0))


def liquid_well(world):
    x, y, z = DISH
    b = add(world, "body", name="liquid_well", pos=mm((x, y, 850)))
    geom(b, "well_base", (0, 0, 0.35), (11.7, 0.35), "steel_tray", kind="cylinder")
    for i, t in enumerate(np.arange(40) * 2 * pi / 40):
        geom(
            b,
            f"well_rim_{i}",
            (11.23 * cos(t), 11.23 * sin(t), 1.83),
            (0.95, 1.81, 2.44),
            "steel_tray",
            euler=fmt((0, 0, t)),
        )
    geom(
        b,
        "meniscus",
        (0, 0, 1.55),
        (10.73, 0.85),
        "fluid",
        kind="cylinder",
        visual=True,
    )
    site(b, "aspirate_surface", (0, 0, z - 850))


def add_fixtures(world, asset, dest):
    materials(asset, dest)
    magazine(world)
    assembly_pad(world)
    trays(world)
    liquid_well(world)
