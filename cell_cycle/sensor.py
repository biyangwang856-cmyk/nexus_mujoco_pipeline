"""Fixed RGB/depth camera and tabletop tripod from the demonstration."""

from math import atan2, cos, hypot, pi, sin
from xml.etree.ElementTree import SubElement


def _vec(values):
    return " ".join(f"{v:.10g}" for v in values)


def add_sensor(world, asset):
    """Add a 97 mm stereo bar. Local -Y faces the work, +Z points up."""
    for name, rgb, gloss, shine in (
        ("alloy", ".68 .71 .74", ".74", ".58"),
        ("chrome", ".89 .91 .92", ".96", ".80"),
        ("gunmetal", ".29 .32 .35", ".50", ".46"),
        ("rubber", ".033 .038 .044", ".10", ".20"),
        ("glass", ".015 .021 .030", ".46", ".82"),
        ("lens", ".084 .128 .161", ".87", ".91"),
        ("iris", ".032 .046 .062", ".60", ".86"),
        ("glint", ".43 .54 .62", ".94", ".84"),
    ):
        SubElement(
            asset,
            "material",
            name="rgbd_" + name,
            rgba=rgb + " 1",
            specular=gloss,
            shininess=shine,
        )

    base = (0.620, 0.202, 0.850)
    height = 0.132
    target = (0.426, -0.030, 0.880)
    dx, dy = target[0] - base[0], target[1] - base[1]
    yaw = atan2(dx, -dy)
    pitch = atan2(base[2] + height - target[2], hypot(dx, dy))
    stand = SubElement(
        world,
        "body",
        name="rgbd_tripod",
        pos=_vec(base),
        axisangle=_vec((0, 0, 1, yaw)),
    )
    head = SubElement(
        stand,
        "body",
        name="rgbd_bar",
        pos=_vec((0, 0, height)),
        axisangle=_vec((1, 0, 0, pitch)),
    )
    SubElement(
        head,
        "camera",
        name="station_rgb",
        fovy="53",
        pos="0 -.013 0",
        xyaxes="-1 0 0 0 0 1",
    )

    def part(parent, kind, mat, size, pos=None, *, ends=None, axis=None, contact=False):
        attrs = dict(
            type=kind, material="rgbd_" + mat, size=_vec(size), group="2", mass="0"
        )
        if not contact:
            attrs.update(contype="0", conaffinity="0")
        if pos is not None:
            attrs["pos"] = _vec(pos)
        if ends:
            attrs["fromto"] = _vec(ends)
        if axis:
            attrs["zaxis"] = _vec(axis)
        SubElement(parent, "geom", attrs)

    # Flat front window inside a bright, capsule-shaped machined bezel.
    def shell(y, radius, depth, mat, contact=False):
        half = 0.037
        part(head, "box", mat, (half, depth, radius), (0, y, 0), contact=contact)
        for x in (-half, half):
            part(
                head,
                "cylinder",
                mat,
                (radius, depth),
                (x, y, 0),
                axis=(0, 1, 0),
                contact=contact,
            )

    shell(0, 0.0116, 0.0100, "alloy", True)
    shell(0.0099, 0.0109, 0.0004, "gunmetal")
    shell(0.0104, 0.0103, 0.0003, "alloy")
    shell(-0.0101, 0.0110, 0.0005, "chrome")
    shell(-0.0107, 0.0099, 0.0003, "glass")
    # Two stereo apertures and the inner projector and colour lens.
    for x, radius in (
        (-0.038, 0.00355),
        (-0.009, 0.00395),
        (0.009, 0.0037),
        (0.038, 0.00355),
    ):
        for i, (factor, mat) in enumerate(
            (
                (1, "gunmetal"),
                (0.88, "rubber"),
                (0.72, "lens"),
                (0.55, "iris"),
                (0.37, "glass"),
            )
        ):
            part(
                head,
                "cylinder",
                mat,
                (radius * factor, 0.00008),
                (x, -0.01108 - 0.00016 * i, 0),
                axis=(0, 1, 0),
            )
        part(head, "sphere", "glint", (0.00043,), (x + 0.00083, -0.01180, 0.00125))
    for x in (-0.036, 0.036):
        part(
            head,
            "cylinder",
            "gunmetal",
            (0.00125, 0.00024),
            (x, 0.0108, 0),
            axis=(0, 1, 0),
        )
        part(head, "box", "rubber", (0.0008, 0.0001, 0.00018), (x, 0.01105, 0))

    # Ball head, threaded neck and side locking screw.
    for z, radius, half, mat in (
        (0.084, 0.0101, 0.007, "alloy"),
        (0.091, 0.0103, 0.0007, "chrome"),
        (0.096, 0.0084, 0.0045, "alloy"),
        (0.1005, 0.0078, 0.0008, "gunmetal"),
        (0.107, 0.00265, 0.0065, "chrome"),
        (0.115, 0.0078, 0.0018, "gunmetal"),
        (0.118, 0.0104, 0.0014, "alloy"),
        (0.120, 0.0098, 0.0009, "rubber"),
    ):
        part(
            stand,
            "cylinder",
            mat,
            (radius, half),
            (0, 0, z),
            contact=z in (0.084, 0.096, 0.107, 0.118),
        )
    part(stand, "sphere", "gunmetal", (0.0053,), (0, 0, 0.112))
    part(
        stand, "cylinder", "chrome", (0.0018,), ends=(0.009, 0, 0.085, 0.014, 0, 0.085)
    )
    part(
        stand, "cylinder", "rubber", (0.0044,), ends=(0.014, 0, 0.085, 0.016, 0, 0.085)
    )
    part(
        stand, "cylinder", "chrome", (0.0015,), ends=(0.016, 0, 0.085, 0.0163, 0, 0.085)
    )

    for i in range(3):
        angle = -0.26 + 2 * pi * i / 3
        x, y = cos(angle), sin(angle)
        top = (0.006 * x, 0.006 * y, 0.081)
        foot = (0.050 * x, 0.050 * y, 0.0052)
        part(stand, "cylinder", "alloy", (0.00435,), ends=top + foot, contact=True)
        part(stand, "sphere", "rubber", (0.0052,), foot, contact=True)
        part(
            stand,
            "cylinder",
            "gunmetal",
            (0.0046,),
            ends=top + (0.011 * x, 0.011 * y, 0.0724),
        )

    # Plug under the left end of the housing and a cable swept behind the legs.
    part(stand, "box", "rubber", (0.0049, 0.0034, 0.010), (-0.035, 0.004, 0.111))
    part(stand, "cylinder", "rubber", (0.0028, 0.0037), (-0.035, 0.004, 0.098))
    controls = (
        (-0.035, 0.004, 0.097),
        (-0.035, 0.004, 0.019),
        (-0.051, 0.013, 0.00165),
        (-0.051, 0.061, 0.00165),
    )
    last = controls[0]
    for i in range(1, 17):
        t = i / 16
        s = 1 - t
        weights = (s**3, 3 * s * s * t, 3 * s * t * t, t**3)
        point = tuple(
            sum(w * p[a] for w, p in zip(weights, controls)) for a in range(3)
        )
        part(stand, "capsule", "rubber", (0.00165,), ends=last + point)
        last = point
    part(stand, "capsule", "rubber", (0.00165,), ends=last + (-0.051, 0.200, 0.00165))
