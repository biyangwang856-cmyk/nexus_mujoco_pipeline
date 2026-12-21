"""Optional shallow, fixed entry channel in the assembly fixture, units in mm."""

from xml.etree import ElementTree as ET
import numpy as np


def cut(poly, normal, edge):
    keep = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        f, g = a @ normal - edge, b @ normal - edge
        if f >= 0:
            keep.append(a)
        if f * g < 0:
            keep.append(a + (b - a) * f / (f - g))
    return keep


def channel(root):
    """Rebuild only the top 3 mm of the fixture around a 6 mm diagonal slot."""
    b = root.find(".//body[@name='assembly_block']")
    if b.find("geom[@name='pad_face']") is None:
        return
    a = root.find("asset")
    u = np.array([1.0, -1.0]) / np.sqrt(2)
    v = np.array([1.0, 1.0]) / np.sqrt(2)
    square = list(
        np.array([[-24.0, -27.0], [24.0, -27.0], [24.0, 27.0], [-24.0, 27.0]])
    )
    pieces = [
        cut(square, v, 3.0),
        cut(square, -v, 3.0),
        cut(cut(cut(square, v, -3.0), -v, -3.0), u, -6.0),
    ]
    foam = b.find("geom[@name='pad_foam']")
    top = b.find("geom[@name='pad_face']")
    foam.attrib.update(pos="0 0 .0122", size=".024 .027 .0122")
    b.remove(top)
    for label, z0, z1, base in [("base", 24.4, 26.9, foam), ("cover", 26.9, 27.4, top)]:
        for i, poly in enumerate(pieces):
            name = f"pad_channel_{label}_{i}"
            vertex = " ".join(
                f"{k * 0.001:.12g}"
                for z in (z0, z1)
                for x, y in poly
                for k in (x, y, z)
            )
            ET.SubElement(a, "mesh", name=name, vertex=vertex)
            attrs = {
                k: v
                for k, v in base.attrib.items()
                if k not in ("type", "name", "size", "pos")
            }
            ET.SubElement(b, "geom", name=name, type="mesh", mesh=name, **attrs)


def liner(root):
    """Add the optional inner lip in the existing cap liner's contact model.

    This clearance is a modeling assumption, not a dimension from the video.
    A 0.17 mm annular lip is modeled by 32 convex faces. All four cell parts
    retain their original masses, degrees of freedom and visual meshes.
    """
    cup = root.find(".//body[@name='closing_cup']")
    if cup.find("geom[@name='inner_liner_00']") is not None:
        return
    radius = 8.75
    height = 1.85
    for i in range(32):
        theta = i * np.pi / 16
        r = radius + 0.085
        x, y = r * np.cos(theta), r * np.sin(theta)
        original = cup.find(f"geom[@name='case_liner_band_0_{i:02d}']")
        attrs = dict(original.attrib)
        attrs.update(
            name=f"inner_liner_{i:02d}",
            pos=f"{x * 0.001} {y * 0.001} {(0.220 + height * 0.5) * 0.001}",
            size=f".000085 .000878 {height * 0.0005}",
            euler=f"0 0.0 {theta}",
            contype="1",
            conaffinity="1",
            priority="1",
            solref=".00085 1",
            solimp=".99 .999 .00004",
        )
        ET.SubElement(cup, "geom", **attrs)
