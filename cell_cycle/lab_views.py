"""Optional fixed laboratory cameras and stage-specific close-ups."""

import numpy as np


CAMERAS = {
    "wide": ((1.585, 0.717, 1.835), (0.245, -0.071, 1.13), 42),
    "take": ((0.27, -0.138, 1.047), (0.395, -0.01, 0.911), 50),
    "side2": ((0.192, -0.025, 1.14), (0.505, -0.069, 0.981), 79),
    "hands": ((0.115, 0.013, 1.28), (0.445, -0.017, 1.051), 53),
    "drop": ((0.498, -0.215, 0.995), (0.397, -0.148, 0.896), 28),
    "well": ((0.292, 0.079, 0.929), (0.389, 0.041, 0.863), 29),
    "pick": ((0.193, 0.096, 1.17), (0.431, -0.003, 0.974), 42),
    "place": ((0.205, 0.038, 1.13), (0.432, -0.062, 0.922), 36),
    "push": ((0.256, 0.009, 1.009), (0.395, -0.145, 0.897), 19),
    "seat": ((0.181, 0.026, 1.269), (0.45, -0.247, 0.96), 48),
    "pump": ((0.295, -0.075, 1.154), (0.562, -0.401, 1.03), 36),
    "hydraulic": ((0.643, -0.921, 1.19), (0.56, -0.405, 1.035), 36),
    "die": ((0.418, -0.222, 1.103), (0.605, -0.32, 1.041), 28),
    "rear": ((0.752, -0.288, 1.054), (0.608, -0.333, 1.038), 29),
    "valve": ((0.305, -0.206, 0.954), (0.51, -0.329, 0.886), 27),
    "product": ((0.521, -0.263, 0.962), (0.392, -0.245, 0.868), 27),
    "release": ((0.208, -0.126, 1.141), (0.494, -0.321, 0.97), 40),
    "finish": ((0.244, -0.18, 1.14), (0.545, -0.308, 0.949), 45),
}
DETAILS = [
    "take",
    "pick",
    "place",
    "place",
    "push",
    "place",
    "hands",
    "hands",
    "place",
    "push",
    "seat",
    "side2",
    "pump",
    "release",
    "finish",
]


def mount(spec):
    for name, (position, target, fovy) in CAMERAS.items():
        z = np.subtract(position, target)
        z /= np.linalg.norm(z)
        x = np.cross((0, 0, 1), z)
        x /= np.linalg.norm(x)
        spec.worldbody.add_camera(
            name="lab_" + name, pos=position, fovy=fovy, xyaxes=(*x, *np.cross(z, x))
        )


def detail_camera(num, seconds, duration):
    # Coverage cuts only in the individual clips. Both continuous films stay fixed.
    cuts = {
        2: [(2.65, "rack")],
        3: [(0, "rack"), (1.32, "place"), (4.6, "push")],
        4: [(2.27, "rack"), (5.1, "place"), (8.0, "drop")],
        5: [(0, "place"), (2.78, "push"), (5.85, "place")],
        6: [(0.12, "rack"), (2.45, "place"), (5.23, "drop"), (8.35, "pick")],
        7: [(3.15, "well"), (4.15, "hands")],
        8: [(2.75, "push"), (4.05, "hands")],
        9: [(1.25, "rack"), (3.26, "place"), (5.32, "push")],
        10: [(0, "place"), (1.67, "push"), (4.18, "place")],
        11: [
            (0, "pick"),
            (duration - 11.4, "drop"),
            (duration - 8.0, "seat"),
            (duration - 3.6, "rear"),
        ],
        12: [(0, "rear"), (2.1, "side2"), (7.55, "take"), (12.25, "side2")],
        13: [
            (0, "side2"),
            (duration - 19.9, "hydraulic"),
            (duration - 16.0, "pump"),
            (duration - 11.7, "die"),
            (duration - 8.4, "pump"),
            (duration - 5.4, "hydraulic"),
        ],
        14: [(0, "pump"), (5.37, "release"), (7.2, "valve"), (11.35, "pump")],
        15: [
            (0, "release"),
            (3.25, "rear"),
            (duration - 5.26, "seat"),
            (duration - 1.86, "product"),
        ],
    }
    name = DETAILS[num - 1]
    for at, view in cuts.get(num, []):
        if seconds >= at:
            name = view
    return name
