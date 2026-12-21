"""Native MSK-110 finishes. Call once on the compiled model before building the renderer."""

import numpy as np


def _pixels(m, name):
    tex = m.tex(name)
    h, w, n = int(tex.height[0]), int(tex.width[0]), int(tex.nchannel[0])
    start = int(tex.adr[0])
    return m.tex_data[start : start + h * w * n].reshape(h, w, n)[..., :3]


def _window(x, a, b, spread):
    return 0.5 * (np.tanh((x - a) / spread) - np.tanh((x - b) / spread))


def _finish(h, w):
    """Bake strip lights and the dark bench into the existing cylindrical UVs."""
    u = (np.arange(w)[None, :] + 0.5) / w
    v = (np.arange(h)[:, None] + 0.5) / h
    rng = np.random.default_rng(110)
    # A cylindrical mirror sweeps the room twice. Slim dark gaps separate
    # luminaires, cabinets and windows. The maps are fixed in object space.
    x = (2 * u + 0.014 * np.sin(2 * np.pi * u) + 0.003 * np.sin(2 * np.pi * v)) % 1
    level = np.interp(
        x,
        [
            0,
            0.052,
            0.100,
            0.16,
            0.256,
            0.328,
            0.372,
            0.475,
            0.55,
            0.65,
            0.721,
            0.779,
            0.848,
            0.923,
            1,
        ],
        [115, 168, 81, 53, 129, 155, 58, 128, 181, 95, 66, 123, 184, 72, 115],
    )
    for left, right, blur, gain in (
        (0.064, 0.114, 0.011, -47),
        (0.130, 0.139, 0.005, 92),
        (0.194, 0.219, 0.005, 137),
        (0.238, 0.258, 0.007, 71),
        (0.301, 0.350, 0.012, -40),
        (0.357, 0.396, 0.009, -26),
        (0.407, 0.442, 0.012, 52),
        (0.456, 0.493, 0.006, 186),
        (0.529, 0.565, 0.010, -63),
        (0.627, 0.645, 0.005, 137),
        (0.693, 0.731, 0.007, -36),
        (0.759, 0.812, 0.008, 59),
        (0.827, 0.847, 0.005, 124),
        (0.895, 0.955, 0.009, -47),
        (0.963, 0.974, 0.006, 89),
    ):
        level += gain * _window(x, left, right, blur)
    level *= 1 - 0.20 * np.exp(-v / 0.11) - 0.17 * np.exp(-(1 - v) / 0.060)
    level += rng.normal(0, 1.25, (h, 1)) + rng.normal(0, 0.95, (h, w))
    cool = _window(x, 0.155, 0.311, 0.042) + _window(x, 0.735, 0.909, 0.064)
    warm = _window(x, 0.525, 0.682, 0.045)
    color = (
        level[..., None] + cool[..., None] * [-8, 0, 8] + warm[..., None] * [7, 2, -5]
    )
    # The platen uses planar UVs on the top face and a shared strip on
    # its edges. Low frequencies keep the rounded corners continuous.
    horizon = v - 0.10 * np.sin(2 * np.pi * u + 0.1)
    sheet = (
        162
        + 21 * np.cos(4 * np.pi * u - 0.9)
        - 64 * _window(u, 0.008, 0.165, 0.041)
        + 45 * _window(u, 0.239, 0.313, 0.047)
        + 45 * _window(u, 0.686, 0.886, 0.069)
        - 52 * _window(u, 0.521, 0.558, 0.026)
        - 49 * _window(horizon, 0.69, 0.96, 0.075)
        + 24 * _window(horizon, 0.11, 0.19, 0.066)
        + rng.normal(0, 2.1, (h, 1))
        + rng.normal(0, 1.15, (h, w))
    )
    return color, sheet[..., None] * [0.965, 0.982, 1.0]


def apply_chrome(m):
    """Update only the four MSK-110 metal materials and their RGB maps."""
    polish = _pixels(m, "press_polish_map")
    etch = _pixels(m, "press_engraving_map")
    sheet = _pixels(m, "press_sheet_map")
    # The factory artwork differs from the polish map only at its lettering.
    # Recover the original antialiased stencil without a font or image library.
    rgb, plate = _finish(*polish.shape[:2])
    diffuse = np.clip(rgb, 0, 255).round().astype(np.uint8)
    if not np.array_equal(polish, diffuse):
        stencil = np.clip((polish.astype(float) - etch).mean(axis=2) / 45.0, 0, 1)
        etch[:] = np.clip(rgb * (1 - 0.82 * stencil[..., None]), 0, 255).round()
        polish[:] = diffuse
    sheet[:] = np.clip(plate, 0, 255).round()
    for name, tint, spec, gloss, fill in (
        ("press_chrome", (0.93, 0.95, 0.96), 0.94, 0.88, 0.157),
        ("press_engraving", (0.96, 0.97, 0.98), 0.85, 0.81, 0.159),
        ("press_sheet", (0.90, 0.92, 0.94), 0.84, 0.68, 0.080),
        ("press_steel", (0.53, 0.56, 0.59), 0.88, 0.71, 0.034),
    ):
        mat = m.mat(name)
        mat.rgba[:3] = tint
        mat.specular[0] = spec
        mat.shininess[0] = gloss
        mat.emission[0] = fill
