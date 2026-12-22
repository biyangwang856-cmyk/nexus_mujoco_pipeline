"""Deterministic per-seed layout samples. All coordinates are world metres."""
import numpy as np

from nexus.core.errors import SceneGateError, ValidationError


def default_table() -> dict:
    return {"pos": [.4, 0, -.025], "size": [.6, .5, .025]}


def region_xy(layout):
    region = np.asarray(layout.get("region_xy"), dtype=float)
    if region.shape == (4,):
        region = region.reshape(2, 2)
    if region.shape != (2, 2) or not np.isfinite(region).all() or np.any(region[:, 0] >= region[:, 1]):
        raise ValidationError("Invalid placement region_xy, expected [[xmin,xmax],[ymin,ymax]]")
    return region


def place(layout, objects, instruments, surface_z, rng, seed):
    """Draw a fresh placement, rejecting a colliding sample before simulation."""
    clearance = float(layout.get("min_clearance_m", 0))
    if not np.isfinite(clearance) or clearance < 0:
        raise ValidationError("Invalid placement clearance")
    randomize = layout.get("mode", "fixed") == "random_region"
    region = region_xy(layout) if randomize else None
    positions = layout.get("positions", {})
    placed = []
    for name, info in (objects | instruments).items():
        if randomize and name in objects:
            point = rng.uniform(region[:, 0], region[:, 1])
        else:
            point = np.array(positions.get(name), dtype=float)
            if point.shape not in ((2,), (3,), (7,)) or not np.isfinite(point).all():
                raise ValidationError(f"Supply layout.positions.{name} as xy, xyz or xyz+wxyz")
            if seed and name in layout.get("jitter_xy", {}):
                span = np.asarray(layout["jitter_xy"][name], dtype=float)
                point[:2] = np.round(point[:2] + rng.uniform(-span, span), 6)
        if name in objects:
            radius = np.linalg.norm(info["half_size"][:2])
            if any(np.linalg.norm(point[:2] - xy) < radius + r + clearance for xy, r in placed):
                raise SceneGateError(f"No collision-free placement for {name}")
            placed.append((point[:2], radius))
        if len(point) == 7:
            norm = np.linalg.norm(point[3:])
            if not norm:
                raise ValidationError(f"Zero quaternion for {name}")
            info["quat"] = (point[3:] / norm).tolist()
        z = float(point[2]) if len(point) >= 3 else info.get("rest_z", surface_z)
        info["pos"] = [*point[:2].tolist(), z]
