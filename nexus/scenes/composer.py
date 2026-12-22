"""Choose a registered physical stage or describe a new tabletop layout."""
from hashlib import sha256

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import AssetSpec, SceneSpec, TaskSpec
from nexus.core.errors import ValidationError
from .layout import default_table, region_xy
from .scene_registry import SceneRegistry


def _half_size(asset: AssetSpec) -> tuple[float, float]:
    if "radius" in asset.footprint:
        return (asset.footprint["radius"],) * 2
    if "half_size" in asset.footprint:
        return tuple(asset.footprint["half_size"][:2])
    if asset.geometry.get("type") == "primitive":
        size = asset.geometry["size"]
        return tuple(size[:2]) if asset.geometry.get("shape", "box") in ("box", "ellipsoid") else (size[0],) * 2
    if asset.kind == "instrument":
        return (0., 0.)
    raise ValidationError(f"{asset.id}: supply footprint.half_size or footprint.radius for placement")


def _instruments(entries: list[AssetSpec], bounds: list) -> dict:
    (xmin, xmax), (ymin, ymax) = bounds
    xmid, ymid = (xmin + xmax) / 2, (ymin + ymax) / 2
    edges = [(xmid, ymax), (xmid, ymin), (xmin, ymid), (xmax, ymid),
             (xmin, ymax), (xmax, ymin), (xmax, ymax), (xmin, ymin)]
    positions, supports = {}, {}
    occupied = []
    # Reserve declared positions before assigning unplaced instruments to free edges.
    for asset in sorted(entries, key=lambda a: "pos" not in a.placement):
        dx, dy = _half_size(asset)
        placement = asset.placement
        candidates = [placement["pos"]] if "pos" in placement else edges
        for point in candidates:
            x, y = point[:2]
            if all(abs(x - px) >= dx + hx or abs(y - py) >= dy + hy for px, py, hx, hy in occupied):
                occupied.append((x, y, dx, dy))
                break
        else:
            raise ValidationError(f"{asset.id}: no free instrument placement, specify placement.pos")
        position = list(point)
        if len(position) == 2 and "z" in placement:
            position.append(placement["z"])
        if "stand" in placement:
            supports[asset.id] = {"type": placement["stand"]}
        positions[asset.id] = position
    return {"positions": positions, "supports": supports}


def compose_scene(task: TaskSpec, assets: AssetRegistry, scenes: SceneRegistry) -> tuple[SceneSpec, bool]:
    if task.scene is not None:
        return scenes.get(task.scene), True

    objects, instruments = set(task.objects), set(task.instruments)
    matches = [s for s in scenes.list() if s.robot == task.robot
               and objects <= {e.asset for e in s.objects}
               and instruments <= {e.asset for e in s.instruments}]
    if matches:
        return min(matches, key=lambda s: (len(s.entities), s.id)), True

    table = default_table()
    robot = assets.get(task.robot)
    if "region_xy" not in robot.workspace:
        raise ValidationError(f"{robot.id}: set workspace.region_xy to compose a scene")
    bounds = []
    for (low, high), center, half in zip(region_xy(robot.workspace), table["pos"], table["size"]):
        bounds.append([max(float(low), center - half), min(float(high), center + half)])
    if any(low >= high for low, high in bounds):
        raise ValidationError(f"{robot.id}: workspace does not overlap the table")

    # Leave an additional object width for approach beyond the collision radii.
    clearance = max((2 * max(_half_size(assets.get(name))) for name in objects), default=0.)
    layout = dict(mode="random_region", region_xy=bounds, min_clearance_m=clearance,
                  **_instruments([assets.get(name) for name in task.instruments], bounds))
    signature = ",".join(sorted(objects | instruments))
    scene_id = f"{task.robot}_{sha256(signature.encode()).hexdigest()[:12]}"
    scene = SceneSpec(id=scene_id, robot=task.robot, table=table, objects=task.objects,
                      instruments=task.instruments, layout=layout)
    return scene, False
