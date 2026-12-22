"""Reject nonphysical initial scenes before planning any motion."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from nexus.core.errors import SceneGateError, ValidationError
from nexus.core.registry import ROBOTS


class SceneGates:
    @staticmethod
    def verify(scene_xml: Path, scene_meta: dict | Path) -> dict:
        meta = scene_meta if isinstance(scene_meta, dict) else json.loads(Path(scene_meta).read_text())
        model = mj.MjModel.from_xml_path(str(scene_xml))
        if (not np.allclose(model.opt.gravity, [0, 0, -9.81], atol=1e-5)
                or model.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY):
            raise SceneGateError("Require Earth gravity")
        if mj.mjtEq.mjEQ_WELD in model.eq_type:
            raise SceneGateError("Scene contains a weld")
        free = {int(model.jnt_bodyid[i]) for i in np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)}
        if any(model.body(name).id not in free for name in meta.get("objects", {})):
            raise SceneGateError("Every manipulable object needs a free joint")
        if any(model.body_gravcomp[i] or model.body_mass[i] <= 0 for i in free):
            raise SceneGateError("Free objects must have mass and no gravity compensation")
        data = mj.MjData(model)
        adapter = ROBOTS.get(meta["adapter"])
        adapter.initialize(model, data)
        mj.mj_forward(model, data)
        if any(c.dist < -.001 for c in data.contact):
            raise SceneGateError("Deep initial interpenetration")
        initial = data.xpos.copy()
        if not .00001 <= model.opt.timestep <= .01:
            raise SceneGateError("Invalid simulation timestep")
        mj.mj_step(model, data, nstep=round(.4 / model.opt.timestep))
        mj.mj_forward(model, data)
        if np.any(data.warning.number) or not np.isfinite(data.qpos).all() or data.time < .39:
            raise SceneGateError("Unstable scene during settle")
        supported = set()
        for contact in data.contact:
            for geom, other in (contact.geom, contact.geom[::-1]):
                root = model.body_rootid[model.geom_bodyid[geom]]
                name = model.body(root).name
                obj = meta.get("objects", {}).get(name, {})
                support = obj.get("support", meta.get("support", "table"))
                support = meta.get("instrument_supports", {}).get(name, support)
                if model.geom(other).name == support and contact.efc_address >= 0:
                    supported.add(root)
        for i in free:
            name = model.body(i).name
            if (i not in supported or np.linalg.norm(data.xpos[i] - initial[i]) > .01
                    or np.linalg.norm(data.cvel[i]) > .05):
                raise SceneGateError(f"{name} did not settle stably on its support")
        robot = adapter(model, data, lambda: None)
        _check_reachability(robot, data, meta)
        return dict(gravity=True, no_weld=True, no_interpenetration=True, stable=True, reachable=True)


def _target(data, info, ref):
    """Resolve physical addresses from the forwarded model, never cached positions."""
    frame = data.site(ref["site"]) if "site" in ref else data.body(ref.get("body", info["body"]))
    return frame.xpos + frame.xmat.reshape(3, 3) @ np.asarray(ref.get("offset", [0, 0, 0]))


def _check_reachability(robot, data, meta):
    for name, info in (meta["objects"] | meta["instruments"]).items():
        sites = info["sites"]
        if name in meta["objects"] and "grip_point" not in sites:
            sites = {"grip_point": {}, **sites}
        for key, ref in (*sites.items(), *info["controls"].items()):
            address = ref.get("site", ref.get("body", info["body"]))
            try:
                point = _target(data, info, ref)
            except KeyError as error:
                raise ValidationError(f"{name}.{key}: missing model address {address}") from error
            try:
                robot.ik(point)
            except ValueError as error:
                raise SceneGateError(f"{name}.{key} ({address}): IK failed at {point.tolist()}: {error}") from error
