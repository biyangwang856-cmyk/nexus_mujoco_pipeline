"""Reject nonphysical initial scenes before planning any motion."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np


class SceneGates:
    @staticmethod
    def verify(scene_xml: Path, scene_meta: dict | Path) -> dict:
        meta = scene_meta if isinstance(scene_meta, dict) else json.loads(Path(scene_meta).read_text())
        model = mj.MjModel.from_xml_path(str(scene_xml))
        if (not np.allclose(model.opt.gravity, [0, 0, -9.81], atol=1e-5)
                or model.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY):
            raise ValueError("Require Earth gravity")
        if mj.mjtEq.mjEQ_WELD in model.eq_type:
            raise ValueError("Scene contains a weld")
        free = {int(model.jnt_bodyid[i]) for i in np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)}
        if any(model.body(name).id not in free for name in meta.get("objects", {})):
            raise ValueError("Every manipulable object needs a free joint")
        if any(model.body_gravcomp[i] or model.body_mass[i] <= 0 for i in free):
            raise ValueError("Free objects must have mass and no gravity compensation")
        data = mj.MjData(model)
        if meta.get("robot") == "franka_panda":
            from nexus.robots.franka_panda import initialize
            initialize(model, data)
        mj.mj_forward(model, data)
        if any(c.dist < -.001 for c in data.contact):
            raise ValueError("Deep initial interpenetration")
        initial = data.xpos.copy()
        if not .00001 <= model.opt.timestep <= .01:
            raise ValueError("Invalid simulation timestep")
        mj.mj_step(model, data, nstep=round(.4 / model.opt.timestep))
        mj.mj_forward(model, data)
        if np.any(data.warning.number) or not np.isfinite(data.qpos).all() or data.time < .39:
            raise ValueError("Unstable scene during settle")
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
                raise ValueError(f"{name} did not settle stably on its support")
        return dict(gravity=True, no_weld=True, no_interpenetration=True, stable=True)
