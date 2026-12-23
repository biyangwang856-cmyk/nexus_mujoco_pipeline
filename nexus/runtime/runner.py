"""Execute registered skills on one continuous MuJoCo clock."""
from copy import copy
from dataclasses import asdict, replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from nexus.core.registry import DEVICES, ROBOTS
from nexus.core.errors import PhysicalFailure, ValidationError
from nexus.core.contracts import EpisodeBundle, Lineage, SceneSpec, SkillPlan, TaskSpec
from nexus.core.skill_registry import ExecutionContext, SkillRegistry
from nexus.data.lineage import build_lineage
from nexus.planning.validator import bind_task
from nexus.scenes.compiler import SceneCompiler
from .acceptance import verify_episode


_SCALAR_JOINTS = {int(mj.mjtJoint.mjJNT_SLIDE): "slide", int(mj.mjtJoint.mjJNT_HINGE): "hinge"}


def _state_channels(model, action_names):
    # Direct servos expose joint positions. A tendon or site transmission ID
    # indexes a different table, so use actuator lengths for those models.
    ids = model.actuator_trnid[:, 0]
    direct = np.isin(model.actuator_trntype, [mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT])
    if direct.all() and len(set(ids)) == model.nu and all(model.jnt_type[i] in _SCALAR_JOINTS for i in ids):
        return model.jnt_qposadr[ids], tuple(model.joint(i).name or f"joint_{i}" for i in ids)
    return None, tuple(f"{name}_length" for name in action_names)


def _observe(model, data, robot, phase, state_indices):
    # mj_step integrates positions after computing contact forces. Recompute on a
    # copy so all observed quantities share the timestamp without disturbing dynamics.
    sample = copy(data)
    mj.mj_forward(model, sample)
    body_names = [model.body(i).name for i in range(model.nbody)]
    wrench = np.empty(6)
    contacts = []
    min_contact_dist = 0.0
    worst_penetration_pair = None
    for i, contact in enumerate(sample.contact):
        mj.mj_contactForce(model, sample, i, wrench)
        names = [body_names[model.geom_bodyid[g]] if model.geom_bodyid[g] else model.geom(g).name
                 for g in contact.geom]
        contacts.append((*names, float(wrench[0])))
        if contact.dist < min_contact_dist:
            min_contact_dist = float(contact.dist)
            worst_penetration_pair = list(names)
    joints = {model.joint(i).name or f"joint_{i}": i for i, kind in enumerate(model.jnt_type)
              if kind in _SCALAR_JOINTS}
    joint_vals = {name: float(sample.qpos[model.jnt_qposadr[i]]) for name, i in joints.items()}
    joint_ranges = {name: model.jnt_range[i].tolist() for name, i in joints.items() if model.jnt_limited[i]}
    joint_limit_excess = 0.0
    for name, (lo, hi) in joint_ranges.items():
        val = joint_vals[name]
        if val < lo:
            joint_limit_excess = max(joint_limit_excess, float(lo - val))
        elif val > hi:
            joint_limit_excess = max(joint_limit_excess, float(val - hi))
    external_force_max = float(max(
        np.max(np.abs(sample.qfrc_applied)) if sample.qfrc_applied.size else 0.0,
        np.max(np.abs(sample.xfrc_applied)) if sample.xfrc_applied.size else 0.0,
    ))
    warnings_count = int(np.sum(sample.warning.number))
    state = sample.actuator_length if state_indices is None else sample.qpos[state_indices]
    measurements = robot.observe(sample)
    if "tcp" in measurements:
        measurements["ee_pos"] = measurements["tcp"]
    return dict(
        time=sample.time, phase=phase, qpos=sample.qpos.tolist(), ctrl=sample.ctrl.tolist(),
        state=state.tolist(), action=sample.ctrl.tolist(), contacts=contacts,
        min_contact_dist=min_contact_dist, max_penetration_m=max(0.0, -min_contact_dist),
        worst_penetration_pair=worst_penetration_pair, warnings=warnings_count,
        external_force_max=external_force_max, joint_limit_excess=joint_limit_excess,
        positions={name: sample.xpos[i].tolist() for i, name in enumerate(body_names) if name},
        orientations={name: sample.xquat[i].tolist() for i, name in enumerate(body_names) if name},
        sites={name: sample.site_xpos[i].tolist() for i in range(model.nsite) if (name := model.site(i).name)},
        joints=joint_vals,
        joint_axes={name: sample.xaxis[i].tolist() for name, i in joints.items()},
        joint_types={name: _SCALAR_JOINTS[model.jnt_type[i]] for name, i in joints.items()},
        joint_bodies={name: body_names[model.jnt_bodyid[i]] for name, i in joints.items()},
        joint_ranges=joint_ranges,
        finger_bodies=tuple(robot.finger_bodies), thumb_bodies=tuple(robot.thumb_bodies),
        opposing_bodies=tuple(robot.opposing_bodies), **measurements,
    )


class EpisodeRunner:
    def __init__(self, compiler=None, skills=None):
        self.compiler = compiler or SceneCompiler()
        self.skills = skills or SkillRegistry()

    def run(self, scene: SceneSpec, plan: SkillPlan, output: Path, seed: int = 0,
            *, task: TaskSpec | None = None, compiled: tuple[Path, dict] | None = None,
            lineage: Lineage | None = None) -> EpisodeBundle:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        asset = self.compiler.assets.get(scene.robot)
        source = task or plan
        if task is not None:
            task = bind_task(task, scene)
        self.skills.validate_plan(plan, scene, self.compiler.assets, asset.capabilities, task=task)
        (output / "plan.json").write_text(json.dumps(asdict(plan), indent=2, ensure_ascii=False) + "\n")
        xml, meta = compiled if compiled is not None else self.compiler.compile(
            scene, output, seed, randomization=task.randomization if task else {})
        adapter = ROBOTS.get(asset.adapter)
        model = mj.MjModel.from_xml_path(str(xml))
        data = mj.MjData(model)
        stride = round(.02 / model.opt.timestep)
        if not np.isclose(stride * model.opt.timestep, .02, rtol=0, atol=1e-12):
            raise ValidationError("Physics timestep must divide the 50 Hz recording period")
        action_names = tuple(model.actuator(i).name or f"actuator_{i}" for i in range(model.nu))
        indices, state_names = _state_channels(model, action_names)
        if asset.state_names:
            indices = model.jnt_qposadr[[model.joint(name).id for name in asset.state_names]]
        actions = [model.actuator(name).id for name in asset.action_names]
        devices = {name: DEVICES.get(info["device"])(model, data, name, info, plan.params)
                   for name, info in meta["instruments"].items() if info.get("device")}
        frames, spans, controls = [], [], []
        phase = "settle"

        def record():
            controls.append(data.ctrl.copy())
            for device in devices.values():
                device.step(model, data, data.time)
            if len(controls) % stride == 0:
                if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                    raise PhysicalFailure(f"Unstable simulation in {phase}")
                frame = _observe(model, data, robot, phase, indices)
                if actions:
                    frame["action"] = data.ctrl[actions].tolist()
                frame["devices"] = {name: device.observe() for name, device in devices.items()}
                frames.append(frame)

        robot = adapter(model, data, record)
        ctx = ExecutionContext(robot, model, data, {**meta, "params": plan.params}, devices=devices)
        robot.wait(.2)
        for call in plan.steps:
            phase = call["skill"]
            start = len(frames)
            params = {k: v for k, v in call.items() if k != "skill"}
            self.skills.get(phase)().execute(ctx, **params)
            spans.append((start, len(frames)))
        phase = "settled"
        robot.wait(.4)
        np.save(output / "controls.npy", controls, allow_pickle=False)
        with (output / "physics.jsonl").open("w") as log:
            for frame in frames:
                log.write(json.dumps(frame, allow_nan=False) + "\n")
        report = verify_episode(task, plan, frames, meta, spans, self.skills)
        (output / "acceptance.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
        if lineage is None:
            lineage = build_lineage(source.instruction, source, scene, self.compiler.assets,
                                    meta["seed"], plan.planner, meta["randomization"])
        else:
            lineage = replace(lineage, seed=meta["seed"], randomization=meta["randomization"])
        return EpisodeBundle(xml, scene.robot, lineage.instruction, frames,
                             tuple(scene.cameras or robot.camera_names), report, 50,
                             asset.state_names or state_names, asset.action_names or action_names,
                             lineage=lineage)
