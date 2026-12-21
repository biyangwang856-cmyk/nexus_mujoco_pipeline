"""Execute registered skills on one continuous MuJoCo clock."""
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from nexus.plugins import load_plugin
from nexus.core.contracts import EpisodeBundle, SceneSpec, SkillPlan
from nexus.core.skill_registry import ExecutionContext, SkillRegistry
from nexus.robots.franka_panda import FrankaPandaAdapter
from nexus.scene_builder.compiler import SceneCompiler
from .acceptance import verify_episode


def _observe(model, data, robot, phase, state_indices):
    # mj_step integrates positions after computing contact forces. Recompute on a
    # copy so all observed quantities share the timestamp without disturbing dynamics.
    sample = copy(data)
    mj.mj_forward(model, sample)
    body_names = [model.body(i).name for i in range(model.nbody)]
    wrench = np.empty(6)
    contacts = []
    for i, contact in enumerate(sample.contact):
        mj.mj_contactForce(model, sample, i, wrench)
        names = [body_names[model.geom_bodyid[g]] if model.geom_bodyid[g] else model.geom(g).name
                 for g in contact.geom]
        contacts.append((*names, float(wrench[0])))
    return dict(time=sample.time, phase=phase, qpos=sample.qpos.tolist(), ctrl=sample.ctrl.tolist(),
                state=sample.qpos[state_indices].tolist(), action=sample.ctrl.tolist(),
                positions={name: sample.xpos[i].tolist() for i, name in enumerate(body_names) if name},
                contacts=contacts, tcp=sample.site("panda_tcp").xpos.tolist(), finger_bodies=robot.finger_bodies,
                finger_opening=[float(sample.joint(f"panda_finger_joint{i}").qpos[0]) for i in (1, 2)])


class EpisodeRunner:
    def __init__(self, compiler=None, skills=None):
        self.compiler = compiler or SceneCompiler()
        self.skills = skills or SkillRegistry()

    def run(self, scene: SceneSpec, plan: SkillPlan, output: Path, seed: int = 0) -> EpisodeBundle:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        asset = self.compiler.assets.get(scene.robot)
        self.skills.validate_plan(plan, scene, asset.capabilities)
        (output / "plan.json").write_text(json.dumps(asdict(plan), indent=2, ensure_ascii=False) + "\n")
        if scene.plugin:
            plugin = load_plugin(scene.plugin)
            bundle = plugin.run_episode(scene, plan, output, seed)
        else:
            bundle = self._execute(scene, plan, output, seed)
        (output / "acceptance.json").write_text(json.dumps(asdict(bundle.acceptance), indent=2) + "\n")
        return bundle

    def _execute(self, scene, plan, output, seed):
        if scene.robot != "franka_panda":
            raise ValueError(f"No controller for {scene.robot}. Supply a scene plugin.")
        xml, meta = self.compiler.compile(scene, output, seed, plan)
        model = mj.MjModel.from_xml_path(str(xml))
        data = mj.MjData(model)
        stride = round(.02 / model.opt.timestep)
        if not np.isclose(stride * model.opt.timestep, .02):
            raise ValueError("Physics timestep must divide the 50 Hz recording period")
        joint_ids = model.actuator_trnid[:, 0]
        indices = model.jnt_qposadr[joint_ids]
        state_names = tuple(model.joint(i).name for i in joint_ids)
        action_names = tuple(model.actuator(i).name for i in range(model.nu))
        frames, spans = [], []
        ticks = 0
        phase = "settle"

        def record():
            nonlocal ticks
            ticks += 1
            if ticks % stride == 0:
                if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                    raise RuntimeError(f"Unstable simulation in {phase}")
                frames.append(_observe(model, data, robot, phase, indices))

        robot = FrankaPandaAdapter(model, data, record)
        ctx = ExecutionContext(robot, model, data, {**meta, "params": plan.params})
        robot.wait(.2)
        for call in plan.steps:
            phase = call["skill"]
            start = len(frames)
            params = {k: v for k, v in call.items() if k != "skill"}
            self.skills.get(phase)().execute(ctx, **params)
            spans.append((start, len(frames)))
        phase = "settled"
        robot.wait(.4)
        with (output / "physics.jsonl").open("w") as log:
            for frame in frames:
                log.write(json.dumps(frame, allow_nan=False) + "\n")
        report = verify_episode(scene, plan, frames, meta, spans, self.skills)
        return EpisodeBundle(xml, scene.robot, plan.instruction or scene.description or plan.goal,
                             frames, robot.camera_names, report, 50, state_names, action_names)
