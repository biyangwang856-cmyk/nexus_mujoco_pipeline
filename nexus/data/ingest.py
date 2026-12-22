"""Reconstruct physical episode evidence from verified LeRobot v3 commands."""
from copy import copy
from dataclasses import asdict, replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import AcceptanceReport, EpisodeBundle, SceneSpec, SkillPlan, TaskSpec
from nexus.core.errors import PhysicalFailure, SceneGateError, ValidationError
from nexus.core.registry import DEVICES, ROBOTS
from nexus.core.skill_registry import EpisodeEvidence, SkillRegistry
from nexus.planning.validator import bind_task
from nexus.runtime.acceptance import verify_episode
from nexus.runtime.runner import _observe
from nexus.scenes.compiler import SceneCompiler
from . import reader
from .lerobot_v3 import write_json
from .lineage import _digest


def _validate_channels(asset, state_names, action_names):
    errors = []
    for field, actual, expected in (("observation.state", state_names, asset.state_names),
                                    ("action", action_names, asset.action_names)):
        if tuple(actual) == expected:
            continue
        indices = {name: i for i, name in enumerate(actual)}
        missing = [name for name in expected if name not in indices]
        extra = [name for name in actual if name not in expected]
        moved = [f"{name}: expected {i}, got {indices[name]}" for i, name in enumerate(expected)
                 if name in indices and indices[name] != i]
        errors.append(f"{field}: missing={missing}, extra={extra}, reordered={moved}")
    if errors:
        raise ValidationError(f"{asset.id} channel mismatch: " + "; ".join(errors))


def _timing(dataset_dir, asset, info):
    features = info["features"]
    _validate_channels(asset, features["observation.state"]["names"], features["action"]["names"])
    if info["robot_type"] != asset.id:
        raise ValidationError(f"Dataset robot {info['robot_type']} differs from {asset.id}")
    path = dataset_dir / "control-spec.json"
    if not path.is_file():
        return "at_observation"
    control = json.loads(path.read_bytes())
    _validate_channels(asset, control["observation_fields"], control["action_fields"])
    if control["robot"] != asset.id or control["fps"] != info["fps"]:
        raise ValidationError("control-spec.json robot or fps differs from dataset")
    timing = control["action_timing"]
    if timing not in ("at_observation", "next_interval"):
        raise ValidationError(f"Unknown action timing: {timing}")
    return timing


def _placements(scene, values, seed):
    if values is None:
        if seed < 0 and scene.layout.get("mode") == "random_region":
            raise ValidationError("Random layouts require episodes_poses.json or a recorded scene seed")
        return scene
    if not isinstance(values, dict) or set(values) != {obj.name for obj in scene.objects}:
        raise ValidationError("Expected exactly one pose per scene object")
    for name, pose in values.items():
        if not isinstance(pose, list) or len(pose) not in (3, 7):
            raise ValidationError(f"Expected xyz or xyz+wxyz for {name}")
    layout = dict(scene.layout, mode="fixed", jitter_xy={},
                  positions=scene.layout.get("positions", {}) | values)
    return replace(scene, layout=layout)


def _spans(plan, frames, meta, skills):
    """Find successive measured postconditions without assuming skill names or durations."""
    start = 0
    spans = []
    for step in plan.steps[:-1]:
        skill = skills.get(step["skill"])()
        params = {k: v for k, v in step.items() if k != "skill"}
        end = next((stop for stop in range(start + 1, len(frames))
                    if skill.verify(EpisodeEvidence(frames[start:stop], meta), **params)), len(frames))
        spans.append((start, end))
        start = end
    if plan.steps:
        spans.append((start, len(frames)))
    return spans


def _poses(model, data):
    initial = copy(data)
    mj.mj_forward(model, initial)
    return {model.body(i).name: [*initial.xpos[i].tolist(), *initial.xquat[i].tolist()]
            for i in model.jnt_bodyid[model.jnt_type == mj.mjtJoint.mjJNT_FREE]}


class PhysicsReplay:
    """One model and a continuous clock shared by import and retargeting."""

    def __init__(self, scene, asset, task, fps, xml, meta, *, recording=None):
        self.scene, self.asset, self.fps = scene, asset, fps
        self.task = bind_task(task, scene) if task else None
        self.xml, self.meta = xml, meta
        self.frames = []
        adapter = ROBOTS.get(asset.adapter)
        if recording is None:
            self.model = mj.MjModel.from_xml_path(str(xml))
            self.data = mj.MjData(self.model)
            self.robot = adapter(self.model, self.data, lambda: None)
        else:
            self.model, self.data = recording.model, recording.data
            # Building an adapter initializes servo targets. Keep the native initial state intact.
            self.robot = adapter(self.model, copy(self.data), lambda: None)
        model = self.model
        if mj.mjtEq.mjEQ_WELD in model.eq_type:
            raise SceneGateError("Recording contains a weld")
        self.stride = round(1 / (fps * model.opt.timestep))
        if not np.isclose(self.stride * model.opt.timestep, 1 / fps, rtol=0, atol=1e-12):
            raise ValidationError(f"Physics timestep must divide the {fps} Hz recording period")
        self.actions = [model.actuator(name).id for name in asset.action_names]
        self.states = model.jnt_qposadr[[model.joint(name).id for name in asset.state_names]]
        self.poses = _poses(model, self.data)
        params = task.params if task else {}
        self.devices = {name: DEVICES.get(info["device"])(model, self.data, name, info, params)
                        for name, info in meta["instruments"].items() if info.get("device")}

    def observe(self, phase, action):
        if (self.data.warning.number.any() or not np.isfinite(self.data.qpos).all()
                or not np.isfinite(self.data.qvel).all()):
            raise PhysicalFailure(f"Unstable simulation at {self.data.time} s")
        frame = _observe(self.model, self.data, self.robot, phase, self.states)
        frame["action"] = action.tolist()
        frame["devices"] = {name: device.observe() for name, device in self.devices.items()}
        self.frames.append(frame)

    def step(self, action, *, before=False):
        self.data.ctrl[self.actions] = action
        if before:
            self.observe("replay", action)
        if self.devices:
            for _ in range(self.stride):
                mj.mj_step(self.model, self.data)
                for device in self.devices.values():
                    device.step(self.model, self.data, self.data.time)
        else:
            mj.mj_step(self.model, self.data, nstep=self.stride)
        if not before:
            self.observe("replay", action)

    def bundle(self, instruction, *, checks=None, details=None):
        task, frames = self.task, self.frames
        plan = SkillPlan(task.id, task.steps, "task", params=task.params, goal=task.goal) if task else (
            SkillPlan(self.scene.id, [], "file"))
        skills = SkillRegistry()
        spans = _spans(plan, frames, self.meta, skills)
        for call, (start, end) in zip(plan.steps, spans, strict=True):
            for i in range(start, end):
                frames[i]["phase"] = call["skill"]
        report = verify_episode(task, plan, frames, self.meta, spans, skills, fps=self.fps)
        results = self.meta["gates"].copy()
        for group in (checks or {}, report.checks):
            for key, passed in group.items():
                results[key] = results.get(key, True) and passed
        acceptance = AcceptanceReport(all(results.values()), results, report.details | (details or {}))
        return EpisodeBundle(self.xml, self.asset.id, instruction, frames, tuple(self.meta["cameras"]),
                             acceptance, self.fps, self.asset.state_names, self.asset.action_names)


def _replay(dataset, scene, asset, task, compiler, root, row, record, poses, timing):
    data = dataset["data"].slice(row["dataset_from_index"], row["length"])
    actions = np.asarray(data["action"].to_pylist())
    states = np.asarray(data["observation.state"].to_pylist())
    fps = dataset["info"]["fps"]
    seed = record["seed"] if record else -1
    recording = None
    if scene.layout.get("recording"):
        if timing != "next_interval" or poses is not None or len(dataset["episodes"]) != 1:
            raise ValidationError("Expected a single next_interval recording with its native initial state")
        recording = ROBOTS.get(asset.adapter).open_recording(dataset["root"], actions, states, fps)
        xml, meta = recording.xml, recording.meta
    else:
        if (poses is None and seed >= 0 and scene.layout.get("mode") == "random_region"
                and record["scene_hash"] != _digest(asdict(scene))):
            raise ValidationError("Recorded seed belongs to a different scene. Supply episodes_poses.json")
        xml, meta = compiler.compile(_placements(scene, poses, seed), root, max(0, seed),
                                     recorded=record["randomization"] if seed >= 0 else None)
    replay = PhysicsReplay(scene, asset, task, fps, xml, meta, recording=recording)
    initial = np.empty(mj.mj_stateSize(replay.model, mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(replay.model, replay.data, initial, mj.mjtState.mjSTATE_INTEGRATION)
    np.save(root / "initial_state.npy", initial, allow_pickle=False)
    if recording:
        checks, details = recording.integrate(replay.observe)
    else:
        for action in actions:
            replay.step(action, before=timing == "next_interval")
        checks = {"stable": not replay.data.warning.number.any()}
        details = {"physics_steps": len(actions) * replay.stride}
    error = np.asarray([f["state"] for f in replay.frames]) - states
    details["max_state_error"] = float(np.abs(error).max())
    episode = replay.bundle(row["tasks"][0], checks=checks, details=details)
    with (root / "physics.jsonl").open("w", encoding="utf-8") as log:
        for frame in episode.frames:
            log.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
    return episode, replay.poses


def ingest_dataset(dataset_dir: Path, robot_id: str, scene: SceneSpec, output: Path, *,
                   poses_path: Path | None = None, task: TaskSpec | None = None,
                   assets: AssetRegistry | None = None) -> dict:
    dataset_dir, output = Path(dataset_dir).resolve(), Path(output)
    dataset = reader.read_dataset(dataset_dir)
    dataset["root"] = dataset_dir
    assets = assets or AssetRegistry()
    asset = assets.get(robot_id)
    if asset.kind != "robot" or scene.robot != robot_id:
        raise ValidationError(f"Expected registered scene robot {scene.robot}, got {robot_id}")
    timing = _timing(dataset_dir, asset, dataset["info"])
    if task:
        if task.robot != robot_id or task.scene not in (None, scene.id):
            raise ValidationError(f"Task {task.id} does not match scene {scene.id}")
        if task.steps:
            SkillRegistry().validate_plan(SkillPlan(task.id, task.steps, "task", goal=task.goal),
                                          scene, assets, asset.capabilities, task)
    path = Path(poses_path) if poses_path else dataset_dir / "episodes_poses.json"
    poses = json.loads(path.read_bytes()) if poses_path or path.is_file() else None
    count = len(dataset["episodes"])
    if poses is not None:
        if isinstance(poses, dict) and set(poses) == set(map(str, range(count))):
            poses = [poses[str(i)] for i in range(count)]
        if not isinstance(poses, list) or len(poses) != count or None in poses:
            raise ValidationError("episodes_poses.json must supply all episode indices")
    if (output / "ingested.json").exists() or (output / "episodes").exists():
        raise FileExistsError(f"Ingest output already exists in {output}")
    compiler = SceneCompiler(assets)
    rows, entries = [], []
    for index, (row, record) in enumerate(zip(dataset["episodes"], dataset["lineage"], strict=True)):
        folder = Path("episodes") / f"{index:06d}"
        root = output / folder
        root.mkdir(parents=True)
        entry = dict(episode_index=index, seed=record["seed"] if record else -1, instruction=row["tasks"][0])
        try:
            episode, initial = _replay(dataset, scene, asset, task, compiler, root, row, record,
                                       poses[index] if poses is not None else None, timing)
        except (SceneGateError, PhysicalFailure) as error:
            rows.append(dict(**entry, accepted=False, replayed=False, checks={"stable": False},
                             failure_reason=str(error)))
            entries.append(dict(**entry, accepted=False))
            continue
        result = episode.acceptance
        rows.append(dict(**entry, replayed=True, **asdict(result)))
        entries.append(dict(**entry, accepted=result.accepted, poses=initial,
                            scene_xml=str(episode.scene_xml.relative_to(output)
                                          if episode.scene_xml.is_relative_to(output) else episode.scene_xml),
                            physics=str(folder / "physics.jsonl"), initial_state=str(folder / "initial_state.npy")))
    accepted = sum(row["accepted"] for row in rows)
    report = dict(acceptance_scope="task" if task else "physics_replay",
                  total_episodes=count, replayed=sum(r["replayed"] for r in rows), accepted=accepted,
                  acceptance_rate=accepted / count, episodes=rows)
    write_json(output / "ingested.json", dict(source_dataset=str(dataset_dir), robot=robot_id,
               scene=asdict(scene), task=asdict(task) if task else None, fps=dataset["info"]["fps"],
               action_timing=timing, episodes=entries))
    write_json(output / "replay_report.json", report)
    return report
