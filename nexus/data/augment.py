"""Object-relative retargeting of measured end-effector trajectories."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from nexus.assets.asset_registry import AssetRegistry
from nexus.batch.orchestrator import ordered_results, render_result
from nexus.core.contracts import SceneSpec, SkillPlan, TaskSpec
from nexus.core.errors import PhysicalFailure, SceneGateError, ValidationError
from nexus.scenes.compiler import SceneCompiler
from .exporter import LeRobotV3Writer
from .ingest import PhysicsReplay
from .lerobot_v3 import write_json
from .lineage import build_lineage


@dataclass(frozen=True)
class Transfer:
    close: int
    opened: int
    source: str
    target: str | None


def _touching(frame, bodies):
    return {other for a, b, force in frame["contacts"] if force > 0
            for body, other in ((a, b), (b, a)) if body in bodies}


def _nearest(frame, names, pos):
    return min(sorted(names), key=lambda name: np.linalg.norm(np.subtract(frame["positions"][name], pos)))


def _segments(frames, robot, names, fps):
    """Pair engagement edges with disengagement, ignoring the initial open command."""
    signal = robot.closing_sign * np.mean([np.asarray(f["ctrl"])[robot.gripper_actuators]
                                          for f in frames], axis=1)
    engaged = signal > (signal.max() + signal.min()) / 2
    edges = np.flatnonzero(engaged[1:] != engaged[:-1]) + 1
    transfers = []
    close = None
    for index in edges.tolist():
        if engaged[index]:
            close = index
        elif close is not None:
            held = frames[(close + index) // 2]
            touched = _touching(held, held["finger_bodies"]) & names
            source = _nearest(held, touched or names, held["ee_pos"])
            after = frames[min(len(frames) - 1, index + round(.2 * fps))]
            supports = _touching(after, {source}) & (names - {source})
            target = _nearest(after, supports, after["positions"][source]) if supports else None
            transfers.append(Transfer(close, index, source, target))
            close = None
    if not transfers or close is not None:
        raise PhysicalFailure("Expected complete tool close/open transitions")
    return transfers


def _transform(positions, rotations, original, sampled):
    """Compute T_new @ inv(T_old) @ T_ee with scalar-first quaternions."""
    before = Rotation.from_quat(original[3:], scalar_first=True)
    after = Rotation.from_quat(sampled[3:], scalar_first=True)
    delta = after * before.inv()
    return delta.apply(positions - original[:3]) + sampled[:3], delta * rotations


def _trajectory(frames, transfers, original, sampled):
    positions = np.asarray([frame["ee_pos"] for frame in frames])
    rotations = Rotation.from_quat([frame["ee_quat"] for frame in frames], scalar_first=True)
    result = positions.copy()
    orientation = rotations.as_quat(scalar_first=True)
    previous, start = None, 0

    def relative(name):
        if name is None:
            return positions, rotations
        return _transform(positions, rotations, original[name], sampled[name])

    def bridge(end, name, *, carry):
        nonlocal previous, start
        p0, r0 = relative(previous)
        p1, r1 = relative(name)
        window = slice(start, end + 1)
        # Use demonstrated horizontal progress for transport. This keeps the
        # vertical ascent in the source frame and the descent in the destination.
        xy = positions[window, :2]
        axis = xy[-1] - xy[0]
        if carry and axis @ axis > 1e-8:
            progress = (xy - xy[0]) @ axis / (axis @ axis)
            weight = np.maximum.accumulate(np.clip(progress, 0, 1))
        else:
            t = np.clip(np.linspace(0, 2, len(xy)), 0, 1)
            weight = t**3 * (10 - 15*t + 6*t*t)
        result[window] = p0[window] + weight[:, None] * (p1[window] - p0[window])
        delta = (r1[window] * r0[window].inv()).as_rotvec()
        blend = Rotation.from_rotvec(weight[:, None] * delta) * r0[window]
        orientation[window] = blend.as_quat(scalar_first=True)
        previous, start = name, end

    for event in transfers:
        bridge(event.close, event.source, carry=False)
        bridge(event.opened, event.target, carry=True)
    # The final withdrawal stays in the last destination's frame.
    final, rotation = relative(previous)
    result[start:] = final[start:]
    orientation[start:] = rotation[start:].as_quat(scalar_first=True)
    return result, orientation


def _execute(replay, frames, original):
    robot = replay.robot
    events = _segments(frames, robot, set(replay.poses), replay.fps)
    if not all(_transport_checks(frames, events, replay.fps).values()):
        raise PhysicalFailure("Demonstration lacks loaded transport or support evidence")
    xyz, quat = _trajectory(frames, events, original, replay.poses)
    arm = [replay.actions.index(i) for i in robot.arm_actuators]
    for frame, pos, rotation in zip(frames, xyz, quat, strict=True):
        action = np.array(frame["action"])
        action[arm] = robot.ik(pos, rotation)
        replay.step(action)
    return _transport_checks(replay.frames, events, replay.fps)


def _transport_checks(frames, events, fps):
    """Require sustained contact during free motion and support after disengagement."""
    checks = {}
    for i, event in enumerate(events, 1):
        path = []
        moved = False
        for frame in frames[event.close:event.opened]:
            contacts = _touching(frame, {event.source})
            fingers = set(frame["finger_bodies"])
            if not contacts or not contacts <= fingers or (len(fingers) == 2 and contacts != fingers):
                path.clear()
                continue
            path.append(frame["positions"][event.source])
            if len(path) >= 3 and np.linalg.norm(np.subtract(path[-1], path[0])) > .01:
                moved = True
                break
        checks[f"transport_{i}"] = moved
        after = frames[min(len(frames) - 1, event.opened + round(.2 * fps))]
        contacts = _touching(after, {event.source})
        checks[f"detached_{i}"] = not contacts.intersection(after["finger_bodies"])
        checks[f"support_{i}"] = event.target in contacts if event.target else bool(contacts)
    return checks


@dataclass(frozen=True)
class _Job:
    root: Path
    work: Path
    source: str
    demos: list[dict]
    scene: SceneSpec
    task: TaskSpec | None
    assets: AssetRegistry
    fps: int
    timing: str
    seed: int
    width: int
    height: int


def _sample(job, slot):
    seed = job.seed + slot
    entry = job.demos[slot % len(job.demos)]
    parent = f"{job.source}#ep{entry['episode_index']}"
    row = dict(slot=slot, seed=seed, parent_episode_id=parent)
    scene, task = job.scene, job.task
    asset = job.assets.get(scene.robot)
    with TemporaryDirectory(dir=job.work) as temp:
        try:
            xml, meta = SceneCompiler(job.assets).compile(scene, Path(temp), seed,
                                                         randomization=task.randomization if task else {})
            replay = PhysicsReplay(scene, asset, task, job.fps, xml, meta)
            row["poses"] = replay.poses
            with (job.root / entry["physics"]).open() as stream:
                frames = [json.loads(line) for line in stream]
            if job.timing == "next_interval":
                # Pair each measured pose with the command that produced it.
                frames = [dict(end, action=start["action"], ctrl=start["ctrl"])
                          for start, end in zip(frames, frames[1:])]
            checks = _execute(replay, frames, entry["poses"])
            episode = replay.bundle(entry["instruction"], checks=checks)
            row["checks"] = episode.acceptance.checks
            if not episode.acceptance.accepted:
                failed = [k for k, passed in row["checks"].items() if not passed]
                raise PhysicalFailure("Physical acceptance failed: " + ", ".join(failed))
        except (PhysicalFailure, SceneGateError) as error:
            return dict(**row, status="failed", failure_reason=str(error)), None
        episode.lineage = build_lineage(episode.instruction, task or SkillPlan(scene.id, [], "file"),
                                        scene, job.assets, seed, "augmentation", meta["randomization"], parent)
        return dict(**row, status="accepted"), render_result(episode, job.work / str(slot), job.width, job.height)


def augment_ingested(ingested_dir: Path, output: Path, *, samples: int, seed: int = 0,
                     workers: int = 1, width: int = 640, height: int = 480,
                     assets: AssetRegistry | None = None, extensions=()) -> dict:
    if min(samples, workers) < 1 or seed < 0:
        raise ValidationError("Expected positive samples/workers and a nonnegative seed")
    root, output = Path(ingested_dir), Path(output)
    manifest = json.loads((root / "ingested.json").read_bytes())
    assets = assets or AssetRegistry()
    scene = SceneSpec(**manifest["scene"])
    task = TaskSpec(**manifest["task"]) if manifest["task"] else None
    demos = [row for row in manifest["episodes"] if row["accepted"]]
    if not demos:
        raise ValidationError("No accepted demonstrations")
    if scene.layout.get("recording") or not scene.objects:
        raise ValidationError("Retargeting requires a composable scene with movable objects")
    if scene.layout.get("mode") != "random_region" and not scene.layout.get("jitter_xy"):
        workspace = assets.get(scene.robot).workspace
        if "region_xy" not in workspace:
            raise ValidationError("Define a sampling region in the scene or robot workspace")
        scene = replace(scene, layout=dict(scene.layout, mode="random_region", region_xy=workspace["region_xy"]))
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset"
    if dataset.exists() or (output / "augment_report.json").exists():
        raise FileExistsError(f"Augmentation output already exists in {output}")
    rows, failures = [], Counter()
    accepted = 0
    with TemporaryDirectory(dir=output) as temp, ExitStack() as stack:
        job = _Job(root, Path(temp), manifest["source_dataset"], demos, scene, task, assets,
                   manifest["fps"], manifest["action_timing"], seed, width, height)
        for row, result in ordered_results(partial(_sample, job), samples, workers, extensions):
            rows.append(row)
            if result is None:
                failures[row["failure_reason"]] += 1
                continue
            if not accepted:
                writer = stack.enter_context(LeRobotV3Writer(dataset))
            episode, rendered = result
            writer.add_episode(episode, rendered)
            row["episode_index"] = accepted
            accepted += 1
            for files in rendered.values():
                files["rgb"].unlink()
    report = dict(requested=samples, accepted=accepted, failed=samples - accepted,
                  acceptance_rate=accepted / samples, failure_reasons=dict(failures),
                  dataset=str(dataset) if accepted else None, episodes=rows)
    write_json(output / "augment_report.json", report)
    return report
