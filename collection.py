"""Standalone worker registered through the copied Genie Sim simulator adapter contract."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from genie_extensions import Registry
from lab_contracts import LAB_GOALS, LAB_PLAN_FIELDS
from lerobot_layout import DATASET_FORMAT, FILES_MANIFEST
from qwen_backend import QwenAPI
from task_plan import GOALS, ROBOT, SUPPORTED_ROBOTS, Unsupported, model_plan

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def finalize_dataset(output):
    files = []
    for file in sorted(output.rglob("*")):
        if file.is_file():
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append({"path": file.relative_to(output).as_posix(), "bytes": file.stat().st_size, "sha256": digest})
    write_json(output / FILES_MANIFEST, {"files": files})
    return {"dataset_format": DATASET_FORMAT, "official_reader_verified": True, "dataset_path": str(output),
            "files_manifest": FILES_MANIFEST}


def publish_episode(work, plant, instruction, audit, *, robot_id=ROBOT):
    from dataset import export_episode

    output = work / "dataset-v3-0"
    episode = work / "raw"
    export_episode(output, episode, plant, instruction, audit, robot_id=robot_id)
    reader = ROOT / "reader-env" / "bin" / "python"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "vendor/platform")]),
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}
    with (work / "reader.log").open("w", encoding="utf-8") as log:
        process = subprocess.run([str(reader), str(ROOT / "vendor/platform/verify_lerobot_reader.py"),
                                  str(output)], env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"Official LeRobot reader failed. See {work / 'reader.log'}")
    dataset_receipt = finalize_dataset(output)
    return {"raw": str(episode), "dataset": str(output),
            "reader_receipt": str(output / "official_loader_receipt.json"), "dataset_receipt": dataset_receipt}


def collect_with_mujoco(payload, on_native_job):
    job_id = uuid4().hex
    job = ROOT / "artifacts" / job_id
    job.mkdir(parents=True)
    on_native_job(job_id)
    result = {"job_id": job_id, "path": str(job), "status": "planning", "episodes": [], "attempts": []}
    status = job / "job.json"
    write_json(status, result)
    try:
        if not os.environ.get("GENIE_QWEN_CONFIG"):
            raise ValueError("Set GENIE_QWEN_CONFIG to the server Qwen credential file")
        api = QwenAPI()
        api.audit_directory = job
        api.receipts = job / "api-receipts.jsonl"
        goal_ids = payload.get("task_ids", list(GOALS))
        robot_id = payload.get("robot_id", ROBOT)
        instruction = payload["instruction"]
        result["instruction"] = instruction
        result["robot_id"] = robot_id
        try:
            plan = model_plan(api, instruction, goal_ids, job, robot_id=robot_id)
        except Unsupported as exc:
            previous = json.loads((job / "qwen-initial.json").read_text(encoding="utf-8"))["output"]
            if not isinstance(previous, dict) or previous.get("supported") is not True or exc.code not in {
                    "PLAN_INVALID", "SKILL_NOT_REGISTERED"}:
                raise
            plan = model_plan(api, instruction, goal_ids, job,
                              repair={"plan_error": exc.code, "evidence": exc.missing, "prior_plan": previous},
                              robot_id=robot_id)
        write_json(job / "plan.json", plan)
        result.update(status="prepared", goal=plan["goal"], requested=plan["count"])
        if payload["execute"]:
            execute_job(job, payload, result, plan, api)
    except Unsupported as exc:
        result.update(status="unsupported", code=exc.code, missing=exc.missing)
    except (OSError, ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
        result.update(status="failed", error=str(exc))
    write_json(status, result)
    return result


def execute_job(job, payload, result, plan, api):
    import mujoco

    from mujoco_runner import cameras_for, run_episode, scene_for
    from render_run import write_video
    import numpy as np

    goal = plan["goal"]
    layouts = payload["scenes"]
    if goal == "weigh_sample" or goal in LAB_GOALS:
        if "0" not in layouts:
            raise Unsupported("SCENE_UNAVAILABLE", [f"{goal} fixture layout 0"])
        layouts = ["0"]
    count = plan["count"]
    if plan["distinct_scenes"] and count > len(layouts):
        raise Unsupported("SCENE_QUOTA_UNSATISFIED", [f"{count} layouts requested, {len(layouts)} available"])
    reader = ROOT / "reader-env" / "bin" / "python"
    if not reader.exists():
        raise OSError("The isolated LeRobot v3 reader environment is unavailable")
    result.update(status="collecting", mujoco=mujoco.__version__)
    write_json(job / "job.json", result)
    sources = job / "source"
    sources.mkdir()
    for name in ("task_plan.py", "mujoco_runner.py", "dataset.py", "collection.py", "run.sh", "o6_hand.py",
                 "lab_contracts.py", "lab_runner.py", "lab_scene.py", "lab_acceptance.py",
                 "advanced_lab_runner.py", "advanced_lab_scene.py"):
        shutil.copy2(ROOT / name, sources / name)
    shutil.copytree(ROOT / "vendor", sources / "vendor", ignore=shutil.ignore_patterns("__pycache__"))
    approved = []
    replanned = False
    for sample in range(count):
        layout = layouts[0 if plan["repeat"] else sample % len(layouts)]
        for attempt in range(3):
            if attempt == 2 and not replanned:
                replanned = True
                previous = result["attempts"][-1]
                try:
                    candidate = model_plan(api, payload["instruction"], [goal], job,
                                           repair={"prior_steps": plan["steps"], "failed_attempt": previous})
                    if all(candidate.get(key) == plan.get(key) for key in
                           ("goal", "count", "distinct_scenes", "repeat", *LAB_PLAN_FIELDS)):
                        plan = candidate
                except (Unsupported, ValueError, RuntimeError) as exc:
                    result["replan_error"] = str(exc)
            if plan["repeat"] and approved:
                seed = approved[0][0]
            else:
                seed = 40 + 13 * sample + (0, 15, 47)[attempt]
            work = job / f"sample-{sample + 1:02d}-try-{attempt + 1}"
            work.mkdir()
            write_json(work / "executed-plan.json", plan)
            robot_id = plan.get("robot_id", payload.get("robot_id", ROBOT))
            scene = scene_for(ROOT / "assets", goal, layout, work, task_plan=plan, robot_id=robot_id)
            episode = work / "raw"
            plant, audit = run_episode(scene, plan, seed, episode)
            record = {"path": str(work), "seed": seed, "scene": layout, "physics_passed": audit["success"],
                      "error": audit["error"], "failed_checks": [name for name, ok in audit["checks"].items() if not ok]}
            result["attempts"].append(record)
            write_json(job / "job.json", result)
            if not audit["success"]:
                continue
            with np.load(episode / "trajectory.npz", allow_pickle=False) as raw:
                identity = hashlib.sha256(raw["qpos"].tobytes() + raw["applied_ctrl"].tobytes()).hexdigest()
                if any(identity == prior for _, prior in approved) != bool(plan["repeat"] and approved):
                    record["error"] = "Trajectory did not satisfy the requested repetition policy"
                    write_json(job / "job.json", result)
                    continue
                rows = [json.loads(line) for line in (episode / "physics.jsonl").read_text(encoding="utf-8").splitlines()]
                videos = [write_video(plant, raw, rows, episode / f"{camera}.mp4", camera, True,
                          resolution=(480, 360), shadows=False, interval=1, last_tick=len(rows)-1, overlay=False)
                          for camera in cameras_for(robot_id)]
            write_json(episode / "video-readback.json", videos)
            published = publish_episode(work, plant, payload["instruction"], audit, robot_id=robot_id)
            approved.append((seed, identity))
            result["episodes"].append({"scene": layout, "identity": identity, **published})
            write_json(job / "job.json", result)
            break
        else:
            result.update(status="partial" if approved else "failed", error="Physical attempt budget exhausted")
            return
    result.update(status="complete", dataset=result["episodes"][0]["dataset_receipt"])


def registry():
    extensions = Registry()
    extensions.handlers.pop("isaac_physx")
    extensions.scopes.pop("isaac_physx")
    extensions.register("mujoco", collect_with_mujoco, scope={"robot_ids": list(SUPPORTED_ROBOTS), "task_ids": list(GOALS),
                                                               "scenes": ["0", "1", "2", "3", "4"]})
    return extensions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instruction")
    parser.add_argument("--robot-id", default=ROBOT, choices=list(SUPPORTED_ROBOTS))
    parser.add_argument("--scene", action="append", choices=["0", "1", "2", "3", "4"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    payload = {"instruction": args.instruction, "robot_id": args.robot_id, "execute": not args.prepare_only}
    if args.scene:
        payload["scenes"] = args.scene
    extensions = registry()
    result = extensions.invoke("mujoco", payload, lambda key: print(json.dumps({"job_id": key}), flush=True))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result["status"] in {"complete", "prepared"} else 2


if __name__ == "__main__":
    sys.exit(main())
