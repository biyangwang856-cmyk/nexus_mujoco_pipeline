"""Accept one instruction and produce one complete shared-workbench recording."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from qwen_backend import QwenAPI
from render_shared_bench import VIEWS
from shared_bench_plan import GOALS, INSTRUCTION, compile_workflow
from shared_bench_run import run
from shared_bench_scene import build_scene
from task_plan import validate


SOURCES = (
    "shared_bench.py", "shared_bench_plan.py", "shared_bench_run.py", "shared_bench_scene.py",
    "render_shared_bench.py", "task_plan.py", "lab_contracts.py", "lab_scene.py", "advanced_lab_scene.py",
    "lab_runner.py", "advanced_lab_runner.py", "lab_acceptance.py", "lab_vacuum.py", "mujoco_runner.py",
    "vendor/antigravity/controller.py", "vendor/antigravity/plant.py", "vendor/antigravity/render_run.py",
    "vendor/antigravity/finemanip_control.py",
)


def record_code(project, folder):
    for name in SOURCES:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / name, path)


def render_views(project, scene, episode):
    logs = episode / "render-logs"
    logs.mkdir()
    environment = os.environ.copy()
    device = environment.get("GENIE_EGL_GPU")
    if device is not None:
        environment["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        environment["MUJOCO_EGL_DEVICE_ID"] = device
    processes = {}
    for view in VIEWS:
        with (logs / f"{view}.log").open("w", encoding="utf-8") as stream:
            processes[view] = subprocess.Popen(
                [sys.executable, str(project/"render_shared_bench.py"), str(scene), str(episode), view],
                stdout=stream, stderr=subprocess.STDOUT, env=environment,
            )
    failures = [view for view, proc in processes.items() if proc.wait() != 0]
    if failures:
        raise RuntimeError(f"Rendering failed for {', '.join(failures)}. See {logs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", default=INSTRUCTION)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reuse-plan", type=Path, help="Execute a previously validated plan with fresh physics")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "plan"
    if args.reuse_plan:
        shutil.copytree(args.reuse_plan, evidence)
        recorded = json.loads((evidence/"validated-plans.json").read_text(encoding="utf-8"))
        plans = [validate(plan, [goal]) for plan, goal in zip(recorded, GOALS, strict=True)]
    else:
        plans = compile_workflow(QwenAPI(), args.instruction, evidence)
    record_code(project, output/"source")
    scene = build_scene(project, plans, output/"scene")
    episode = output/"episode"
    audit = run(scene, plans, episode)
    if not audit["success"]:
        raise SystemExit(f"Workflow halted. Evidence preserved at {episode / 'workflow-acceptance.json'}.")
    render_views(project, scene, episode)
    print(episode / "videos")


if __name__ == "__main__":
    main()
