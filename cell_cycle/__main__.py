"""Replay and audit the 15-stage G2/O6 cell recording before producing LeRobot v3 data."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .source import digest, dump, verify

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "vendor/platform"


def verify_dataset(reader, output, work):
    from lerobot_layout import FILES_MANIFEST

    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(PLATFORM),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with (work / "reader.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [str(reader), str(PLATFORM / "verify_lerobot_reader.py"), str(output)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"LeRobot reader failed. See {work / 'reader.log'}")
    receipt = json.loads((output / "official_loader_receipt.json").read_bytes())
    info = json.loads((output / "meta/info.json").read_bytes())
    if (
        receipt.get("passed") is not True
        or receipt.get("numeric_readback_exact") is not True
        or receipt.get("video_samples_match_shards") is not True
        or receipt.get("frames") != info["total_frames"]
    ):
        raise ValueError("Missing or inconsistent official reader verification")
    files = [
        {
            "path": file.relative_to(output).as_posix(),
            "bytes": file.stat().st_size,
            "sha256": digest(file),
        }
        for file in sorted(output.rglob("*"))
        if file.is_file()
    ]
    dump(output / FILES_MANIFEST, {"files": files})


def run(source, work, *, review, reader, recording_only=False):
    from . import replay, trajectory
    from .acceptance import evaluate
    from .export import export
    from .render import render_videos

    if recording_only and not review:
        raise ValueError("Recording imports are for review only")

    raw = work / "raw"
    raw.mkdir(parents=True)
    job = {
        "goal": trajectory.GOAL,
        "instruction": trajectory.INSTRUCTION,
        "episodes": [],
        "status": "recording",
        "review_only": review,
    }
    dump(work / "job.json", job)
    try:
        checks = verify(source)
        dump(work / "scene-admission.json", checks)
        frames = trajectory.write_raw(source, raw)
        verdict = evaluate(source)
        if recording_only:
            # A verified import has no local dynamics verdict. Never fall back here on replay failure.
            matched = None
            dump(raw / "replay.json", {"mode": "recording_only", "passed": None})
        else:
            report = replay.run(source, raw)
            matched = (
                report.get("passed") is True
                and report.get("timeline_sha256") == checks["files"]["timeline.npz"]
                and report.get("scene_sha256") == checks["scene_sha256"]
            )
        success = (
            matched is True and verdict["passed"] and verdict["completed"] and not verdict["errors"]
        )
        audit = dict(
            verdict,
            goal=trajectory.GOAL,
            success=success,
            replay_matches=matched,
            recording_only=recording_only,
            timeline_sha256=checks["files"]["timeline.npz"],
        )
        dump(raw / "independent-acceptance.json", audit)
        job.update(frames=frames, physical_acceptance=success, replay_matches=matched)
        if (
            matched is False
            or not verdict["completed"]
            or verdict["errors"]
            or (not success and not review)
        ):
            job["status"] = "rejected"
            return job

        job["status"] = "rendering"
        dump(work / "job.json", job)
        cameras = render_videos(source, raw, frames=frames, width=640, height=480)
        dump(raw / "cameras.json", cameras)
        # Unverified shards never appear at a publishable path.
        pending = work / ".pending"
        export(raw, pending, review=review)
        verify_dataset(reader, pending, work)
        if review:
            destination = work / "review" / "cell-cycle-v3-0"
            destination.parent.mkdir()
            pending.rename(destination)
            job.update(status="review_only", review_path=destination.relative_to(work).as_posix())
        else:
            destination = work / "dataset-v3-0"
            pending.rename(destination)
            job["episodes"].append(
                {
                    "raw": "raw",
                    "dataset": destination.name,
                    "reader_receipt": "dataset-v3-0/official_loader_receipt.json",
                }
            )
            job["status"] = "complete"
        job["official_reader_verified"] = True
        return job
    except Exception as exc:
        job.update(status="failed", error=str(exc))
        raise
    finally:
        dump(work / "job.json", job)


def main():
    parser = argparse.ArgumentParser(prog="cell-cycle", description=__doc__)
    parser.add_argument(
        "command",
        choices=("check", "run", "import-recording", "showcase"),
        help="Validate input, run exact physics, import for review only, or render presentation views",
    )
    parser.add_argument("--source", type=Path, default=ROOT / "assets/cell-cycle")
    parser.add_argument("--output", type=Path, help="New directory, required except for check")
    parser.add_argument(
        "--review", action="store_true", help="Write a validation-only episode, never training data"
    )
    parser.add_argument(
        "--reader",
        type=Path,
        default=ROOT
        / ("reader-env/Scripts/python.exe" if os.name == "nt" else "reader-env/bin/python"),
        help="Python interpreter with the separate official LeRobot reader",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    if args.command == "check":
        from .acceptance import evaluate

        inputs = verify(source)
        result = evaluate(source)
        print(
            json.dumps(
                {"checked_files": len(inputs["files"]), **result}, ensure_ascii=False, indent=2
            )
        )
        return 0 if result["completed"] and not result["errors"] else 1
    if not args.output:
        parser.error(f"{args.command} requires --output")
    recording_only = args.command == "import-recording"
    if (args.review or recording_only) and not args.reader.is_file():
        parser.error("Supply --reader pointing to the official reader's Python")
    sys.path.insert(0, str(PLATFORM))
    output = args.output.resolve()
    output.mkdir(parents=True)
    if args.command == "showcase":
        from .render import render_showcase
        from .trajectory import STRIDE

        verify(source)
        manifest = json.loads((source / "timeline.json").read_bytes())
        frames = (manifest["intervals"][-1]["stop_control"] + STRIDE - 1) // STRIDE
        dump(
            output / "views.json",
            render_showcase(source, output, frames=frames, width=2560, height=1440),
        )
        return 0
    job = run(
        source,
        output,
        review=args.review or recording_only,
        reader=args.reader.absolute(),
        recording_only=recording_only,
    )
    print(json.dumps(job, ensure_ascii=False, indent=2))
    return 0 if job["status"] in ("complete", "review_only") else 1


if __name__ == "__main__":
    raise SystemExit(main())
