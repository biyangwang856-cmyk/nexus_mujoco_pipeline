"""Retry publication of a passed, already rendered episode from this experiment."""

import argparse
import json
from pathlib import Path

from collection import ROOT, publish_episode, write_json
from finemanip_control import ManipulationPlant
from lab_contracts import LAB_GOALS
from plant import Plant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    work = args.attempt.resolve()
    if work.parent.parent != ROOT / "artifacts" or not work.name.startswith("sample-"):
        parser.error("Expected a sample attempt in this project's artifacts directory")
    job_file = work.parent / "job.json"
    job = json.loads(job_file.read_text(encoding="utf-8"))
    audit = json.loads((work / "raw" / "independent-acceptance.json").read_text(encoding="utf-8"))
    scene = work / "scene.xml"
    goal = audit["goal"]
    if goal in LAB_GOALS:
        from advanced_lab_scene import ADVANCED_INPUTS
        from lab_runner import LabPlant

        plan = json.loads((work / "executed-plan.json").read_text(encoding="utf-8"))
        if goal in ADVANCED_INPUTS:
            from advanced_lab_runner import AdvancedLabPlant

            plant = AdvancedLabPlant(scene, goal, plan)
        else:
            plant = LabPlant(scene, goal, plan)
    else:
        plant = Plant(scene) if goal == "weigh_sample" else ManipulationPlant(scene)
    receipt = publish_episode(work, plant, job["instruction"], audit)
    layout = json.loads((work / "scene-admission.json").read_text(encoding="utf-8"))["layout"]
    job["episodes"].append({"scene": layout, **receipt})
    if len(job["episodes"]) == job["requested"]:
        job.update(status="complete", dataset=receipt["dataset_receipt"])
        job.pop("error", None)
    job["path"] = str(work.parent)
    write_json(job_file, job)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
