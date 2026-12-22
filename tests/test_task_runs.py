"""Exercise task-driven admission, recording, physical verification and publication."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


def run_task(task, output, *args):
    proc = subprocess.run([sys.executable, "-m", "nexus.cli", "run", "--task", task,
                           "--output", output, "--width", "64", "--height", "48", *args],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    report = json.loads((output / "acceptance.json").read_text())
    assert result["accepted"] and report["accepted"] and all(report["checks"].values())
    assert report["checks"]["sync"] and result["fps"] == 50
    assert (output / "dataset/meta/info.json").is_file()
    return result, report


def test_both_stack_directions_on_identical_scene(tmp_path):
    path = Path("library/scenes/franka_tabletop_cubes/scene.yaml")
    before = path.read_bytes()
    for top, base in (("red", "blue"), ("blue", "red")):
        output = tmp_path / top
        result, report = run_task(f"stack_{top}_on_{base}", output)
        assert result["scene"] == "franka_tabletop_cubes"
        assert path.read_bytes() == before
        goal = f"on:{top}_cube:{base}_cube"
        assert report["checks"][f"goal:{goal}"]
        tail = (output / "physics.jsonl").read_text().splitlines()[-15:]
        for row in map(json.loads, tail):
            assert row["positions"][top+"_cube"][2] > row["positions"][base+"_cube"][2] + .038
    assert (tmp_path / "red/scene.xml").read_bytes() == (tmp_path / "blue/scene.xml").read_bytes()


@pytest.mark.parametrize(("task", "scene"), [
    pytest.param("franka_ultrasonic_clean", "franka_cleaner_stage",
                 marks=pytest.mark.assets("battery-lab")),
    pytest.param("o6_ultrasonic_clean", "o6_cleaner_stage",
                 marks=pytest.mark.assets("battery-lab", "linkerhand_o6")),
    pytest.param("o6_coin_cell_separator", "o6_coin_cell_stage",
                 marks=pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")),
])
def test_registered_lab_tasks(tmp_path, task, scene):
    result, report = run_task(task, tmp_path)
    assert result["scene"] == scene
    assert any(name.startswith("goal:") for name in report["checks"])
    if task == "franka_ultrasonic_clean":
        assert report["checks"]["cleaner_ran_full_timer"]
        assert result["frames"] > 60 * 50
