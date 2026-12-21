"""Run the calibrated G2 workcells and adapt the native 50 Hz evidence."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from nexus import ROOT
from nexus.core.asset_registry import AssetRegistry
from nexus.core.contracts import EpisodeBundle, SceneSpec, SkillPlan
from nexus.robots.g2_crsb90d import G2CRSB90DAdapter
from .acceptance import from_legacy_report
from .contracts import SHARED, legacy_plans


def build_scene(scene: SceneSpec, output: Path, seed: int, plan: SkillPlan) -> tuple[Path, dict]:
    plans = legacy_plans(plan, scene)
    assets = AssetRegistry()
    sources = {name: assets.validate(name)["sha256"]
               for name in [scene.robot, *scene.instruments, *scene.objects]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if scene.goal == SHARED:
        from shared_bench_scene import build_scene as build_bench

        xml = build_bench(ROOT, plans, output)
        cameras = ("overview", "overhead", "left_wrist", "right_wrist")
    else:
        from mujoco_runner import scene_for

        xml = scene_for(ROOT / "assets", scene.goal, "0", output, task_plan=plans[0])
        cameras = G2CRSB90DAdapter.camera_names

    model = mujoco.MjModel.from_xml_path(str(xml))
    for name in cameras:
        model.camera(name)
    admission = json.loads((output / "scene-admission.json").read_text())
    meta = dict(id=scene.id, robot=scene.robot, goal=scene.goal, plugin=scene.plugin, seed=seed,
                objects={name: {"pos": model.body(name).pos.tolist()} for name in scene.objects},
                instruments=scene.instruments, params=plan.params, cameras=list(cameras),
                scene_sha256=admission["scene_sha256"], asset_sha256=sources)
    (output / "scene_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return xml, meta


@contextmanager
def _execution_xml(xml: Path):
    # LabPlant finds the device Python modules by walking up from scene.xml.
    # Preserve that contract even when the user writes a scene outside the checkout.
    if ROOT in xml.resolve().parents:
        yield xml
        return
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
        # The legacy builders have already resolved every mesh path to an absolute path.
        yield shutil.copyfile(xml, folder / "scene.xml")


def read_trajectory(raw: Path, model: mujoco.MjModel) -> tuple[list[dict], tuple[str, ...], tuple[str, ...]]:
    """Match dataset.py: state at t, robot command for t→t+20 ms, last state kept in raw."""
    from dataset import INSTRUMENT_ACTUATORS

    device_names = {name for group in INSTRUMENT_ACTUATORS.values() for name in group}
    with np.load(raw / "trajectory.npz", allow_pickle=False) as archive:
        times = archive["time_s"]
        positions, controls = archive["qpos"], archive["applied_ctrl"]
        names = archive["actuator_names"].tolist()
    if (names != [model.actuator(i).name for i in range(model.nu)]
            or positions.shape != (len(times), model.nq) or controls.shape != (len(times), model.nu)
            or not np.isfinite(positions).all() or not np.isfinite(controls).all()
            or not np.allclose(np.diff(times), .02, atol=1e-8, rtol=0)):
        raise ValueError("Invalid or unsynchronized G2 trajectory")
    columns = [i for i, name in enumerate(names) if name not in device_names]
    robot = tuple(names[i] for i in columns)
    addresses = [int(model.joint(name).qposadr[0]) for name in robot]
    vacuum = "press_ram_slide" in names
    states = robot + (("right_vacuum_sealed",) if vacuum else ())
    actions = robot + (("right_vacuum_enable",) if vacuum else ())
    frames = []
    previous = None
    with (raw / "physics.jsonl").open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if index >= len(times) or not np.isclose(row["t"], times[index], atol=1e-8, rtol=0):
                raise ValueError("Unsynchronized G2 physics timestamps")
            if previous is not None:
                i = index - 1
                state = positions[i, addresses].tolist()
                action = controls[index, columns].tolist()
                if vacuum:
                    state.append(float(previous.get("suction_part") is not None))
                    action.append(float(row.get("vacuum_enabled", False)))
                frames.append(dict(time=float(times[i]), qpos=positions[i].tolist(), ctrl=controls[i].tolist(),
                                   state=state, action=action, phase=previous.get("phase"),
                                   workflow_stage=previous.get("workflow_stage")))
            previous = row
    if not frames or len(frames) + 1 != len(times):
        raise ValueError("Unsynchronized G2 physics and trajectory lengths")
    return frames, states, actions


def run_episode(scene: SceneSpec, plan: SkillPlan, output: Path, seed: int) -> EpisodeBundle:
    """Keep the proven controller loops, evidence files, and shared physics clock intact."""
    output = Path(output)
    xml, meta = build_scene(scene, output, seed, plan)
    plans = legacy_plans(plan, scene)
    with _execution_xml(xml) as path:
        if scene.goal == SHARED:
            from shared_bench_run import run

            report = run(path, plans, output / "workflow", seed_shift=seed)
            raw = output / "workflow/raw"
        else:
            from mujoco_runner import run_episode as run_station

            raw = output / "raw"
            _, report = run_station(path, plans[0], seed, raw)
    acceptance = from_legacy_report(report)
    frames, states, actions = read_trajectory(raw, mujoco.MjModel.from_xml_path(str(xml)))
    return EpisodeBundle(xml, scene.robot, plan.instruction or scene.description, frames, tuple(meta["cameras"]),
                         acceptance, state_names=states, action_names=actions, action_timing="next_interval")
