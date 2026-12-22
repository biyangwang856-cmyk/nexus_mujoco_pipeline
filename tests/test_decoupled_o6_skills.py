"""Scripted instructions must lead to physical, reproducible, publishable O6 episodes."""
from copy import copy, deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import av
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from nexus import cli
from nexus.planning.llm import FakeLLM
from nexus.planning.task_plan import task_plan
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry
from nexus.data.reader import verify_dataset
from nexus.runtime.runner import EpisodeRunner


def test_adapter_lookup_and_duplicate_registration():
    from nexus.robots.franka_panda import FrankaPandaAdapter
    from nexus.core.registry import ROBOTS, register_robot

    assert ROBOTS.get("franka_panda") is FrankaPandaAdapter

    class OtherPanda(FrankaPandaAdapter):
        pass

    with pytest.raises(ValueError):
        register_robot("franka_panda")(OtherPanda)
    register_robot("other_panda")(FrankaPandaAdapter)
    assert ROBOTS.get("other_panda") is FrankaPandaAdapter
    assert ROBOTS.get("franka_panda") is FrankaPandaAdapter


def test_o6_robot_aliases_resolve_without_a_scene_plugin():
    from nexus.core.registry import ROBOTS

    carrier = ROBOTS.get("linkerhand_o6_arm")
    assert ROBOTS.get("g2_o6") is ROBOTS.get("g2crsb_o6_v2") is carrier
    assert "dexterous_o6" in carrier.capabilities
    with pytest.raises(ValueError, match="unknown_robot"):
        ROBOTS.get("unknown_robot")


def _replay_controls(output, frames):
    """Start at the XML defaults. Do not restore recorded qpos, velocities or forces."""
    model = mj.MjModel.from_xml_path(str(output / "scene.xml"))
    data = mj.MjData(model)
    controls = np.load(output / "controls.npy", allow_pickle=False)
    stride = round(.02 / model.opt.timestep)
    assert controls.shape[1] == model.nu and len(controls) // stride == len(frames)
    np.testing.assert_allclose([f["time"] for f in frames], np.arange(1, len(frames) + 1) / 50)
    data.ctrl[:] = controls[0]
    mj.mj_forward(model, data)
    for tick, control in enumerate(controls, 1):
        data.ctrl[:] = control
        mj.mj_step(model, data)
        if tick % stride == 0:
            frame = frames[tick // stride - 1]
            np.testing.assert_array_equal(control, frame["ctrl"])
            np.testing.assert_allclose(data.qpos, frame["qpos"], rtol=0, atol=1e-9)
            if "tw_close" in frame["joints"]:
                # Independently recover loads at the sampled pose, without
                # changing the simulation used for the next control tick.
                sample = copy(data)
                mj.mj_forward(model, sample)
                wrench = np.empty(6)
                for i, (contact, recorded) in enumerate(zip(sample.contact, frame["contacts"], strict=True)):
                    names = [model.body(model.geom_bodyid[g]).name if model.geom_bodyid[g] else model.geom(g).name
                             for g in contact.geom]
                    mj.mj_contactForce(model, sample, i, wrench)
                    if set(names).intersection({"tweezers", "tw_arm_b", "separator"}):
                        assert names == list(recorded[:2])
                        assert wrench[0] == pytest.approx(recorded[2], abs=1e-9)
    return model


def test_panda_records_every_command_and_joint_observations(tmp_path, red_stack_plan):
    scene = replace(SceneRegistry().get("franka_tabletop_cubes"), cameras=["wrist"])
    episode = EpisodeRunner().run(scene, red_stack_plan, tmp_path, seed=2)
    assert episode.acceptance.accepted
    assert episode.cameras == ("wrist",)
    model = _replay_controls(tmp_path, episode.frames)
    for frame in episode.frames:
        assert frame["action"] == frame["ctrl"]
        assert frame["state"] == [frame["joints"][name] for name in episode.state_names]
        assert frame["joint_types"]["panda_finger_joint1"] == "slide"
        assert frame["joint_types"]["panda_joint1"] == "hinge"
        assert frame["joint_bodies"]["panda_finger_joint1"] in frame["finger_bodies"]
        assert frame["tcp"] == frame["sites"]["panda_tcp"]
        assert len(frame["orientations"]["red_cube"]) == 4
        assert not frame["thumb_bodies"] and not frame["opposing_bodies"]
        np.testing.assert_allclose(np.linalg.norm(frame["joint_axes"]["panda_joint1"]), 1.)
        np.testing.assert_allclose(frame["joint_ranges"]["panda_joint1"], model.joint("panda_joint1").range)


def _load(frame, obj, bodies):
    return sum(force for a, b, force in frame["contacts"]
               if (a == obj and b in bodies) or (b == obj and a in bodies))


def _check_physics(model, frames, obj, target):
    assert mj.mjtEq.mjEQ_WELD not in model.eq_type
    assert model.body(obj).jntnum[0] == 1
    assert model.jnt_type[model.body(obj).jntadr[0]] == mj.mjtJoint.mjJNT_FREE
    assert not model.body_gravcomp[model.body(obj).id]
    assert model.nu == 12  # Six independent wrist axes and six active O6 finger joints.
    ratios = model.eq_data[model.eq_type == mj.mjtEq.mjEQ_JOINT, 1]
    assert np.count_nonzero(np.isclose(ratios, .89)) >= 4 and np.any(np.isclose(ratios, 1.86))
    for finger in ("thumb", "index"):
        assert any(f"{finger}_distal_vis" in model.mesh(i).name for i in range(model.nmesh))

    # Check contact under load in mid-air, not just while the object rests on the table.
    start = frames[0]["positions"][obj]
    if target == "case_shell":
        _check_tweezer_transfer(model, frames)
    else:
        assert any(f["positions"][obj][2] > start[2] + .01
                   and _load(f, obj, f["thumb_bodies"]) > .05
                   and _load(f, obj, f["opposing_bodies"]) > .05 for f in frames)
    tail = frames[-15:]
    assert all(_load(f, obj, [target]) > 0 and _load(f, obj, f["finger_bodies"]) == 0 for f in tail)
    assert np.max(np.ptp([f["positions"][obj] for f in tail], axis=0)) < .001
    if target == "uc_basket":
        turns = [f["joints"]["uc_turn_right"] for f in frames]
        assert np.ptp(turns) > .05
        assert any(_load(f, "uc_cap_right", f["finger_bodies"]) > 0 for f in frames)


def _check_tweezer_transfer(model, frames):
    blades = ("tweezers", "tw_arm_b")
    assert model.joint("tweezers_freejoint").type[0] == mj.mjtJoint.mjJNT_FREE
    assert not model.body_gravcomp[model.body("tweezers").id]
    assert model.joint("tw_close").id not in model.actuator_trnid[:, 0]
    assert np.ptp([f["joints"]["tw_close"] for f in frames]) > .005
    assert all(not _load(f, "separator", f["finger_bodies"]) for f in frames)

    def held(f):
        return all(sum(_load(f, b, f[group]) for b in blades) > .05
                   for group in ("thumb_bodies", "opposing_bodies"))

    home = frames[0]["positions"]["tweezers"]
    assert any(held(f) and f["phase"] == "o6_tweezer_grasp_park"
               and f["positions"]["tweezers"][2] > home[2] + .03 for f in frames)
    start = np.array(frames[0]["positions"]["separator"])
    carried = [f for f in frames if held(f) and f["positions"]["separator"][2] > start[2] + .01
               and all(_load(f, "separator", [b]) > 0 for b in blades)]
    assert len(carried) > 10
    assert np.ptp([f["positions"]["separator"][0] for f in carried]) > .09
    for f in carried:
        for site in ("tw_tip_a", "tw_tip_b"):
            assert np.linalg.norm(np.subtract(f["sites"][site], f["positions"]["separator"])) < .01
    for f in frames[-15:]:
        delta = np.subtract(f["positions"]["separator"], f["positions"]["case_shell"])
        assert np.linalg.norm(delta[:2]) + .008 <= .009 and abs(delta[2]) < .0016
        assert not _load(f, "separator", blades)
        assert all(not _load(f, b, f["finger_bodies"]) for b in blades)
        assert any(_load(f, b, ["tweezer_stand"]) > 0 for b in blades)
        assert np.linalg.norm(np.subtract(f["positions"]["tweezers"], home)) < .005


def _check_export(output, frames):
    dataset = output / "dataset"
    info = verify_dataset(dataset)
    assert info["codebase_version"] == "v3.0" and info["robot_type"] == "linkerhand_o6_arm"
    assert info["total_frames"] == len(frames) and info["fps"] == 50
    table = pq.read_table(dataset / "data/chunk-000/file-000.parquet")
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(len(frames)) / 50, atol=1e-6)
    for column, key in (("observation.state", "state"), ("action", "ctrl")):
        np.testing.assert_array_equal(table[column].to_pylist(), np.float32([f[key] for f in frames]))
    for camera in ("workcell", "wrist"):
        for path in (output / "render" / f"{camera}.mp4",
                     dataset / f"videos/observation.images.{camera}/chunk-000/file-000.mp4"):
            with av.open(str(path)) as clip:
                assert clip.streams.video[0].average_rate == 50
                assert sum(1 for _ in clip.decode(video=0)) == len(frames)


@pytest.mark.parametrize(("scene_id", "instruction", "obj", "target"), [
    pytest.param("o6_coin_cell_stage", "请调用 o6_coin_cell_stage 场景，用灵巧手 O6 拿镊子把第一片隔膜夹起来放进电池外壳里面，然后把镊子放回支架",
                 "separator", "case_shell",
                 marks=pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")),
    pytest.param("o6_cleaner_stage", "请调用 o6_cleaner_stage 场景，用灵巧手 O6 把清洗练习件放进超声清洗仪网篮并拧动定时旋钮",
                 "cleaning_part", "uc_basket",
                 marks=pytest.mark.assets("battery-lab", "linkerhand_o6")),
], ids=["cell", "cleaner"])
def test_instruction_only_o6_replay_and_export(tmp_path, scene_id, instruction, obj, target, monkeypatch, capsys):
    manifest = Path("library/scenes") / scene_id / "scene.yaml"
    assert manifest.is_file()
    stage = yaml.safe_load(manifest.read_text())
    assert not {"plugin", "steps", "goal"}.intersection(stage)
    if target == "uc_basket":
        expected = [
            dict(skill="o6_precision_pinch_place", object=obj, target=target, hand="right"),
            dict(skill="o6_finger_twist_and_press", target="uc_cap_right",
                 hand="right", action="twist_ccw", value=1),
        ]
    else:
        assert "blab_tweezers" in stage["instruments"]
        expected = [
            dict(skill="o6_tweezer_grasp_park", hand="right", mode="pickup"),
            dict(skill="o6_tweezer_micro_manipulate", object=obj, target=target,
                 hand="right", operation="place"),
            dict(skill="o6_tweezer_grasp_park", hand="right", mode="park"),
        ]

    task = TaskRegistry().get("o6_ultrasonic_clean" if target == "uc_basket" else "o6_coin_cell_separator")
    entities = [dict(mention=name, kind=kind, asset=name)
                for kind in ("object", "instrument") for name in stage[kind + "s"]]
    reply = dict(id=task.id, robot=stage["robot"], scene=scene_id, entities=entities,
                 goal=task.goal, checks=[], params={})
    llm = FakeLLM([reply, {"steps": task.steps}])
    monkeypatch.setattr(cli, "QwenClient", lambda: llm)
    monkeypatch.setattr(sys, "argv", ["nexus", "run", "--instruction", instruction,
                                     "--output", str(tmp_path), "--width", "96", "--height", "72"])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["scene"] == scene_id and result["accepted"]
    assert json.loads((tmp_path / "plan.json").read_text())["steps"] == expected
    report = json.loads((tmp_path / "acceptance.json").read_text())
    assert report["accepted"] and all(report["checks"].values())
    frames = [json.loads(line) for line in (tmp_path / "physics.jsonl").read_text().splitlines()]
    model = _replay_controls(tmp_path, frames)
    _check_physics(model, frames, obj, target)
    _check_export(tmp_path, frames)


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
@pytest.mark.parametrize("wafer", ["graphite_layer", "zinc_sheet", "spring_washer"])
def test_other_wafers_seat_on_equipped_stage(tmp_path, wafer):
    scene = SceneRegistry().get("o6_coin_cell_stage")
    layout = dict(scene.layout)
    for field in ("positions", "supports"):
        layout[field] = dict(layout[field])
        layout[field][wafer] = layout[field].pop("separator")
    scene = replace(scene, objects=["case_shell", wafer], layout=layout)
    template = task_plan(TaskRegistry().get("o6_coin_cell_separator"))
    steps = [dict(call, object=wafer) if "object" in call else call for call in template.steps]
    plan = replace(template, steps=steps, instruction=f"place {wafer} in the case",
                   goal=[f"micro_placed:{wafer}:case_shell", "tweezer_state:park"])
    episode = EpisodeRunner().run(scene, plan, tmp_path)
    assert episode.acceptance.accepted
    meta = json.loads((tmp_path / "scene_meta.json").read_text())
    radius = meta["objects"][wafer]["half_size"][0]
    for f in episode.frames[-15:]:
        delta = np.subtract(f["positions"][wafer], f["positions"]["case_shell"])
        assert np.linalg.norm(delta[:2]) + radius <= .009 and abs(delta[2]) < .0016


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
def test_tweezer_verification_rejects_rim_and_late_displacement(tmp_path):
    from nexus.core.skill_registry import EpisodeEvidence
    from nexus.skills.o6_tools import O6TweezerMicroManipulate

    scene = SceneRegistry().get("o6_coin_cell_stage")
    plan = task_plan(TaskRegistry().get("o6_coin_cell_separator"))
    episode = EpisodeRunner().run(scene, plan, tmp_path)
    start, end = episode.acceptance.details["spans"][1]
    meta = json.loads((tmp_path / "scene_meta.json").read_text())
    evidence = EpisodeEvidence(episode.frames[start:end], meta, episode.frames[-15:])
    verify = O6TweezerMicroManipulate().verify
    params = dict(hand="right", object="separator", target="case_shell", operation="place")
    assert verify(evidence, **params)
    for f in (evidence.frames[-1], evidence.settled[-1]):
        pos = f["positions"]["separator"]
        pos[0] += .002
        assert not verify(evidence, **params)
        pos[0] -= .002
    for name in ("tw_tip_a", "tw_tip_b", "tw_close"):
        corrupted = deepcopy(evidence)
        for f in corrupted.frames:
            if name == "tw_close":
                f["joints"][name] = 0.
            else:
                f["sites"][name] = [1., 1., 1.]
        assert not verify(corrupted, **params)
    evidence.settled[-1]["contacts"].append(("rh_index_distal", "separator", .1))
    assert not verify(evidence, **params)
    evidence.settled[-1]["contacts"].pop()
    for f in evidence.frames:
        f["contacts"] = [(a, b, load) for a, b, load in f["contacts"]
                         if {a, b} != {"separator", "tw_arm_b"}]
    assert not verify(evidence, **params)


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
def test_renamed_tweezers_retain_grasp_transfer_and_parking_evidence(tmp_path):
    task = TaskRegistry().get("o6_coin_cell_separator")
    scene = SceneRegistry().get(task.scene)
    layout = deepcopy(scene.layout)
    for key in ("positions", "supports"):
        layout[key]["tool"] = layout[key].pop("blab_tweezers")
    scene = replace(scene, layout=layout, instruments=[
        "msk110_crimper", {"asset": "blab_tweezers", "name": "tool"}])
    episode = EpisodeRunner().run(scene, task_plan(task), tmp_path, task=task)
    assert episode.acceptance.accepted
    assert "tool_tw_close" in episode.frames[-1]["joints"]
