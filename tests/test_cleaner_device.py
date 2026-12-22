"""Exercise the SCIENTZ panel with a loaded basket and a force-driven probe."""
from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

pytestmark = pytest.mark.assets("battery-lab")

from nexus.assets.assembly import attach
from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import TaskSpec
from nexus.core.registry import CHECKS, DEVICES, SKILLS
from nexus.core.skill_registry import EpisodeEvidence


@pytest.fixture(scope="module")
def station():
    spec = mj.MjSpec()
    asset = AssetRegistry().get("scientz_cleaner")
    info = attach(spec, asset, "bath", None, {}, 0.)
    spec.body("bath").pos[:] = 0
    probe = spec.worldbody.add_body(name="probe", pos=[.070827586, -.148, .048])
    probe.add_joint(name="push", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], damping=1.)
    probe.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.007, 0, 0], mass=.02)
    part = spec.worldbody.add_body(name="sample", pos=[0, 0, .193])
    part.add_freejoint()
    part.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[.018, .018, .022], mass=.025)
    return spec.compile(), info


def test_dial_dwell_and_release(station):
    model, info = station
    data = mj.MjData(model)
    cleaner = DEVICES.get("ultrasonic_cleaner")(model, data, "bath", info, {"timer_minutes": 2})
    initial = cleaner.observe()
    assert initial["preset_s"] == 120 and initial["mode"] == "READY"

    def push(force, ticks):
        data.joint("bath_uc_slide_right").qfrc_applied[0] = force
        for _ in range(ticks):
            mj.mj_step(model, data)
            before = data.qpos.copy()
            cleaner.step(model, data, data.time)
            np.testing.assert_array_equal(data.qpos, before)
        return cleaner.observe()

    # First crossing at 14 ms, only ten milliseconds above threshold by tick 11.
    assert push(1., 11)["mode"] == "READY"
    assert push(1., 1)["running"]
    assert push(1., 50)["remaining_s"] == pytest.approx(119.9)
    assert push(0., 40)["running"]
    assert push(1., 40)["mode"] == "READY"
    assert initial["panel_events"] == []


@pytest.mark.parametrize("minutes", [0, 1000, 1.5, True])
def test_invalid_presets_rejected(station, minutes):
    model, info = station
    with pytest.raises(ValueError, match="timer_minutes"):
        DEVICES.get("ultrasonic_cleaner")(model, mj.MjData(model), "bath", info, {"timer_minutes": minutes})


@pytest.fixture(scope="module")
def cycle(station):
    model, info = station
    task = TaskSpec("wash", "Clean the sample", "probe", params={"timer_minutes": 1, "object": "sample"})
    data = mj.MjData(model)
    cleaner = DEVICES.get(info["device"])(model, data, "bath", info, task.params)
    frames = []
    force = np.empty(6)
    for tick in range(30300):
        data.joint("push").qfrc_applied[0] = .85 if 100 <= tick < 200 else 0
        mj.mj_step(model, data)
        cleaner.step(model, data, data.time)
        if tick % 10 == 9:
            contacts = []
            for i, contact in enumerate(data.contact):
                mj.mj_contactForce(model, data, i, force)
                bodies = [model.body(model.geom_bodyid[g]).name for g in contact.geom]
                contacts.append((*bodies, float(force[0])))
            travel = data.joint("bath_uc_slide_right").qpos[0]
            frames.append(dict(time=data.time, devices={"bath": cleaner.observe()}, contacts=contacts,
                               finger_bodies=("probe",), joints={"bath_uc_slide_right": travel}))
    return EpisodeEvidence(frames, {"instruments": {"bath": info}}), task


def test_skills_require_a_released_dial_and_a_countdown(cycle):
    evidence, _ = cycle
    frames = evidence.frames

    press = SKILLS.get("press_cleaner_start")()
    wait = SKILLS.get("wait_cleaner_cycle")()
    assert press.verify(replace(evidence, frames=frames[:25]), target="bath")
    assert not press.verify(replace(evidence, frames=frames[25:50]), target="bath")
    assert not press.verify(replace(evidence, frames=frames[:19]), target="bath")
    assert wait.verify(replace(evidence, frames=frames[25:]), target="bath")
    assert not wait.verify(replace(evidence, frames=frames[-10:]), target="bath")


def test_timer_check_rejects_missing_contact_interruption_or_short_cycle(cycle):
    evidence, task = cycle
    frames = evidence.frames
    check = CHECKS.get("cleaner_ran_full_timer")
    assert check(evidence, task)
    assert not check(replace(evidence, frames=frames[:-25]), task)
    assert not check(replace(evidence, frames=frames[:30] + frames[-10:]), task)
    assert not check(replace(evidence, frames=[dict(f, finger_bodies=()) for f in frames]), task)
    assert not check(evidence, replace(task, params={**task.params, "timer_minutes": 2}))
    assert not check(evidence, replace(task, params={**task.params, "instrument": "another_bath"}))
    altered = frames.copy()
    altered[100] = dict(frames[100], contacts=[])
    assert not check(replace(evidence, frames=altered), task)
    for edit in ({"running": False}, {"remaining_s": 0}):
        state = {**frames[100]["devices"]["bath"], **edit}
        altered[100] = dict(frames[100], devices={"bath": state})
        assert not check(replace(evidence, frames=altered), task)
