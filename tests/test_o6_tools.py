"""Physical evidence and live geometry for the reusable O6 tool skills."""
import mujoco as mj
import numpy as np
import pytest

from nexus.core.skill_registry import EpisodeEvidence, ExecutionContext
from nexus.skills import o6_tools as skills


def test_single_hand_cannot_plan_bimanual_dosing():
    from nexus.core.skill_registry import SkillRegistry

    catalog = SkillRegistry()
    for caps, usable in [(("dexterous_o6",), False), (("dual_arm", "dexterous_o6"), True)]:
        names = {entry["name"] for entry in catalog.to_llm_catalog(caps)}
        assert ("o6_bimanual_pipette_dose" in names) == usable


def _frame(contacts=(), **fields):
    return dict(contacts=contacts, thumb_bodies=["rh_thumb_distal", "lh_thumb_distal"],
                opposing_bodies=["rh_index_distal", "lh_index_distal", "lh_middle_distal", "rh_pinky_distal"],
                **fields)


TW_HOLD = [("rh_thumb_distal", "tw_arm_b", .3), ("tweezers", "rh_index_distal", .3)]


def test_tweezer_motion_requires_grip_then_correct_fixture(tweezer_meta):
    skill = skills.O6TweezerGraspPark()
    seated = _frame([("blue_organizer", "tweezers", .2)], positions={"tweezers": [.2, 0, .04]})
    lifted = _frame(TW_HOLD, positions={"tweezers": [.2, 0, .09]},
                    sites={"tw_tip_a": [.3, -.001, .08], "tw_tip_b": [.3, .001, .08],
                           "slot_1_entry": [.3, 0, .08]})

    def check(mode, *frames):
        return skill.verify(EpisodeEvidence(list(frames), tweezer_meta), hand="right", mode=mode)

    assert check("pickup", seated, lifted)
    assert not check("pickup", lifted, lifted)
    assert check("align_slot", lifted)
    lifted["sites"]["slot_1_entry"][0] += .02
    assert not check("align_slot", lifted)
    assert check("park", lifted, seated, seated, seated)
    seated["contacts"] = [("table", "tweezers", .3)]
    assert not check("park", lifted, seated, seated, seated)


@pytest.mark.parametrize("operation", ["seat", "place", "load_die"])
def test_micro_transfer_requires_both_blades_and_release_on_target(operation, tweezer_meta):
    params = dict(hand="right", object="separator", target="case_shell", operation=operation)
    skill = skills.O6TweezerMicroManipulate()
    start = _frame(TW_HOLD, positions={"separator": [.1, .2, 0]})
    carry = _frame(TW_HOLD + [("tweezers", "separator", .08), ("separator", "tw_arm_b", .08)],
                   positions={"separator": [.2, .2, .04]})
    end = _frame(TW_HOLD + [("case_shell", "separator", .001)],
                 positions={"separator": [.4, .2, .002], "case_shell": [.4, .2, 0]})
    evidence = EpisodeEvidence([start, carry, end], tweezer_meta)
    assert skill.verify(evidence, **params)
    carry["contacts"].pop()
    assert not skill.verify(evidence, **params)
    carry["contacts"].append(("separator", "tw_arm_b", .08))
    end["contacts"].pop()
    assert not skill.verify(evidence, **params)


def test_nudge_and_level_check_the_measured_outcome(tweezer_meta):
    params = dict(hand="right", object="separator", target="case_shell")
    skill = skills.O6TweezerMicroManipulate()
    start = _frame(TW_HOLD + [("separator", "tw_arm_b", .01)],
                   positions={"separator": [.004, 0, .002], "case_shell": [0, 0, 0]})
    end = _frame(TW_HOLD + [("case_shell", "separator", .01)],
                 positions={"separator": [.0003, 0, .002], "case_shell": [0, 0, 0]},
                 orientations={"separator": [1., 0., 0., 0.]})
    evidence = EpisodeEvidence([start, end], tweezer_meta)
    assert skill.verify(evidence, operation="nudge_align", **params)
    assert skill.verify(evidence, operation="level", **params)
    end["positions"]["separator"][0] = .005
    assert not skill.verify(evidence, operation="nudge_align", **params)
    end["orientations"]["separator"] = [0., .707, 0., .707]
    assert not skill.verify(evidence, operation="level", **params)


@pytest.mark.parametrize("phase", ["aspirate", "dispense"])
def test_dose_requires_tripod_pinky_load_calibrated_stroke_and_position(phase):
    tripod = [(f"lh_{finger}_distal", "pipette", .1) for finger in ("thumb", "index", "middle")]
    sites = {"pipette_tip_site": [.2, 0, .019 if phase == "aspirate" else .025],
             "aspirate_surface": [.2, 0, .02]}
    def step(stroke):
        return _frame(tripod + ([("pipette_plunger", "rh_pinky_distal", .12)] if stroke else []),
                      sites=sites, positions={"assembly_cup": [.2, 0, .02]},
                      joints={"pipette_plunger_slide": -stroke})
    skill = skills.O6BimanualPipetteDose()
    evidence = EpisodeEvidence([step(0.), step(.001325), step(0.)], {})
    assert skill.verify(evidence, phase=phase, dose_ul=50)
    assert not skill.verify(evidence, phase=phase, dose_ul=100)
    sites["pipette_tip_site"][0] += .02
    assert not skill.verify(evidence, phase=phase, dose_ul=50)
    sites["pipette_tip_site"][0] -= .02
    # It is the return stroke in the well and the downstroke over the cup that meter liquid.
    outside = step(0.)
    outside["sites"] = dict(sites, pipette_tip_site=[.5, 0., .5])
    evidence.frames[-1 if phase == "aspirate" else 0] = outside
    assert not skill.verify(evidence, phase=phase, dose_ul=50)
    evidence.frames = [step(0.), step(.001325), step(0.)]
    evidence.frames[1]["contacts"].pop()
    assert not skill.verify(evidence, phase=phase, dose_ul=50)


def test_lever_requires_a_loaded_out_and_back_stroke_on_the_correct_hinge():
    skill = skills.O6PowerGraspLever()
    def step(q):
        return _frame([("press_handle", "rh_thumb_distal", .4), ("rh_index_distal", "press_handle", .3)],
                      joints={"press_pump_hinge": q, "press_valve_hinge": 0.},
                      joint_bodies={"press_pump_hinge": "press_handle", "press_valve_hinge": "press_valve"})
    evidence = EpisodeEvidence([step(0.), step(.42), step(.01)], {})
    params = dict(hand="right", target="msk110_handle")
    assert skill.verify(evidence, **params)
    assert not skill.verify(evidence, target="press_valve", hand="right")
    assert not skill.verify(evidence, target="press_handle", hand="left")
    evidence.frames.pop()
    assert not skill.verify(evidence, **params)


class _Paths:
    """Isolate trajectory generation from the IK solver, keeping MuJoCo geometry live."""

    def __init__(self):
        self.points = {"left": [], "right": []}

    def move_palm(self, pos, quat=None, hand="right", duration=.7):
        self.points[hand].append(np.array(pos))

    def palm_pose(self, hand):
        return self.points[hand][-1], [1., 0., 0., 0.]

    def set_hand_profile(self, profile, closure, hand="right", duration=.3):
        pass

    def grasp_tweezers(self, handle, rotation, hand):
        self.move_palm(handle, hand=hand)

    def squeeze_tweezers(self, closure, hand):
        pass

    def release_hand(self, hand="right"):
        pass

    def wait(self, seconds):
        pass


@pytest.mark.assets("battery-lab", "linkerhand_o6")
@pytest.mark.parametrize("phase", ["aspirate", "dispense"])
def test_dose_path_scales_with_requested_volume_on_the_real_pipette(phase):
    from nexus.assets.o6_carrier import carrier_spec

    scene = carrier_spec()
    pipette = mj.MjSpec.from_file("assets/battery-lab/pipette.xml")
    scene.attach(pipette, prefix="lab_", frame=scene.worldbody.add_frame())
    scene.worldbody.add_site(name="aspirate_surface", pos=[.31, .05, .09])
    scene.worldbody.add_body(name="assembly_cup", pos=[.24, .21, .07])
    model = scene.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    start = data.qpos.copy()
    paths = []
    for dose in (25, 75):
        robot = _Paths()
        robot.points["right"].append(data.site("tcp_r").xpos.copy())
        ctx = ExecutionContext(robot, model, data, {})
        skills.O6BimanualPipetteDose().execute(ctx, phase=phase, dose_ul=dose)
        np.testing.assert_allclose(robot.points["left"][1], data.site("lab_pipette_grasp_site").xpos)
        paths.append(np.array(robot.points["right"]))
    # Both strokes are in the same physical direction. An extra 50 uL needs 1.325 mm.
    assert np.min(paths[1][:, 2] - paths[0][:, 2]) == pytest.approx(-.001325)
    np.testing.assert_array_equal(start, data.qpos)


@pytest.mark.assets("battery-lab", "battery-lab-full")
def test_tweezer_paths_use_relocated_asset_sites_and_leave_passive_joints_untouched(tweezer_meta):
    scene = mj.MjSpec.from_file("assets/battery-lab-full/instruments/tweezers.xml")
    scene.body("tweezers").pos = [.13, .21, .07]
    scene.worldbody.add_site(name="slot_1_entry", pos=[.41, .11, .07])
    scene.worldbody.add_site(name="slot_1_pick", pos=[.41, .11, .05])
    scene.worldbody.add_site(name="press_place", pos=[.42, .02, .15])
    for name in ("separator", "case_shell"):
        part = mj.MjSpec.from_file(f"assets/battery-lab/advanced/cell/{name}.xml")
        scene.attach(part, prefix="lab_", frame=scene.worldbody.add_frame())
    model = scene.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    initial = data.qpos.copy()
    robot = _Paths()
    meta = {**tweezer_meta, "objects": {"separator": {"half_size": [.008, .008, .00015]},
                        "case_shell": {"half_size": [.0095, .0095, .0016]}}}
    ctx = ExecutionContext(robot, model, data, meta)
    tool = skills.O6TweezerGraspPark()
    tool.execute(ctx, hand="right", mode="pickup")
    np.testing.assert_allclose(robot.points["right"][0], data.site("tw_handle_site").xpos)
    assert robot.points["right"][-1][2] > data.site("tw_handle_site").xpos[2] + .01
    tool.execute(ctx, hand="right", mode="align_slot")
    for operation in ("nudge_align", "level", "place", "seat", "load_die"):
        skills.O6TweezerMicroManipulate().execute(ctx, hand="right", object="separator",
                                                  target="case_shell", operation=operation)
    tool.execute(ctx, hand="right", mode="park")
    np.testing.assert_array_equal(initial, data.qpos)


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
@pytest.mark.parametrize("relocate", [False, True])
def test_carrier_physically_cycles_unpowered_msk110(tmp_path, relocate):
    from nexus.robots.g2_o6 import G2O6Adapter
    from nexus.runtime.runner import _observe
    from nexus.scenes.compiler import SceneCompiler

    xml, meta = SceneCompiler().compile("o6_coin_cell_stage", tmp_path)
    model = mj.MjModel.from_xml_path(str(xml))
    if relocate:
        model.body("press").pos[:] += [.04, .025, .01]
        model.body("press").quat[:] = [np.cos(.1), 0., 0., np.sin(.1)]
    data = mj.MjData(model)
    frames = []
    stride = round(.02 / model.opt.timestep)
    ticks = 0

    def record():
        nonlocal ticks
        ticks += 1
        if ticks % stride == 0:
            frames.append(_observe(model, data, robot, "press", np.array([], dtype=int)))

    robot = G2O6Adapter(model, data, record)
    robot.wait(.2)
    skill = skills.O6PowerGraspLever()
    params = dict(hand="right", target="msk110_handle")
    skill.execute(ExecutionContext(robot, model, data, meta), **params)
    assert model.joint("press_pump_hinge").id not in model.actuator_trnid[:, 0]
    assert skill.verify(EpisodeEvidence(frames, meta), **params)
    loaded = [f["joints"]["press_pump_hinge"] for f in frames
              if any("press_handle" in (a, b) and "rh_thumb_distal" in (a, b) and force > .05
                     for a, b, force in f["contacts"])]
    assert np.ptp(loaded) > .3
    assert abs(loaded[-1] - loaded[0]) < .1


@pytest.mark.assets("battery-lab-full", "linkerhand_o6")
def test_actual_carrier_lifts_passive_tweezers(tmp_path):
    from nexus.core.contracts import SceneSpec, SkillPlan
    from nexus.runtime.runner import EpisodeRunner

    scene = SceneSpec("tool_bench", "linkerhand_o6_arm", instruments=["blab_tweezers"],
                      layout={"positions": {"blab_tweezers": [.33, -.08, .0031]}})
    plan = SkillPlan("pickup", [{"skill": "o6_tweezer_grasp_park", "hand": "right", "mode": "pickup"}], "task")
    episode = EpisodeRunner().run(scene, plan, tmp_path)
    assert episode.acceptance.accepted
    assert episode.frames[-1]["positions"]["tweezers"][2] > .045
    assert all("tw_close" not in name for name in episode.action_names)
