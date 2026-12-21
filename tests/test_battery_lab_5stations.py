"""Exercise real fixture files, legacy work orders, and the physical acceptance gate."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ["case_shell", "graphite_layer", "separator", "zinc_sheet", "spring_washer"]
STATIONS = {
    "ultrasonic_clean": ("scientz_cleaner", ["cleaning_part"]),
    "xs205_weigh": ("xs205_balance", ["weighing_part"]),
    "pipette_transfer": ("crystalgen_pipette", ["pipette_tip"]),
    "centrifuge_tube": ("hermle_z32hk", ["sample_tube"]),
    "assemble_crimp_cell": ("msk110_crimper", LAYERS),
}
LAB_SKILLS = {
    "set_timer", "confirm_timer", "start_cleaner", "wait_cleaner", "slide_door",
    "read_balance", "install_tip", "aspirate", "dispense", "open_lid", "close_lid",
    "start_centrifuge", "wait_centrifuge", "transfer_cell", "pump_press",
}


def test_station_library_is_installed():
    """A fresh library must discover the five stations and the shared workflow."""
    from nexus.core.scene_registry import SceneRegistry

    available = {scene.id for scene in SceneRegistry().list()}
    assert {"battery_" + goal for goal in (*STATIONS, "shared_bench")} <= available


@pytest.mark.parametrize("goal", STATIONS)
def test_real_station_assets_and_registered_plan(goal):
    from nexus.core.asset_registry import AssetRegistry
    from nexus.core.scene_registry import SceneRegistry
    from nexus.core.skill_registry import SkillRegistry
    from nexus.plugins.battery_lab import make_plan, validate_asset

    assets, skills = AssetRegistry(), SkillRegistry()
    scene = SceneRegistry().get("battery_" + goal)
    instrument, objects = STATIONS[goal]
    assert scene.goal == goal and scene.robot == "g2crsb90d"
    assert scene.instruments == [instrument] and scene.objects == objects
    for asset_id in (instrument, *objects):
        asset = assets.get(asset_id)
        assert asset.kind == ("instrument" if asset_id == instrument else "object")
        result = validate_asset(asset)
        path = ROOT / asset.mjcf
        assert path.is_relative_to(ROOT / "assets/battery-lab")
        assert result["sha256"] == sha256(path.read_bytes()).hexdigest()
        assert result["ngeom"] > 0 and result["nbody"] > 1
        if asset.kind == "object":
            assert result["settled"] and result["mass"] > 0
    assert LAB_SKILLS | {"place_held"} <= {spec.name for spec in skills.list()}
    plan = make_plan(scene)
    capabilities = assets.get(scene.robot).capabilities
    assert skills.validate_plan(plan, scene, capabilities)
    with pytest.raises(ValueError):
        skills.validate_plan(replace(plan, steps=plan.steps[:-1]), scene, capabilities)


def test_reject_wrong_source_checksum():
    from nexus.core.asset_registry import AssetRegistry
    from nexus.plugins.battery_lab import validate_asset

    spec = AssetRegistry().get("hermle_z32hk")
    tampered = replace(spec, metadata={**spec.metadata, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        validate_asset(tampered)


@pytest.mark.parametrize(("goal", "params"), [
    ("ultrasonic_clean", {"timer_minutes": 0}),
    ("ultrasonic_clean", {"timer_minutes": 6}),
    ("ultrasonic_clean", {"timer_minutes": True}),
    ("pipette_transfer", {"volume_ul": 9.9}),
    ("pipette_transfer", {"volume_ul": 101}),
    ("centrifuge_tube", {"tube_slot": 3}),
    ("centrifuge_tube", {"cycle_program": "DEMO-02"}),
    ("assemble_crimp_cell", {"parts_order": LAYERS[::-1]}),
    ("assemble_crimp_cell", {"parts_order": [*LAYERS[:-1], "separator"]}),
    ("xs205_weigh", {"volume_ul": 50}),
])
def test_reject_out_of_contract_parameters(goal, params):
    from nexus.core.scene_registry import SceneRegistry
    from nexus.plugins.battery_lab import make_plan

    with pytest.raises(ValueError):
        make_plan(SceneRegistry().get("battery_" + goal), **params)


def test_shared_workflow_routes_quantities_and_parks_before_travel():
    from nexus.core.scene_registry import SceneRegistry
    from nexus.core.skill_registry import SkillRegistry
    from nexus.plugins.battery_lab import make_plan
    from nexus.plugins.battery_lab.contracts import legacy_plans
    from nexus.robots.g2_crsb90d import G2CRSB90DAdapter

    scene = SceneRegistry().get("battery_shared_bench")
    instruction = "清洗5分钟，移液 10.5 微升，放到第二号管位，依次放入壳体、隔膜、石墨层、锌片和垫圈"
    plan = make_plan(scene, instruction)
    skills = SkillRegistry()
    assert skills.validate_plan(plan, scene, G2CRSB90DAdapter.capabilities)
    stages = legacy_plans(plan, scene)
    assert [stage["goal"] for stage in stages] == list(STATIONS)
    cleaner, _, pipette, rotor, press = stages
    assert cleaner["timer_minutes"] == 5
    assert pipette["volume_ul"] == 10.5
    assert pipette["steps"][-2]["target"] == "pipette_rest"
    assert rotor["tube_slot"] == 2 and rotor["cycle_program"] == "DEMO-01"
    assert press["parts_order"] == ["case_shell", "separator", "graphite_layer", "zinc_sheet", "spring_washer"]
    assert [s["object"] for s in press["steps"] if s["skill"] == "grasp"] == press["parts_order"]
    with pytest.raises(ValueError):
        skills.validate_plan(replace(plan, params={**plan.params, "timer_minutes": 2}),
                             scene, G2CRSB90DAdapter.capabilities)


def test_recheck_balance_requires_contact_and_measured_load():
    from nexus.core.scene_registry import SceneRegistry
    from nexus.plugins.battery_lab import make_plan
    from nexus.plugins.battery_lab.acceptance import verify_station

    plan = make_plan(SceneRegistry().get("battery_xs205_weigh"))
    trace, rows = [], []
    # Hand-constructed sensor observations isolate the independent legacy verifier.
    for index, step in enumerate([None, *plan.steps, None]):
        phase = "settle" if index == 0 else "settled" if step is None else f"{index}_{step['skill']}"
        if step:
            trace.append(dict(phase=phase, step=step, start_tick=len(rows), end_tick=len(rows) + 25, completed=True))
        rows.extend({
            "phase": phase, "door_hand_force_n": 0.1 if step and step["skill"] == "slide_door" else 0,
            "door_m": 0.11 if index in range(1, 6) else 0,
            "pan_g": 25.0, "sample_on_pan": True,
            "poses": {"weighing_part": [[0, 0, 1]]}, "grips": {"weighing_part": {"r": False}},
            "contact_pairs": [(["balance_pan"], ["weighing_part"])],
        } for _ in range(25))
    assert verify_station(rows, plan, trace).accepted
    rows[-1]["pan_g"] = 30
    rows[-1]["contact_pairs"] = []
    report = verify_station(rows, plan, trace)
    assert not report.accepted
    assert not report.checks["stable_measured_load"] and not report.checks["sample_supported_and_released"]


def test_g2_scene_admission(tmp_path):
    from nexus.core.scene_registry import SceneRegistry
    from nexus.plugins.battery_lab import build_scene, make_plan

    scene = SceneRegistry().get("battery_ultrasonic_clean")
    if (ROOT / "assets/scene-v2/scene.xml").is_file():
        path, meta = build_scene(scene, tmp_path, 87, make_plan(scene))
        assert path.is_file() and (tmp_path / "scene_meta.json").is_file()
        assert meta["scene_sha256"] == sha256(path.read_bytes()).hexdigest()
    else:
        with pytest.raises(FileNotFoundError, match="scene-v2"):
            build_scene(scene, tmp_path, 87, make_plan(scene))


def test_legacy_bundle_uses_next_robot_control_and_keeps_vacuum(tmp_path):
    """The press motor is a device channel; it must not become a robot action."""
    import json
    import mujoco
    import numpy as np
    from nexus.plugins.battery_lab.runtime import read_trajectory

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body><joint name="press_ram_slide"/><geom size=".01"/></body>
          <body><joint name="arm_r_1"/><geom size=".01"/></body>
        </worldbody><actuator>
          <position joint="arm_r_1" name="arm_r_1"/>
          <position joint="press_ram_slide" name="press_ram_slide"/>
        </actuator></mujoco>""")
    np.savez(tmp_path / "trajectory.npz", time_s=[0.02, 0.04, 0.06],
             qpos=[[0, .1], [0, .2], [0, .3]], applied_ctrl=[[1, 8], [2, 9], [3, 10]],
             actuator_names=["arm_r_1", "press_ram_slide"])
    rows = [dict(t=t, suction_part=part, vacuum_enabled=on)
            for t, part, on in [(0.02, None, False), (0.04, "separator", True), (0.06, None, False)]]
    (tmp_path / "physics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    frames, states, actions = read_trajectory(tmp_path, model)
    assert states == ("arm_r_1", "right_vacuum_sealed")
    assert actions == ("arm_r_1", "right_vacuum_enable")
    assert [frame["state"] for frame in frames] == [[.1, 0], [.2, 1]]
    assert [frame["action"] for frame in frames] == [[2, 1], [3, 0]]
    assert frames[0]["ctrl"] == [1, 8]
    assert frames[0]["qpos"] == [0, .1]
    (tmp_path / "physics.jsonl").write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="synchro"):
        read_trajectory(tmp_path, model)


def test_shared_bench_cannot_mask_a_failed_station_check():
    import json
    from nexus.plugins.battery_lab.acceptance import from_legacy_report

    archive = json.loads((ROOT / "examples/shared-bench/workflow-acceptance.json").read_text())
    assert from_legacy_report(archive).accepted
    for station in archive["stages"]:
        check = next(iter(station["checks"]))
        station["checks"][check] = False
        report = from_legacy_report(archive)
        assert not report.accepted
        assert not report.checks[f"{station['goal']}.{check}"]
        station["checks"][check] = True
    archive["stages"].pop()
    assert not from_legacy_report(archive).accepted


def test_g2_adapter_with_vendor_controller_and_one_real_joint(tmp_path):
    """Exercise the adapter and a registered passive skill without the licensed robot."""
    from nexus.core.skill_registry import ExecutionContext, SkillRegistry
    from nexus.robots.g2_crsb90d import G2CRSB90DAdapter

    skills = SkillRegistry()
    from lab_runner import LabSkills
    from plant import Plant

    class Rail(Plant):
        def __init__(self, path):
            self.load_scene(path)
            self.reset()

        def physics_row(self):
            return {"t": self.data.time}

    xml = tmp_path / "rail.xml"
    xml.write_text("""
        <mujoco><worldbody>
          <body name="arm_r_link">
            <joint name="idx61_arm_r_joint1" type="slide" axis="1 0 0" range="-.1 .1"/>
            <geom size=".01" mass=".1"/><site name="tcp_r" pos="0 0 0"/>
          </body>
        </worldbody><actuator>
          <position joint="idx61_arm_r_joint1" name="idx61_arm_r_joint1" kp="100" kv="5" ctrlrange="-.1 .1"/>
        </actuator></mujoco>""")
    plant = Rail(xml)
    adapter = G2CRSB90DAdapter(LabSkills(plant, 40))
    solution = adapter.ik([.05, 0, 0])
    assert solution[0] == pytest.approx(.05, abs=.001)
    assert adapter.tcp_position[0] == 0
    adapter.move_joints(solution, .4)
    ctx = ExecutionContext(adapter, plant.model, plant.data, {})
    skills.get("read_balance")().execute(ctx)
    assert plant.data.time == pytest.approx(2.0)
    assert adapter.tcp_position[0] == pytest.approx(.05, abs=.001)
    with pytest.raises(ValueError):
        adapter.move_joints([.3], .4)


@pytest.mark.parametrize(("goal", "instruction", "field", "wanted"), [
    ("pipette_transfer", "移取七十五微升模拟水", "volume_ul", 75),
    ("pipette_transfer", "Transfer 100 μL", "volume_ul", 100),
    ("centrifuge_tube", "选择槽位2，执行 DEMO-01", "tube_slot", 2),
    ("ultrasonic_clean", "清洗五分钟", "timer_minutes", 5),
])
def test_offline_quantities_preserved(goal, instruction, field, wanted):
    from nexus.planning.nl_compiler import NLCompiler

    plan = NLCompiler().compile("battery_" + goal, instruction)
    assert plan.params[field] == wanted


@pytest.mark.parametrize(("goal", "instruction"), [
    ("ultrasonic_clean", "清洗十五分钟"),
    ("pipette_transfer", "转移 -12 微升"),
    ("centrifuge_tube", "使用 DEMO-01 和 DEMO-02"),
])
def test_offline_invalid_quantities_are_not_replaced_by_defaults(goal, instruction):
    from nexus.planning.nl_compiler import NLCompiler

    with pytest.raises(ValueError):
        NLCompiler().compile("battery_" + goal, instruction)
