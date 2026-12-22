"""Exercise real fixture files, legacy work orders, and the physical acceptance gate."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from lab_contracts import check_lab_instruction
from task_plan import validate, require
from nexus import enable_legacy_imports
from nexus.assets.asset_registry import AssetRegistry
from nexus.scenes.scene_registry import SceneRegistry


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ["case_shell", "graphite_layer", "separator", "zinc_sheet", "spring_washer"]
STATIONS = {
    "ultrasonic_clean": ("scientz_cleaner", ["cleaning_part"]),
    "xs205_weigh": ("xs205_balance", ["weighing_part"]),
    "pipette_transfer": ("crystalgen_pipette", ["pipette_tip"]),
    "centrifuge_tube": ("hermle_z32hk", ["sample_tube"]),
    "assemble_crimp_cell": ("msk110_crimper", LAYERS),
}


def work_order(goal):
    """Use the actual validated station archive independently of the scene inventory."""
    stages = json.loads((ROOT / "examples/shared-bench/validated-plans.json").read_text())
    return next(stage for stage in stages if stage["goal"] == goal)


def test_station_library_is_installed():
    """A fresh library must discover the five stations and the shared workflow."""

    available = {scene.id for scene in SceneRegistry().list()}
    assert {"battery_" + goal for goal in (*STATIONS, "shared_bench")} <= available


@pytest.mark.parametrize("goal", STATIONS)
def test_real_station_assets_and_registered_plan(goal):
    assets = AssetRegistry()
    scene = SceneRegistry().get("battery_" + goal)
    instrument, objects = STATIONS[goal]
    assert scene.robot == "g2crsb90d"
    assert [e.asset for e in scene.instruments] == [instrument]
    assert [e.asset for e in scene.objects] == objects
    for asset_id in (instrument, *objects):
        asset = assets.get(asset_id)
        assert asset.kind == ("instrument" if asset_id == instrument else "object")
        result = assets.validate(asset)
        path = ROOT / asset.mjcf
        assert path.is_relative_to(ROOT / "assets/battery-lab")
        assert result["sha256"] == sha256(path.read_bytes()).hexdigest()
        assert result["ngeom"] > 0 and result["nbody"] > 1
        if asset.kind == "object":
            assert result["settled"] and result["mass"] > 0
    plan = work_order(goal)
    assert validate(plan, [goal])["robot_id"] == scene.robot
    with pytest.raises(ValueError):
        validate({**plan, "steps": plan["steps"][:-1]}, [goal])


def test_reject_wrong_source_checksum():

    spec = AssetRegistry().get("hermle_z32hk")
    tampered = replace(spec, metadata={**spec.metadata, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        AssetRegistry().validate(tampered)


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
    ("xs205_weigh", {"steps": [{"skill": "read_balance"}]}),
])
def test_reject_out_of_contract_parameters(goal, params):
    with pytest.raises(ValueError):
        validate({**work_order(goal), **params}, [goal])


def test_shared_workflow_routes_quantities_and_parks_before_travel():
    scene = SceneRegistry().get("battery_shared_bench")
    stages = [validate(work_order(goal), [goal]) for goal in STATIONS]
    assert {e.asset for e in scene.instruments} == {value[0] for value in STATIONS.values()}
    assert [stage["goal"] for stage in stages] == list(STATIONS)
    cleaner, _, pipette, rotor, press = stages
    assert cleaner["timer_minutes"] == 1
    assert pipette["volume_ul"] == 50
    assert pipette["steps"][-2]["target"] == "pipette_rest"
    assert rotor["tube_slot"] == 1 and rotor["cycle_program"] == "DEMO-01"
    assert press["parts_order"] == LAYERS
    assert [s["object"] for s in press["steps"] if s["skill"] == "grasp"] == press["parts_order"]
    with pytest.raises(ValueError):
        check_lab_instruction(cleaner, "清洗5分钟", require)


def test_recheck_balance_requires_contact_and_measured_load():
    from lab_acceptance import verify_lab

    plan = work_order("xs205_weigh")
    trace, rows = [], []
    # Hand-constructed sensor observations isolate the independent legacy verifier.
    for index, step in enumerate([None, *plan["steps"], None]):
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
    assert all(verify_lab(rows, plan, trace)[0].values())
    rows[-1]["pan_g"] = 30
    rows[-1]["contact_pairs"] = []
    checks, _ = verify_lab(rows, plan, trace)
    assert not checks["stable_measured_load"] and not checks["sample_supported_and_released"]


def test_g2_scene_admission():
    robot = SceneRegistry().get("battery_ultrasonic_clean").robot
    assets = AssetRegistry()
    source = ROOT / "assets/scene-v2/scene.xml"
    if source.is_file():
        assert assets.validate(robot)["sha256"] == sha256(source.read_bytes()).hexdigest()
    else:
        with pytest.raises(FileNotFoundError, match="scene-v2"):
            assets.validate(robot)


def test_g2_adapter_with_vendor_controller_and_one_real_joint(tmp_path):
    """Exercise motion and timed waiting without the licensed robot."""
    from nexus.robots.g2_crsb90d import G2CRSB90DAdapter

    enable_legacy_imports()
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
    adapter.wait(1.6)
    assert plant.data.time == pytest.approx(2.0)
    assert adapter.tcp_position[0] == pytest.approx(.05, abs=.001)
    with pytest.raises(ValueError):
        adapter.move_joints([.3], .4)


@pytest.mark.parametrize(("goal", "instruction", "field", "wanted"), [
    ("pipette_transfer", "移取75微升模拟水", "volume_ul", 75),
    ("pipette_transfer", "Transfer 100 μL", "volume_ul", 100),
    ("centrifuge_tube", "选择槽位2，执行 DEMO-01", "tube_slot", 2),
    ("ultrasonic_clean", "清洗5分钟", "timer_minutes", 5),
])
def test_station_work_orders_preserve_requested_quantities(goal, instruction, field, wanted):
    plan = validate({**work_order(goal), field: wanted}, [goal])
    check_lab_instruction(plan, instruction, require)
    assert plan[field] == wanted
    with pytest.raises(ValueError):
        check_lab_instruction(work_order(goal), instruction, require)


@pytest.mark.parametrize(("goal", "instruction"), [
    ("ultrasonic_clean", "清洗15分钟"),
    ("pipette_transfer", "转移 12 微升"),
    ("centrifuge_tube", "使用 DEMO-02"),
])
def test_station_work_orders_reject_conflicting_quantities(goal, instruction):
    with pytest.raises(ValueError):
        check_lab_instruction(work_order(goal), instruction, require)
