"""Tests for MBZUAI/ChemLab-Assets URDF-to-MJCF import, scene compilation, and joint actuation."""
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from nexus.assets.asset_registry import AssetRegistry
from nexus.assets.chemlab import chemlab_spec, import_chemlab_assets, parse_mtl_colors
from nexus.core.contracts import SceneSpec, TaskSpec
from nexus.core.registry import ROBOTS
from nexus.rendering.semantics import build_semantics
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.composer import compose_scene
from nexus.scenes.scene_registry import SceneRegistry

CHEMLAB_IDS = (
    "chemlab_mt_xpr204e",
    "chemlab_ika_plate_rctdigital",
    "chemlab_elma_elmasonics60h",
    "chemlab_metrohm_914",
    "chemlab_mt_mp70",
    "chemlab_ohaus_px224e",
)

_BOX_OBJ = """\
usemtl body_blue
v -0.04 -0.04 0.0
v  0.04 -0.04 0.0
v  0.04  0.04 0.0
v -0.04  0.04 0.0
v -0.04 -0.04 0.06
v  0.04 -0.04 0.06
v  0.04  0.04 0.06
v -0.04  0.04 0.06
f 1 2 3 4
f 5 8 7 6
f 1 5 6 2
f 2 6 7 3
f 3 7 8 4
f 4 8 5 1
"""

_SYNTH_URDF = """\
<?xml version="1.0" encoding="utf-8"?>
<robot name="demo_stirrer">
  <link name="base_link"/>
  <link name="housing">
    <visual><geometry><mesh filename="meshes/housing.obj"/></geometry></visual>
    <collision><origin xyz="0 0 0.03"/><geometry><box size="0.08 0.08 0.06"/></geometry></collision>
    <inertial><mass value="1.2"/><inertia ixx="0.002" iyy="0.002" izz="0.002" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="base_to_housing" type="fixed"><parent link="base_link"/><child link="housing"/></joint>
  <link name="knob_temp">
    <visual><geometry><mesh filename="meshes/housing.obj" scale="0.2 0.2 0.2"/></geometry></visual>
    <collision><origin xyz="0 0 0.01"/><geometry><box size="0.015 0.015 0.015"/></geometry></collision>
    <inertial><mass value="0.0"/><inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="knob_temp_joint" type="revolute">
    <parent link="housing"/><child link="knob_temp"/>
    <origin xyz="0 -0.03 0.065"/><axis xyz="0 0 1"/>
    <limit lower="0.0" upper="3.14" effort="1" velocity="1"/>
  </joint>
  <link name="foot_front_left">
    <collision><geometry><box size="0.01 0.01 0.005"/></geometry></collision>
  </link>
  <joint name="foot_front_left_height" type="prismatic">
    <parent link="housing"/><child link="foot_front_left"/>
    <origin xyz="-0.03 -0.03 0.0"/><axis xyz="0 0 1"/>
    <limit lower="-0.002" upper="0.002" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def test_parse_mtl_and_synthetic_chemlab_import_compile_and_gates(tmp_path, monkeypatch):
    import nexus.assets.chemlab as chemlab_mod

    source = tmp_path / "assets/chemlab"
    inst = source / "assets/demo_stirrer"
    (inst / "meshes").mkdir(parents=True)
    (source / "catalog").mkdir(parents=True)
    (inst / "meshes/materials.mtl").write_text("newmtl body_blue\nKd 0.1 0.3 0.8\nd 0.9\n")
    (inst / "meshes/housing.obj").write_text(_BOX_OBJ)
    (inst / "model.urdf").write_text(_SYNTH_URDF)
    (inst / "asset.contract.json").write_text("{}")
    (source / "catalog/catalog.csv").write_text(
        "id,chem_id,name,maker,model,name_zh,domain_name,path,n_components,n_joints,"
        "n_state_slots,n_capabilities,n_readouts,n_interface_points,n_sources,output_templates,"
        "panel_ui,size_x_m,size_y_m,size_z_m,glb,glb_up,urdf,contract\n"
        "instrument.demo_stirrer,CHEM-999,Demo stirrer,ACME,S1,测试搅拌器,Testing,"
        "assets/demo_stirrer,2,2,0,0,0,0,0,False,none,0.08,0.08,0.08,"
        "assets/demo_stirrer/model.glb,z,assets/demo_stirrer/model.urdf,assets/demo_stirrer/asset.contract.json\n"
    )

    colors = parse_mtl_colors(inst / "meshes/materials.mtl")
    assert colors["body_blue"] == (0.1, 0.3, 0.8, 0.9)

    monkeypatch.setattr(chemlab_mod, "ROOT", tmp_path)
    lib_assets = tmp_path / "library/assets"
    results = import_chemlab_assets(source, lib_assets, ids=["demo_stirrer"])
    assert len(results) == 1
    assert results[0]["id"] == "chemlab_demo_stirrer"
    assert results[0]["controls"] == 1  # knob_temp included; foot_front_left skipped

    # Copy built-in franka_panda and red_cube into temp library for full SceneCompiler + SceneGates test
    real_assets = AssetRegistry()
    for asset_id in ("franka_panda", "red_cube"):
        src_dir = real_assets.get(asset_id).source_dir
        dest_dir = lib_assets / (real_assets.get(asset_id).kind + "s") / asset_id
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copytree(src_dir, dest_dir)

    registry = AssetRegistry(lib_assets)
    spec = registry.get("chemlab_demo_stirrer")
    assert "knob_temp" in spec.controls
    assert not any(k.startswith("foot_") for k in spec.controls)
    assert registry.validate("chemlab_demo_stirrer")["bodies"] >= 3

    scene = SceneSpec(
        id="demo_chemlab_stage",
        robot="franka_panda",
        objects=["red_cube"],
        instruments=["chemlab_demo_stirrer"],
        layout={"mode": "fixed", "positions": {"red_cube": [0.42, -0.10], "chemlab_demo_stirrer": [0.45, 0.14, 0.0]}},
    )
    xml, meta = SceneCompiler(registry).compile(scene, tmp_path / "build", seed=0)
    assert all(meta["gates"].values())
    assert "chemlab_demo_stirrer_knob_temp_joint" == meta["instruments"]["chemlab_demo_stirrer"]["controls"]["knob_temp"]["joint"]
    model = mj.MjModel.from_xml_path(str(xml))
    sem = build_semantics(model, meta, registry)
    assert any(entry["asset"] == "chemlab_demo_stirrer" and entry["kind"] == "instrument" for entry in sem.values())


@pytest.mark.assets("chemlab")
@pytest.mark.parametrize("asset_id", CHEMLAB_IDS)
def test_registered_chemlab_assets_validate_in_mujoco(asset_id):
    registry = AssetRegistry()
    spec = registry.get(asset_id)
    assert spec.kind == "instrument"
    assert spec.geometry == {"type": "chemlab"}
    assert "chemlab" in spec.tags
    result = registry.validate(asset_id)
    assert result["bodies"] > 1
    assert result["geoms"] > 1


@pytest.mark.assets("chemlab")
def test_franka_chemlab_bench_passes_gates_semantics_and_joint_actuation(tmp_path):
    registry = AssetRegistry()
    xml, meta = SceneCompiler(registry).compile("franka_chemlab_bench", tmp_path, seed=0)
    assert meta["gates"] == {
        "gravity": True, "no_weld": True, "no_interpenetration": True, "stable": True, "reachable": True,
    }

    # Verify semantics.json maps both ChemLab instruments cleanly
    model = mj.MjModel.from_xml_path(str(xml))
    sem = build_semantics(model, meta, registry)
    assets_seen = {entry["asset"] for entry in sem.values()}
    assert {"franka_panda", "red_cube", "chemlab_mt_xpr204e", "chemlab_ika_plate_rctdigital"} <= assets_seen

    # Actuate real articulated joints (balance sliding door + hotplate rotary knob)
    data = mj.MjData(model)
    ROBOTS.get(meta["adapter"]).initialize(model, data)
    door_jnt = model.joint("chemlab_mt_xpr204e_door_left_joint")
    knob_jnt = model.joint("chemlab_ika_plate_rctdigital_knob_temperature_joint")
    door_adr, knob_adr = int(door_jnt.qposadr[0]), int(knob_jnt.qposadr[0])
    data.qpos[door_adr] = 0.08
    data.qpos[knob_adr] = 1.5
    mj.mj_forward(model, data)
    mj.mj_step(model, data, nstep=50)
    assert np.isfinite(data.qpos).all()
    assert not np.any(data.warning.number)
    assert 0.0 <= data.qpos[door_adr] <= 0.11
    assert 0.0 <= data.qpos[knob_adr] <= 20.0


@pytest.mark.assets("chemlab")
def test_compose_scene_with_chemlab_instrument(tmp_path):
    registry = AssetRegistry()
    task = TaskSpec(
        id="weigh_cube_on_chemlab_metrohm",
        instruction="Place red cube next to Metrohm 914 meter",
        robot="franka_panda",
        objects=["red_cube"],
        instruments=["chemlab_metrohm_914"],
        goal=["on:red_cube:table"],
    )
    scene, reused = compose_scene(task, registry, SceneRegistry(tmp_path))
    assert not reused
    xml, meta = SceneCompiler(registry).compile(scene, tmp_path / "composed", seed=3)
    assert xml.is_file()
    assert all(meta["gates"].values())


@pytest.mark.assets("chemlab")
def test_all_203_registered_chemlab_instruments_compile_in_mujoco():
    registry = AssetRegistry()
    chemlab_assets = [a for a in registry.list("instrument") if a.geometry.get("type") == "chemlab"]
    assert len(chemlab_assets) == 203
    for spec in chemlab_assets:
        model = chemlab_spec(spec).compile()
        assert model.nbody > 1 and model.ngeom > 1

