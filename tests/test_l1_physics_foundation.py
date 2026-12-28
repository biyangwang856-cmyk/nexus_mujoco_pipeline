"""L1 Physics Foundation Verification Suite (Tiers 0-3).

Verifies:
- Tier 0: PhysicsLibrary YAML truth table & strict domain-name isolation in nexus/physics/
- Tier 1: Compile-time MuJoCo contact-mixing, bitmask self-collision, ccd_tolerance, multiccd,
          soft-contact dilution (4 ms + 20 ms -> 12 ms), and thin-body tunneling detection & cure
- Tier 2: Source XML SHA256 manifest + post-compile MjModel geometry integrity (catches 30% scaling
          and in-memory injected helper collision boxes after SHA256 verification)
- Tier 3: Real-world physics conservation (free-fall g=9.81, 0.30 mm ultra-thin wafer impact without
          tunneling or blowup, and 0.5/0.25/0.125 ms multi-timestep convergence)
"""
from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from nexus import ROOT
from nexus.physics import (
    PhysicsLibrary,
    apply_l1_physics_xml,
    audit_compiled_physics,
    fingerprint_source_asset,
    mix_contact_params,
    verify_native_geometry_integrity,
)
from nexus.scenes.compiler import SceneCompiler


# ---------------------------------------------------------------------------
# Tier 0: Single-Source-of-Truth YAML Library & Domain-Name Isolation
# ---------------------------------------------------------------------------


def test_l1_physics_library_loads_all_profiles_and_core_stays_domain_free():
    lib = PhysicsLibrary()
    eng = lib.engine()
    assert eng["option"]["timestep"] == pytest.approx(0.0005)
    assert eng["option"]["ccd_tolerance"] == pytest.approx(1e-10)
    assert eng["flags"]["multiccd"] == "enable"

    mats = lib.materials()
    for required in ("lab_bench", "silicone_fingertip", "stainless_steel", "pp_pe_separator"):
        assert required in mats
        assert mats[required]["condim"] == 6
        assert mats[required]["friction"][0] <= 1.1

    o6 = lib.robot("o6")
    assert o6["sdk_to_mjcf_channel_map"] == [1, 0, 2, 3, 4, 5]
    assert len(o6["actuators"]["torque_limit_nm"]) == 6
    assert lib.robot("g2")["arm"]["torque_limit_nm"] == [60.0] * 7

    # Ensure nexus/physics/ stays 100% free of robot/task/asset domain IDs
    forbidden = re.compile(
        r"(?<![a-z0-9])(?:franka|panda|g2|o6|linkerhand_o6|battery_lab|cell_cycle|separator|tweezers)(?![a-z0-9])",
        re.IGNORECASE,
    )
    hits = []
    for path in (ROOT / "nexus" / "physics").rglob("*.py"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for m in forbidden.finditer(line):
                hits.append(f"{path.relative_to(ROOT)}:{lineno} {m[0]}")
    assert not hits, "\n".join(hits)


# ---------------------------------------------------------------------------
# Tier 1: Compile-Time Contact Mixer, Bitmask & Engine Audit (Before vs After)
# ---------------------------------------------------------------------------


def test_l1_contact_mixer_catches_12ms_dilution_zero_bitmask_and_thin_tunneling(tmp_path):
    # Minimal MJCF exhibiting all 4 classic L1 defects:
    # 1. default ccd_tolerance=1e-6 & multiccd disabled
    # 2. table at default 20 ms solref diluting a 4 ms object to 12 ms
    # 3. 0.30 mm thin disc with default 1.0 mm solimp.width (3.3x thicker than the wafer!)
    # 4. articulated link with broken self-collision mask contype=2, conaffinity=5 (2 & 5 == 0)
    raw_xml = tmp_path / "defective_scene.xml"
    raw_xml.write_text(
        """<mujoco model="l1_defect_probe">
  <option timestep="0.0005" gravity="0 0 -9.81">
    <flag multiccd="disable"/>
  </option>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.5 0.5 0.02" contype="1" conaffinity="1"/>
    <body name="articulated_finger" pos="0 0 0.20">
      <joint name="j_finger" type="hinge" axis="0 1 0"/>
      <geom name="finger_link" type="capsule" size="0.008 0.02" contype="2" conaffinity="5" mass="0.02"/>
    </body>
    <body name="rigid_block" pos="0.10 0 0.02">
      <freejoint/>
      <geom name="block_geom" type="box" size="0.02 0.02 0.02" mass="0.025"
            contype="1" conaffinity="1" solref="0.004 1"/>
    </body>
    <body name="thin_disc" pos="-0.10 0 0.001">
      <freejoint/>
      <geom name="disc_geom" type="cylinder" size="0.009 0.00015" mass="0.00006"
            contype="1" conaffinity="1" solref="0.004 1"/>
    </body>
  </worldbody>
</mujoco>""",
        encoding="utf-8",
    )

    model_before = mj.MjModel.from_xml_path(str(raw_xml))
    # Verify exact MuJoCo arithmetic dilution: (4 ms + 20 ms) / 2 = 12 ms!
    mix_bt = mix_contact_params(
        model_before, model_before.geom("block_geom").id, model_before.geom("table").id
    )
    assert mix_bt.can_collide is True
    assert mix_bt.solref[0] == pytest.approx(0.012, abs=1e-4)

    before = audit_compiled_physics(model_before)
    assert before.passed is False
    codes = {b["code"] for b in before.blockers}
    assert "ccd_tolerance" in codes
    assert "multiccd_disabled" in codes
    assert "self_collision_bitmask_zero" in codes
    assert "soft_contact_dilution" in codes
    assert "thin_body_tunneling" in codes

    # Fix the broken bitmask on finger_link, then apply L1 physics standardizer
    fixed_src = tmp_path / "mask_fixed.xml"
    fixed_src.write_text(
        raw_xml.read_text(encoding="utf-8").replace('contype="2" conaffinity="5"', 'contype="1" conaffinity="1"'),
        encoding="utf-8",
    )
    l1_xml = tmp_path / "l1_clean.xml"
    apply_l1_physics_xml(fixed_src, l1_xml)

    model_after = mj.MjModel.from_xml_path(str(l1_xml))
    after = audit_compiled_physics(model_after)
    assert after.passed is True, after.format_text()
    assert after.engine["ccd_tolerance"] == pytest.approx(1e-10)
    assert after.engine["multiccd"] is True

    # Confirm dilution & tunneling are eliminated
    mix_bt_after = mix_contact_params(
        model_after, model_after.geom("block_geom").id, model_after.geom("table").id
    )
    assert mix_bt_after.solref[0] <= 0.004
    mix_dt_after = mix_contact_params(
        model_after, model_after.geom("disc_geom").id, model_after.geom("table").id
    )
    assert mix_dt_after.solimp[2] <= 0.00005 + 1e-9  # <= 0.05 mm on 0.30 mm disc!


def test_l1_before_after_on_real_franka_scene(tmp_path):
    xml, _ = SceneCompiler().compile("franka_tabletop_cubes", tmp_path / "orig", seed=0)
    before = audit_compiled_physics(xml)
    before_codes = {b["code"] for b in before.blockers}
    assert "ccd_tolerance" in before_codes
    assert "soft_contact_dilution" in before_codes
    assert "self_collision_bitmask_zero" in before_codes  # catches panda_link0..7 contype=2, conaffinity=1!

    l1_xml = Path(xml).parent / "scene_l1.xml"
    apply_l1_physics_xml(xml, l1_xml, enable_self_collision=True)
    after = audit_compiled_physics(l1_xml)
    assert after.passed is True, after.format_text()


# ---------------------------------------------------------------------------
# Tier 2: Source XML SHA256 & Post-Compile MjModel Geometry Integrity
# ---------------------------------------------------------------------------


def test_l1_native_integrity_catches_in_memory_scaling_and_injected_helper_boxes(tmp_path):
    native_xml = tmp_path / "instrument_native.xml"
    native_xml.write_text(
        """<mujoco model="native_scale">
  <worldbody>
    <body name="bench_scale" pos="0 0 0.05">
      <geom name="housing" type="box" size="0.10 0.08 0.04" contype="1" conaffinity="1"/>
      <geom name="pan" type="cylinder" pos="0 0 0.045" size="0.04 0.004" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>""",
        encoding="utf-8",
    )

    manifest = fingerprint_source_asset(native_xml)
    assert manifest["file_count"] == 1 and manifest["missing"] == []
    assert len(manifest["manifest_sha256"]) == 64

    # 1. Untouched compiled scene passes 100%
    clean_model = mj.MjModel.from_xml_path(str(native_xml))
    ok_rep = verify_native_geometry_integrity(clean_model, native_xml, "bench_scale", native_root_body="bench_scale")
    assert ok_rep.passed is True, ok_rep.format_text()

    # 2. Tamper A: scale housing horizontally by 30% (like the historical balance bug in Design Doc §1.4)
    scaled_xml = tmp_path / "instrument_scaled_30pct.xml"
    scaled_xml.write_text(
        native_xml.read_text(encoding="utf-8").replace('size="0.10 0.08 0.04"', 'size="0.13 0.08 0.04"'),
        encoding="utf-8",
    )
    scaled_rep = verify_native_geometry_integrity(
        mj.MjModel.from_xml_path(str(scaled_xml)), native_xml, "bench_scale", native_root_body="bench_scale"
    )
    assert scaled_rep.passed is False
    assert any("scale tampered" in m for m in scaled_rep.mismatches)

    # 3. Tamper B: inject 1 invisible helper push block AFTER SHA256 check
    injected_xml = tmp_path / "instrument_injected_helper.xml"
    tree = ET.parse(native_xml)
    body = tree.find(".//body[@name='bench_scale']")
    ET.SubElement(body, "geom", name="secret_helper_paddle", type="box", size="0.01 0.01 0.03", rgba="0 0 0 0")
    tree.write(injected_xml, encoding="utf-8")
    inj_rep = verify_native_geometry_integrity(
        mj.MjModel.from_xml_path(str(injected_xml)), native_xml, "bench_scale", native_root_body="bench_scale"
    )
    assert inj_rep.passed is False
    assert any("geom count changed" in m for m in inj_rep.mismatches)


# ---------------------------------------------------------------------------
# Tier 3: Real-World Physics Conservation & Multi-Timestep Convergence
# ---------------------------------------------------------------------------


def test_l1_thin_wafer_free_fall_conservation_no_tunneling_and_timestep_convergence(tmp_path):
    """Drop a 0.30 mm (0.06 g) disc from 60 mm onto an L1 rigid benchtop:
    1. Free-fall vertical velocity/acceleration matches g=9.81 m/s^2 with zero lateral drift.
    2. Impact settles flat with penetration < 0.05 mm, zero tunneling, zero MuJoCo warnings.
    3. Multi-timestep refinement (0.5 ms -> 0.25 ms -> 0.125 ms) converges within 0.05 mm.
    """
    base_xml = tmp_path / "wafer_drop_raw.xml"
    base_xml.write_text(
        """<mujoco model="thin_wafer_drop">
  <option timestep="0.0005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.3 0.3 0.02" contype="1" conaffinity="1"/>
    <body name="wafer" pos="0 0 0.06015">
      <freejoint/>
      <geom name="wafer_geom" type="cylinder" size="0.009 0.00015" mass="0.00006"
            contype="1" conaffinity="1" friction="0.42 0.006 0.0004"/>
    </body>
  </worldbody>
</mujoco>""",
        encoding="utf-8",
    )
    l1_xml = tmp_path / "wafer_drop_l1.xml"
    apply_l1_physics_xml(base_xml, l1_xml)
    audit = audit_compiled_physics(l1_xml)
    assert audit.passed is True, audit.format_text()

    resting_z = []
    for dt in (0.0005, 0.00025, 0.000125):
        model = mj.MjModel.from_xml_path(str(l1_xml))
        model.opt.timestep = dt
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        bid = model.body("wafer").id

        # 1. Pure free fall for 0.08 s (falls 0.5*9.81*0.08^2 = 31.4 mm, still 28.6 mm above bench)
        n_free = round(0.08 / dt)
        mj.mj_step(model, data, nstep=n_free)
        expected_vz = -9.81 * (n_free * dt)
        assert abs(float(data.qvel[2]) - expected_vz) < 1e-4
        assert float(np.linalg.norm(data.xpos[bid, :2])) < 1e-8

        # 2. Impact & settle for another 0.32 s (total 0.40 s)
        n_rest = round(0.32 / dt)
        mj.mj_step(model, data, nstep=n_rest)
        mj.mj_forward(model, data)
        assert int(np.sum(data.warning.number)) == 0
        z_final = float(data.xpos[bid, 2])
        # Must rest on top of z=0 bench at z ~ half_thickness = 0.00015 m (NEVER tunnel below 0!)
        assert z_final > 0.00010, f"Wafer tunneled at dt={dt}: z={z_final*1000:.4f} mm"
        assert z_final < 0.00030, f"Wafer bounced/hovered at dt={dt}: z={z_final*1000:.4f} mm"
        # Flat orientation (normal aligns with +Z)
        z_axis_z = float(data.xmat[bid].reshape(3, 3)[2, 2])
        assert abs(z_axis_z) > 0.999
        resting_z.append(z_final)

    # 3. Multi-timestep convergence across 4x dt refinement (< 0.05 mm spread)
    spread_mm = (max(resting_z) - min(resting_z)) * 1000.0
    assert spread_mm < 0.05, f"Resting height did not converge across dt: {resting_z}"


@pytest.mark.assets("battery-lab", "battery-lab-full", "linkerhand_o6")
def test_l1_before_after_audit_on_o6_coin_cell_stage(tmp_path):
    xml, _ = SceneCompiler().compile("o6_coin_cell_stage", tmp_path / "orig", seed=0)
    before = audit_compiled_physics(xml)
    before_codes = {b["code"] for b in before.blockers}
    assert "ccd_tolerance" in before_codes
    assert "soft_contact_dilution" in before_codes
    assert "thin_body_tunneling" in before_codes

    l1_xml = Path(xml).parent / "scene_l1.xml"
    apply_l1_physics_xml(xml, l1_xml)
    after = audit_compiled_physics(l1_xml)
    assert after.passed is True, after.format_text()
    assert after.engine["ccd_tolerance"] == pytest.approx(1e-10)
    assert after.engine["multiccd"] is True
