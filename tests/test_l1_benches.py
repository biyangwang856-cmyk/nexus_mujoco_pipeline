"""Unit & physics tests for L1 pure-physics law benches (Coulomb incline, torque-force lever, release kick)."""
from __future__ import annotations

import pytest

from nexus.physics import (
    verify_coulomb_inclined_plane,
    verify_pinch_release_and_payload_bench,
)


@pytest.mark.parametrize("mu", [0.40, 0.70, 1.00])
def test_l1_coulomb_inclined_plane_law(tmp_path, mu):
    res = verify_coulomb_inclined_plane(mu, tmp_path)
    assert res["passed"] is True, res
    assert abs(res["shift_below_mm"]) < 1.0
    assert res["shift_above_mm"] > 10.0


def test_l1_pinch_torque_force_lever_payload_and_release_kick(tmp_path):
    res = verify_pinch_release_and_payload_bench(tmp_path, mu=1.0, finger_torque_limit_nm=0.4, lever_arm_m=0.06)
    assert res["bench1_unloaded_sweep"]["passed"] is True, res["bench1_unloaded_sweep"]
    assert res["bench1_unloaded_sweep"]["saturation_frac"] == 0.0
    assert res["bench2_force_gauge"]["passed"] is True, res["bench2_force_gauge"]
    assert res["bench4_release_drop"] is not None
    assert res["bench4_release_drop"]["passed"] is True, res["bench4_release_drop"]
    assert res["bench4_release_drop"]["lateral_kick_mm"] < 2.0
    # 10 g & 25 g payloads must hold cleanly under 0.4 N*m / 6 cm -> 6.67 N clamp force,
    # while 1500 g (> analytical Coulomb ceiling 2*1.0*6.67/9.81 = 1.36 kg) must physically slip!
    by_mass = {r["mass_g"]: r for r in res["bench3_payload_curve"]}
    assert by_mass[10.0]["held"] is True
    assert by_mass[25.0]["held"] is True
    assert by_mass[1500.0]["held"] is False
