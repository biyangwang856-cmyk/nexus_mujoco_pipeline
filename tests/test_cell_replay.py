"""Exercise the real integration loop with a small, self-contained station."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from cell_cycle import replay, source
from cell_cycle.hydraulic_press import Circuit, COMPLIANCE, PISTON_AREA
from cell_cycle.pickup_model import build_model


class PumpTest(unittest.TestCase):
    def test_mid_travel_and_back_pressure_reduce_delivery(self):
        # Both cutoffs are at half-scale, leaving one quarter of the extra flow.
        pump = Circuit(pressure=87000.0)
        pump.advance(0.00025, 0.001, 1.4, (0.036 + 0.0415) / 2)
        self.assertAlmostEqual(pump.volume * 1e9, 0.95 * (1 + 7 / 4))

    def test_rapid_fill_load_return_and_relief(self):
        pump = Circuit()
        force, torque = pump.advance(0.00025, 0.0005, 1.4, 0.0)
        self.assertAlmostEqual(pump.volume * 1e9, 3.8)
        self.assertAlmostEqual(force, PISTON_AREA * pump.volume / COMPLIANCE)
        self.assertLess(torque, 0.0)
        # Retraction cannot drive the handle, and a closed valve retains oil.
        self.assertEqual(pump.advance(0.00025, -1.0, 1.4, 0.0), (force, 0.0))
        pump.advance(0.00025, 1.0, 1.4, 0.0)
        self.assertAlmostEqual(pump.pressure, 5_000_000.0, places=6)
        pump.advance(0.00025, 0.0, 0.1, 0.0)
        self.assertLess(pump.pressure, 5_000_000.0)
        pump.advance(0.00025, 0.0, 0.1, 0.04)
        self.assertEqual(pump.pressure, 0.0)


def _fixture(folder):
    # One gravity-free control interval per stage. The freely moving test
    # joint makes an incorrect command observable in the next position.
    names = [
        "arm",
        "press_ram_slide",
        "press_pump_hinge",
        "press_valve_hinge",
        "press_unload_slide",
    ]
    names.extend(f"crimp_hinge_{i:02d}" for i in range(32))
    joints = "".join(
        f'<body><joint name="{name}"/>'
        '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>'
        for name in names
    )
    geoms = ["tw_blade_a", "tw_blade_b", "metal_spacer_body"]
    geoms.extend(f"inner_liner_{i:02d}" for i in range(32))
    ring = "".join(f'<geom name="{name}" size=".001"/>' for name in geoms)
    motors = ["robot", *replay.INSTRUMENTS, *(k + "_target" for k in replay.BASE)]
    commands = "".join(f'<motor name="{name}" joint="arm"/>' for name in motors)
    (folder / "parts").mkdir()
    (folder / "parts" / "station.xml").write_text(
        f"<mujocoinclude><worldbody>{joints}</worldbody></mujocoinclude>",
        encoding="utf8",
    )
    (folder / "scene.xml").write_text(
        '<mujoco><option gravity="0 0 0" timestep=".00025"/>'
        '<worldbody><body name="assembly_block"/>'
        f'<body name="closing_cup">{ring}</body></worldbody>'
        '<include file="parts/station.xml"/>'
        f"<actuator>{commands}</actuator></mujoco>",
        encoding="utf8",
    )
    (folder / "hydraulic_press.py").write_text(
        "raise AssertionError('external code')\n", encoding="utf8"
    )
    m = build_model(folder / "scene.xml", retainer=True)
    d = mj.MjData(m)
    states = [replay.state(m, d)]
    for _ in range(15):
        mj.mj_step(m, d, nstep=16)
        states.append(replay.state(m, d))
    parts = ["lower", "dose", "lid", "press"]
    edges = np.array([0, 6, 8, 10, 15])
    data = dict(
        qpos=np.zeros((16, m.nq)),
        ctrl=np.zeros((15, m.nu)),
        stage=np.r_[1:16, 15],
        t=np.arange(16) * 0.004,
        dt=0.00025,
        solver_steps=np.full(15, 16),
        boundary_states=np.array(states)[edges],
        initial_state=states[0],
        terminal_state=states[-1],
        state_rows=edges,
        source_parts=parts,
        blade_update=[3, 4],
        retainer=True,
        press_start=10,
        pump_start=12,
        roll=0.005,
        ramp=0.0,
        trace=np.zeros((6, 7)),
        plastic=np.zeros(32),
    )
    manifest = dict(
        duration_s=0.06,
        solver_steps=240,
        intervals=[
            dict(
                stage=i + 1,
                first_control=i,
                stop_control=i + 1,
                start_s=i * 0.004,
                end_s=(i + 1) * 0.004,
            )
            for i in range(15)
        ],
        sources=[
            dict(operation=name, start_control=int(a), stop_control=int(b))
            for name, a, b in zip(parts, edges[:-1], edges[1:], strict=True)
        ],
        press=dict(
            activation_s=0.04,
            pump_enabled_s=0.048,
            rolling_friction=0.005,
            transition_s=0.0,
            retainer=True,
        ),
    )
    return data, manifest


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "装配 工位"
        self.folder.mkdir()
        self.output = Path(tmp.name) / "raw"
        self.pins = Path(tmp.name) / "input.sha256"
        self.data, self.metadata = _fixture(self.folder)

    def save(self):
        archive = self.folder / "timeline.npz"
        np.savez(archive, **self.data)
        self.metadata["timeline_sha256"] = source.digest(archive)
        source.dump(self.folder / "timeline.json", self.metadata)
        self.pins.write_text(
            "".join(
                f"{source.digest(self.folder / name)}  {name}\n"
                for name in [
                    "scene.xml",
                    "parts/station.xml",
                    "timeline.json",
                    "timeline.npz",
                ]
            ),
            encoding="utf8",
        )

    def replay(self):
        with patch.object(source, "MANIFEST", self.pins), redirect_stdout(StringIO()):
            report = replay.run(self.folder, self.output)
        self.assertEqual(json.loads((self.output / "replay.json").read_bytes()), report)
        self.assertEqual(report["passed"], report["replay_matches"])
        self.assertEqual(report["passed"], not report["errors"])
        return report

    def test_full_forward_and_corrupt_archive(self):
        self.save()
        report = self.replay()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["physics_steps"], 240)
        self.assertEqual(report["matched_positions"], 16)
        self.assertEqual(len(report["source_boundaries"]), 5)
        self.assertEqual(report["press_trace_samples"], 6)
        self.assertEqual(report["max_qpos_error"], 0.0)
        # A failed rerun must replace a stale successful report.
        (self.folder / "timeline.npz").write_bytes(b"broken")
        self.assertFalse(self.replay()["passed"])

    def test_external_forces_rejected_before_stepping(self):
        m = build_model(self.folder, retainer=True)
        d = mj.MjData(m)
        d.qfrc_applied[0] = 1.0
        self.data["initial_state"] = replay.state(m, d)
        self.data["boundary_states"][0] = self.data["initial_state"]
        self.save()
        report = self.replay()
        self.assertFalse(report["passed"])
        self.assertIn("initial state", report["errors"][0])

    def test_integration_never_reloads_reference_poses(self):
        self.save()
        with patch.object(mj, "mj_setState", wraps=mj.mj_setState) as load:
            self.assertTrue(self.replay()["passed"])
            self.assertEqual(load.call_count, 1)

    def test_first_motion_mismatch(self):
        self.data["ctrl"][0, 0] = 1.0
        self.save()
        result = self.replay()
        self.assertFalse(result["passed"])
        self.assertEqual(result["errors"][0]["row"], 1)
        self.assertGreater(result["max_qpos_error"], 0)

    def test_invalid_or_divergent_reference(self):
        for key, idx, value in [
            ("qpos", (15, 0), 1.0e-14),
            ("solver_steps", 2, 0),
            ("state_rows", 2, 6),
            ("stage", 3, 2),
            ("t", 5, 0.100),
            ("boundary_states", (2, 8), 0.001),
            ("terminal_state", 1, 1.0),
            ("pump_start", None, 15),
            ("ctrl", (1, 1), 1.0),
            ("ctrl", (9, 0), np.nan),
            ("trace", (5, 4), 1.0),
            ("plastic", 31, 1.0),
        ]:
            with self.subTest(key=key, index=idx):
                original = self.data[key]
                if idx is None:
                    self.data[key] = value
                else:
                    self.data[key] = original.copy()
                    self.data[key][idx] = value
                self.save()
                self.assertFalse(self.replay()["passed"])
                self.data[key] = original
