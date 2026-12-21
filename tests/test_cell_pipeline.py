"""Public tests use a tiny MJCF, no lab assets, network, GPU or reader required."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/platform"))

from cell_cycle import source
from cell_cycle import __main__ as cli
from cell_cycle.export import columns, export
from cell_cycle.render import CAMERAS
from cell_cycle.trajectory import ACTION, ACTUATORS, INSTRUMENTS, STATE, align, write_raw


def fixture():
    # Deliberately reverse the physical joint and motor orders.
    joints = STATE + INSTRUMENTS
    bodies = "".join(
        f'<body><joint name="{name}"/><geom type="sphere" size=".01"/></body>'
        for name in reversed(joints)
    )
    motors = "".join(
        f'<position name="{act}" joint="{joint}"/>'
        for act, joint in zip(ACTUATORS + INSTRUMENTS, ACTION + INSTRUMENTS, strict=True)
    )
    model = mj.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody><actuator>{motors}</actuator></mujoco>"
    )
    data = mj.MjData(model)
    initial = np.empty(mj.mj_stateSize(model, mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(model, data, initial, mj.mjtState.mjSTATE_INTEGRATION)
    t = np.arange(17) / 250
    intervals = [
        {
            "stage": i + 1,
            "first_control": i,
            "stop_control": i + 1 if i < 14 else 16,
            "start_s": t[i],
            "end_s": t[i + 1 if i < 14 else 16],
        }
        for i in range(15)
    ]
    ctrl = np.zeros((16, model.nu))
    ctrl[:, : len(ACTION)] = np.arange(16)[:, None] + np.arange(len(ACTION)) / 32
    record = dict(
        ctrl=ctrl,
        qpos=np.arange(17 * model.nq).reshape(17, -1) / 10,
        t=t,
        stage=np.minimum(np.arange(1, 18), 15),
        initial_state=initial,
    )
    return record, model, intervals


def sample_episode(raw):
    aligned = align(*fixture())
    np.savez(raw / "trajectory.npz", **aligned)
    source.dump(
        raw / "independent-acceptance.json",
        dict(completed=True, replay_matches=True, success=False, errors=[]),
    )
    for name in ("control-spec", "cameras", "timeline"):
        source.dump(raw / f"{name}.json", {})
    for name in CAMERAS:
        with av.open(str(raw / f"{name}.mp4"), mode="w") as container:
            stream = container.add_stream("libx264", rate=50)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for i in range(3):
                image = np.full((48, 64, 3), i * 32, np.uint8)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
            container.mux(stream.encode())


class TestCycle(unittest.TestCase):
    def test_alignment(self):
        record, model, intervals = fixture()
        result = align(record, model, intervals)
        self.assertEqual(result["state"].shape, (4, 39))
        self.assertEqual(result["action_chunk"].shape, (3, 5, 29))
        np.testing.assert_array_equal(result["action_chunk"][1], record["ctrl"][5:10, :29])
        np.testing.assert_array_equal(result["applied_ctrl"][1:], record["ctrl"][[0, 5, 10]])
        np.testing.assert_array_equal(result["stage_chunk"][0], [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(result["state"][:, 0], record["qpos"][::5, -1])
        np.testing.assert_array_equal(result["control_index"], [0, 5, 10, 15])

    def test_bad_input(self):
        record, model, intervals = fixture()
        record["ctrl"][0, -1] = 1
        with self.assertRaisesRegex(ValueError, "equipment"):
            align(record, model, intervals)
        record["ctrl"][0, -1] = 0
        record["stage"][3] = 1
        with self.assertRaisesRegex(ValueError, "stage"):
            align(record, model, intervals)
        record["t"][1] = np.nan
        with self.assertRaisesRegex(ValueError, "250 Hz"):
            align(record, model, intervals)

    def test_manifest_mismatch(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scene.xml").write_bytes(b"changed")
            with patch.object(source, "entries", return_value=[("scene.xml", "0" * 64)]):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    source.verify(root)

    def test_review_and_training_gate(self):
        with TemporaryDirectory() as folder:
            raw = Path(folder)
            sample_episode(raw)
            with self.assertRaisesRegex(ValueError, "strict physical acceptance"):
                export(raw, raw / "train", review=False)
            self.assertFalse((raw / "train").exists())
            review = raw / "review"
            export(raw, review, review=True)
            info = json.loads((review / "meta/info.json").read_bytes())
            self.assertEqual(info["splits"], {"validation": "0:1"})
            self.assertEqual(info["features"]["action_chunk"]["shape"], [145])
            self.assertEqual(len(list(review.rglob("*.mp4"))), 3)
            data = pq.read_table(next((review / "data").rglob("*.parquet")))
            self.assertEqual(data["action"][1].as_py()[0], 5)
            self.assertEqual(data["action_chunk"][1].as_py()[-29], 9)
            source.dump(
                raw / "independent-acceptance.json", dict(completed=True, replay_matches=False)
            )
            with self.assertRaisesRegex(ValueError, "reproducible"):
                export(raw, review, review=True)

    def test_pipeline_modes(self):
        checks = {"files": {"timeline.npz": "123"}, "scene_sha256": "abc"}
        report = dict(passed=True, timeline_sha256="123", scene_sha256="abc")
        verdict = dict(passed=False, completed=True, errors=[], failures=["contact"])
        with (
            TemporaryDirectory() as folder,
            patch.object(cli, "verify", return_value=checks),
            patch("cell_cycle.trajectory.write_raw", return_value=3),
            patch("cell_cycle.acceptance.evaluate", return_value=verdict),
            patch("cell_cycle.replay.run", return_value=report) as replay,
            patch("cell_cycle.render.render_videos", return_value={}) as render,
            patch("cell_cycle.export.export", side_effect=lambda raw, dest, **kw: dest.mkdir()),
            patch.object(cli, "verify_dataset") as reader,
        ):
            root = Path(folder)
            strict = cli.run(root, root / "strict", review=False, reader=None)
            self.assertEqual(strict["status"], "rejected")
            render.assert_not_called()
            review = cli.run(root, root / "review", review=True, reader=None)
            self.assertTrue(review["replay_matches"])
            self.assertEqual(review["episodes"], [])
            self.assertEqual(review["status"], "review_only")
            self.assertTrue((root / "review" / review["review_path"]).is_dir())
            replay.return_value = dict(passed=False)
            failed = cli.run(root, root / "failed", review=True, reader=None)
            self.assertEqual(failed["status"], "rejected")
            replay.reset_mock()
            imported = cli.run(root, root / "import", review=True, recording_only=True, reader=None)
            self.assertIsNone(imported["replay_matches"])
            replay.assert_not_called()
            self.assertFalse(imported["physical_acceptance"])
            with self.assertRaisesRegex(ValueError, "review only"):
                cli.run(root, root / "invalid", review=False, recording_only=True, reader=None)
            reader.side_effect = RuntimeError("reader error")
            with self.assertRaisesRegex(RuntimeError, "reader error"):
                cli.run(root, root / "bad", review=True, recording_only=True, reader=None)
            self.assertFalse((root / "bad/review").exists())
            self.assertEqual(json.loads((root / "bad/job.json").read_bytes())["status"], "failed")

    @unittest.skipUnless(os.environ.get("CELL_CYCLE_SOURCE"), "requires authorized recording")
    def test_recording(self):
        folder = Path(os.environ["CELL_CYCLE_SOURCE"])
        source.verify(folder)
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self.assertEqual(write_raw(folder, raw), 7635)
            arrays = columns(raw)
            with np.load(raw / "timeline.npz", allow_pickle=False) as native:
                self.assertEqual(native["qpos"].shape, (38177, 160))
                np.testing.assert_array_equal(
                    arrays["stage_chunk"][0].ravel(), native["stage"][:38175]
                )
                np.testing.assert_array_equal(
                    arrays["action_chunk"][0].reshape(-1, 29)[:, 3:17],
                    native["ctrl"][:38175, 2:16].astype(np.float32),
                )
            self.assertEqual(len((raw / "physics.jsonl").read_bytes().splitlines()), 7636)
