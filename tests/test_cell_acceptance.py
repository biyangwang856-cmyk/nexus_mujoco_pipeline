"""Fast native-step checks, plus optional tests on the authenticated source directory."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cell_cycle import acceptance as audit


class EvidenceTest(unittest.TestCase):
    def test_empty_source_cannot_pass(self):
        with TemporaryDirectory() as temp:
            result = audit.evaluate(Path(temp))
        self.assertFalse(result["completed"])
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["stages"]), 15)
        self.assertTrue(all(not item["passed"] for item in result["stages"]))
        for path in audit.REQUIRED_FILES:
            self.assertIn(f"Missing {path}", result["errors"])

    def test_malformed_summary(self):
        with TemporaryDirectory() as temp:
            source = Path(temp)
            for name in audit.REQUIRED_FILES:
                path = source / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            for bad in ("{", '{"stages":[]}', '{"stages":[NaN]}'):
                with self.subTest(summary=bad):
                    (source / "measurements.json").write_text(bad, encoding="utf8")
                    result = audit.evaluate(source)
                    self.assertTrue(result["errors"])
                    self.assertFalse(result["passed"])
                    self.assertFalse(result["completed"])
                    json.dumps(result, allow_nan=False)

    def test_native_runs_include_both_ends(self):
        mask = np.array([True, True, False, False, True, False, True, True, True])
        self.assertEqual(audit._runs(mask), dict(steps=6, segments=3, longest_ms=0.75))
        self.assertEqual(audit._runs(~np.ones(8, bool)), dict(steps=0, segments=0, longest_ms=0.0))

    def test_one_finger_unloaded_during_successful_dose(self):
        force = {
            k: np.ones(6) for k in (*audit.LEFT, "tip_socket", "rh_thumb_distal", "rh_index_distal")
        }
        force["rh_thumb_distal"][1:3] = 0.0
        none = dict(steps=0, segments=0, longest_ms=0.0)
        stage = audit._Stage(
            7,
            dict(
                min_left_grip_load_N=3.0,
                max_normal_load_N={k: 1.0 for k in force},
                left_grip_below_10uN=none,
                both_grip_pads_below_10uN=none,
            ),
        )
        pads = ("rh_thumb_distal", "rh_index_distal")
        counts = audit._grip(stage, force, pads, slice(None))
        self.assertEqual(counts["rh_thumb_distal"], 2)
        self.assertEqual(counts["rh_index_distal"], 0)
        self.assertFalse(stage.result()["passed"])
        self.assertTrue(stage.result()["completed"])
        # Falsifying the summary about simultaneous unloading is an input error.
        force["rh_index_distal"][2] = 0.0
        with self.assertRaisesRegex(ValueError, "both_grip_pads"):
            audit._grip(stage, force, pads, slice(None))

    def test_time_or_channel_corruption(self):
        for keys, values in [
            (["a", "a"], np.ones((4, 2))),
            (["a", "b"], np.ones((3, 2))),
            (["a", "b"], np.full((4, 2), np.nan)),
            (["a", "b"], -np.ones((4, 2))),
        ]:
            with self.subTest(labels=keys, shape=values.shape):
                data = {"label": np.asarray(keys), "normal_N": values}
                with self.assertRaises(ValueError):
                    audit._loads(data, "upper", 4)


@unittest.skipUnless(
    os.environ.get("CELL_CYCLE_SOURCE"), "Set CELL_CYCLE_SOURCE to the G2/O6 data directory"
)
class RecordedEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.source = Path(os.environ["CELL_CYCLE_SOURCE"])

    def test_whole_recording_is_complete_but_fails_strict_checks(self):
        result = audit.evaluate(self.source)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["completed"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["source_verdicts"], dict(lower=False, meter=False, lid=False))
        self.assertEqual([s["stage"] for s in result["stages"]], list(range(1, 16)))
        failed = {s["stage"] for s in result["stages"] if not s["passed"]}
        self.assertEqual(failed, {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15})
        m = {s["stage"]: s["metrics"] for s in result["stages"]}
        self.assertEqual(m[4]["blade_stop_steps"] + m[6]["blade_stop_steps"], 15027)
        self.assertAlmostEqual(m[5]["paper_height_range_during_center_check_mm"], 0.016697, places=5)
        self.assertEqual((m[7]["retained_uL"], m[8]["dispensed_uL"]), (100.0, 100.0))
        self.assertGreater(m[10]["tilt_deg"], 0.5)
        self.assertEqual(m[11]["no_blade_load_during_transfer"]["steps"], 0)
        self.assertEqual(m[12]["both_grip_pads_below_10uN_until_release"]["longest_ms"], 4.25)
        self.assertEqual(m[13]["lever_strokes"], 10)
        self.assertGreater(m[13]["pressure_native"]["max_contact_depth_mm"], 4)
        self.assertEqual(m[14]["pressure_end_MPa"], 0)
        self.assertEqual(m[15]["no_finger_load_after_lift_until_release"]["steps"], 3)
        self.assertEqual(m[15]["table_support_fraction_last_half_second"], 1)
        json.dumps(result, allow_nan=False)

    def test_no_green_result_from_missing_or_forged_verdict(self):
        read = audit._json
        for bad in ("absent", None, 1, "true", True):

            def substitute(path):
                result = read(path)
                if path.stem in ("lower", "meter", "lid"):
                    if bad == "absent":
                        del result["passed"]
                    else:
                        result["passed"] = bad
                return result

            with self.subTest(value=bad), patch.object(audit, "_json", side_effect=substitute):
                result = audit.evaluate(self.source)
                self.assertFalse(result["passed"])
                if bad is not True:
                    self.assertTrue(result["errors"])
                    self.assertFalse(result["completed"])
                else:
                    self.assertTrue(any("Cap tilt" in item for item in result["failures"]))

    def test_discarded_failure_evidence_is_audit_error(self):
        read = audit._json

        def discard(path):
            data = read(path)
            if path.name == "measurements.json":
                del data["stages"][14]["no_finger_load_after_lift_until_release"]
            return data

        with patch.object(audit, "_json", side_effect=discard):
            result = audit.evaluate(self.source)
        self.assertFalse(result["passed"])
        self.assertFalse(result["completed"])
        self.assertIn("no_finger_load_after_lift_until_release", result["errors"][0])


if __name__ == "__main__":
    unittest.main()
