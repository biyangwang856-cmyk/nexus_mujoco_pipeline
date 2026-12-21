"""Evaluate the recorded G2/O6 cycle. No simulation, source imports or writes.

A completed manipulation can fail a strict contact check. The original group
verdicts are additional vetoes, never a substitute for the native-step audit.
The caller verifies source.sha256 before this module reads the data.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np


GROUPS = (("lower", 1, 6), ("meter", 7, 8), ("lid", 9, 10), ("upper", 11, 15))
REQUIRED_FILES = (
    "measurements.json",
    "timeline.npz",
    "meter.npz",
    "records/sampled_contacts.json",
    "records/lower.npz",
    "records/lid.npz",
    "records/upper.npz",
    "records/press_native.npz",
    *(f"records/{name}.json" for name, _, _ in GROUPS),
)
# The 250 Hz geometric observations establish contact locations, not loads.
ACTIONS = (
    ("取镊", "pickup_from_blue_lid pickup_from_red_lid"),
    ("旋腕对槽", ""),
    ("底壳落座", "bottom_shell"),
    ("隔膜入壳", "separator_placement"),
    ("镊尖微调", "separator_alignment"),
    ("叠金属垫片", "metal_spacer"),
    ("双手吸液", "pinky_on_plunger_aspirate"),
    ("移液滴加", "pinky_on_plunger_dispense"),
    ("取盖合壳", "cap_placement"),
    ("轻压调平", "cap_alignment"),
    ("整件入模", "blade_a_on_stack blade_b_on_stack stack_on_lower_die"),
    ("镊子归盒", "return_to_blue_lid return_to_red_lid"),
    ("手动压封", "lever stack_on_upper_die"),
    ("转阀卸压", "release_valve"),
    ("取件落桌", "thumb_on_cell index_on_cell cell_on_table tool_on_blue_lid tool_on_red_lid"),
)
PARTS = {"assembly_cup": 0, "white_disc": 53, "metal_spacer": 60, "closing_cup": 7}
LEFT = ("lh_thumb_distal", "lh_index_distal", "lh_middle_distal")
THRESHOLD = 1e-5
HZ = 4000
HOLD = 16


@dataclass
class _Stage:
    number: int
    metrics: dict = field(default_factory=dict)
    incomplete: list = field(default_factory=list)
    failures: list = field(default_factory=list)

    def outcome(self, condition, message):
        if not condition:
            self.incomplete.append(message)

    def strict(self, condition, message):
        if not condition:
            self.failures.append(message)

    def result(self):
        return dict(
            stage=self.number,
            action=ACTIONS[self.number - 1][0],
            time_s=self.metrics.get("time_s"),
            completed=not self.incomplete,
            passed=not self.incomplete and not self.failures,
            failures=self.incomplete + self.failures,
            metrics=self.metrics,
        )


def _require(ok, field_name):
    if not ok:
        raise ValueError(f"Invalid or inconsistent evidence: {field_name}")


def _same(actual, recorded, name):
    a, b = np.asarray(actual), np.asarray(recorded)
    _require(
        a.shape == b.shape
        and a.dtype.kind in "iuf"
        and b.dtype.kind in "iuf"
        and np.allclose(a, b, atol=1e-8, rtol=0),
        name,
    )


def _json(path):
    value = json.loads(path.read_bytes())
    _require(isinstance(value, dict), path.name)
    json.dumps(value, allow_nan=False)
    return value


def _array(f, key, shape):
    a = f[key]
    _require(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(), key)
    return a


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return dict(
        steps=int(mask.sum()),
        segments=len(edges) // 2,
        longest_ms=float(np.diff(edges)[::2].max(initial=0)) * 1000 / HZ,
    )


def _verify_runs(mask, recorded, name):
    stats = _runs(mask)
    for key, value in stats.items():
        _same(value, recorded[key], f"{name}.{key}")
    return stats


def _timeline(source, stages, summary):
    rows = summary["stages"]
    _require(len(rows) == len(stages), "15 measured stages")
    n = summary["steps"] // HOLD
    _require(type(n) is int and n > 0 and n * HOLD == summary["steps"], "step count")
    with np.load(source / "timeline.npz", allow_pickle=False) as f:
        q = _array(f, "qpos", (n + 1, 160))
        t = _array(f, "t", (n + 1,))
        labels = _array(f, "stage", (n + 1,))
        _same(t, np.arange(n + 1) * HOLD / HZ, "timeline clock")
        _same(
            [summary["duration_s"], summary["dt"], float(f["dt"])], [t[-1], 1 / HZ, 1 / HZ], "timebase"
        )
        _require(np.all(_array(f, "solver_steps", (n,)) == HOLD), "solver_steps")
        _require(summary["ctrl_hold_histogram"] == {str(HOLD): n}, "control count")
        press = int(f["press_start"])
        pump = int(f["pump_start"])
        trace = _array(f, "trace", (n + 1 - press, 7))
        # The pinned station stores pump, ram, valve and ejector in this order in trace.
        _same(trace[:, :4], q[press:, [159, 157, 156, 158]], "press coordinates")
        plastic = _array(f, "plastic", (32,))
        _same([plastic.min(), plastic.max()], trace[-1, 5:], "permanent crimp range")
    arm_step = np.abs(np.diff(q[:, np.r_[120:127, 138:145]], axis=0)).max(axis=1)
    _same(arm_step.max(), summary["max_arm_step_rad"], "maximum arm increment")
    obs = _json(source / "records/sampled_contacts.json")
    _same(obs["control_boundary_samples"], n + 1, "sampled contacts length")
    edges = [0]
    for i, rec in enumerate(rows, 1):
        s = stages[i]
        name, events = ACTIONS[i - 1]
        _require(rec["stage"] == i and rec["action"] == name, f"stage {i} identity")
        a, b = edges[-1], edges[-1] + rec["actuator_rows"]
        _require(type(b) is int and a < b <= n and np.all(labels[a:b] == i), f"stage {i} controls")
        _same(t[[a, b]], rec["time_s"], f"stage {i} duration")
        _same((b - a) * HOLD, rec["physics_steps"], f"stage {i} steps")
        _same(arm_step[a:b].max(), rec["max_arm_increment_rad"], f"stage {i} arm increment")
        if i in (3, 4, 6, 9):
            j = {3: 2, 4: 55, 6: 62, 9: 9}[i]
            _same(
                (q[a : b + 1, j].max() - q[0, j]) * 1000, rec["lift_above_slot_mm"], f"stage {i} lift"
            )
        for part, j in PARTS.items():
            _same(q[b, j : j + 3] * 1000, rec["parts_end_mm"][part], f"{part} at stage {i}")
        s.metrics.update({k: v for k, v in rec.items() if k not in ("stage", "action")})
        hits = {}
        for key in events.split():
            item = obs["contact_observations"][key]
            count = b - a + int(i == 15)
            _require(
                item["stage"] == i
                and item["observations"] == count
                and type(item["hits"]) is int
                and 0 <= item["hits"] <= count,
                key,
            )
            hits[key] = item["hits"]
            s.outcome(item["hits"] > 0, f"No geometric contact: {key}")
        s.metrics["sampled_contact_hits"] = hits
        edges.append(b)
    _require(
        edges[-1] == n and labels[-1] == 15 and press == edges[10] and edges[12] <= pump < edges[13],
        "press boundaries",
    )
    _same(t[pump], 102.8, "hydraulic activation")
    return q, np.array(edges), trace, pump


def _loads(data, group, count):
    names, values = (
        ("label", "normal_N") if group in ("lower", "upper") else ("contact_labels", "normal_loads_N")
    )
    keys = data[names].tolist()
    _require(len(keys) == len(set(keys)) and all(isinstance(k, str) for k in keys), names)
    loads = _array(data, values, (count, len(keys)))
    _require(np.min(loads) >= 0, f"{group} negative normal load")
    return dict(zip(keys, loads.T, strict=True))


def _grip(stage, forces, pads, window):
    """Count individual right pad losses separately from simultaneous losses."""
    i, m = stage.number, stage.metrics
    left = forces["left_grip"] if i >= 11 else sum(forces[k] for k in LEFT)
    _same(left.min(), m["min_left_grip_load_N"], "minimum left load")
    gaps = _verify_runs(left <= THRESHOLD, m["left_grip_below_10uN"], "left grip")
    stage.strict(not gaps["steps"], "Left hand lost pipette load")
    peaks = {k: float(v.max()) for k, v in forces.items() if v.max() > 1e-6}
    _require(peaks.keys() == m["max_normal_load_N"].keys(), f"stage {i} load labels")
    _same(list(peaks.values()), [m["max_normal_load_N"][k] for k in peaks], f"stage {i} loads")
    if i > 12:
        return {}
    missing = {}
    for k in (*LEFT, "tip_socket") if i <= 10 else ():
        missing[k] = int(np.count_nonzero(forces[k] < THRESHOLD))
    a, b = (forces[k][window] for k in pads)
    for k, v in zip(pads, (a, b)):
        missing[k] = int(np.count_nonzero(v < THRESHOLD))
    m["missing_grip_steps"] = missing
    off = np.maximum(a, b) < THRESHOLD
    if i > 1:
        key = "both_grip_pads_below_10uN" + ("_until_release" if i == 12 else "")
        _verify_runs(off, m[key], key)
    else:
        m["both_grip_pads_below_10uN_after_lift"] = _runs(off)
    # Prior verifiers require uninterrupted contact on *each* held pad, even
    # when the other pad stays loaded. Upper has only a combined grip audit.
    if i <= 10:
        for k, count in missing.items():
            stage.strict(not count, f"{k} below 10 µN for {count} steps")
    if off.any():
        stage.strict(False, f"Both right pads below 10 µN for {off.sum()} steps")
    return missing


def _contacts(stages, edges, name, f, lo, hi, report):
    """Use absolute solver ticks for shared stages, local ticks for each log."""
    pads = {"lower": ("thumb", "index"), "upper": ("thumb_on_blade", "index_on_blade")}.get(
        name, ("rh_thumb_distal", "rh_index_distal")
    )
    missing = {}
    for i in range(lo, hi + 1):
        s = stages[i]
        first, stop = (edges[i - 1 : i + 1] - edges[lo - 1]) * HOLD
        local = {k: v[first:stop] for k, v in f.items()}
        window = slice(None)
        if i == 1:
            lids = np.maximum(local["blue_lid"], local["red_lid"])
            lift = int(np.flatnonzero(lids > THRESHOLD)[-1]) + 1
            _same(lift / HZ, report["measured_after_liftoff_s"], "lift time")
            window = slice(lift, None)
            s.outcome(
                lift < len(lids) and all(local[k][-1] > THRESHOLD for k in pads),
                "Tweezers not held clear of the lids",
            )
        if i == 12:
            held = np.maximum(*(local[k] for k in pads)) >= THRESHOLD
            support = np.maximum(local["tweezers_on_blue_lid"], local["tweezers_on_red_lid"])
            last = int(np.flatnonzero(held)[-1])
            start = int(np.flatnonzero(support > THRESHOLD)[0])
            _same(
                (start - last) * 1000 / HZ,
                s.metrics["tweezers_release_to_first_lid_contact_ms"],
                "tool release",
            )
            window = slice(None, last + 1)
            s.outcome(
                not held[-1]
                and all(local["tweezers_on_" + k + "_lid"][-1] > THRESHOLD for k in ("blue", "red")),
                "Tweezers not returned to both lids",
            )
        for k, v in _grip(s, local, pads, window).items():
            missing[k] = missing.get(k, 0) + v
        if i <= 6:
            stops = int(np.sum(local["blade_stop"] > THRESHOLD))
            s.metrics["blade_stop_steps"] = stops
            s.strict(stops == 0, f"Blade closing stop loaded for {stops} steps")
    if name != "upper":
        key = "missing_grip_steps" if name == "lower" else "unmet_contact_steps"
        _same([report[key][k] for k in missing], list(missing.values()), f"{name} {key}")


def _lower(stages, f, data, r, q, edges):
    t = _array(data, "t", (len(f["block"]),))
    _same(t, np.arange(len(t)) / HZ, "lower clock")
    x = _array(data, "centers", (len(t), 3, 3)) * 1000
    z = _array(data, "normals_z", (len(t), 3))
    positions = np.array([[0, 1, 2], [53, 54, 55], [60, 61, 62]])
    _same(x[::HOLD], q[: edges[6], positions] * 1000, "lower material centres")
    _same(np.sum(f["blade_stop"] > THRESHOLD), r["blade_stop_steps"], "blade stop")
    _same(z[-1], r["final_normal_z"], "part normals")
    _same(x[:, :, 2].max(axis=0) - x[0, :, 2], r["rise_mm"], "vertical travel")
    _same(x[-1, 1:] - x[-1, 0], r["end_relative_to_cup_mm"], "layer position")
    after = t >= r["measured_after_liftoff_s"]
    _verify_runs(
        np.maximum(f["thumb"], f["index"])[after] <= THRESHOLD,
        r["no_right_finger_load"],
        "post-lift unload",
    )
    _verify_runs(
        np.minimum(f["thumb"], f["index"])[after] <= THRESHOLD,
        r["single_or_no_right_finger_load"],
        "post-lift pad loss",
    )
    # Free tweezer pose in the recorded station. Its long axis is local +X.
    rise = float((q[edges[1], 83] - q[0, 83]) * 1000)
    stages[1].metrics["tool_lift_mm"] = rise
    stages[1].outcome(rise > 0, "Tweezers did not rise")
    pose = q[edges[2]]
    w, i, j, k = pose[84:88]
    vertical = float(2 * (i * k - w * j))
    radius = float(1000 * np.linalg.norm(pose[81:83] - pose[:2]))
    stages[2].metrics.update(tool_axis_z=vertical, tool_to_cup_xy_mm=radius)
    stages[2].outcome(
        vertical < 0
        and radius < np.linalg.norm(q[edges[1], 81:83] - pose[:2]) * 1000
        and pose[83] > pose[2],
        "Tweezers did not turn down and approach the bottom shell",
    )
    for k, (i, pair, support, minimum) in enumerate(
        ((3, "blade", "block", 12), (4, "paper", "paper_in_cup", 40), (6, "metal", "paper_metal", 40))
    ):
        s = stages[i]
        end = edges[i] * HOLD
        window = r["transport"][k]
        a, b = window["start"], window["end"]
        _require(s.metrics["time_s"][0] <= a < b <= s.metrics["time_s"][1], "transfer window")
        band = (t >= a) & (t < b)
        jaws = np.maximum(f[pair + "_a"], f[pair + "_b"])[band]
        missed = int((jaws <= THRESHOLD).sum())
        _same(missed, window["no_load_steps"], pair)
        s.metrics["transport_unloaded_steps"] = missed
        s.strict(not missed, f"No tweezer load during {pair} transport")
        s.outcome(
            s.metrics["lift_above_slot_mm"] > minimum
            and np.all(f[support][end - 1200 : end] > THRESHOLD)
            and abs(z[end - 1, k]) > 0.999,
            f"{pair} lift or stable seating missing",
        )
    stages[3].strict(np.linalg.norm(r["cup_offset_mm"]) < 1, "Bottom shell offset >= 1 mm")
    s = stages[5]
    near = (t >= 28.50) & (t < 29.30)
    height = float(np.ptp(x[near, 1, 2]))
    touches = int((np.maximum(f["paper_a"], f["paper_b"])[near] > THRESHOLD).sum())
    key = "paper_height_range_during_center_check_mm"
    _same(height, r[key], key)
    _same(touches, r["center_check_tip_contact_steps"], "separator adjustment contact")
    before, after = [float(np.linalg.norm(q[i, :2] - q[i, 53:55]) * 1000) for i in edges[4:6]]
    _same(
        [before, after],
        [s.metrics["separator_offset_before_mm"], s.metrics["separator_offset_after_mm"]],
        "separator centring",
    )
    s.metrics[key] = height
    s.outcome(touches > 0 and after < before, "No contact-based centring improvement")
    s.strict(height < 0.01, f"Separator height excursion {height:.6f} mm >= 0.01 mm")
    offset = x[-1, 1:] - x[-1, 0]
    _same(np.linalg.norm(offset[:, :2], axis=1), r["end_radial_mm"], "layer radii")
    stages[6].strict(
        max(r["end_radial_mm"]) < 1
        and np.allclose(offset[:, 2], [0.370, 0.695], atol=0.020)
        and r["tip_error_mm"] < 0.5,
        "Layer or tip placement out of tolerance",
    )
    for key in ("block", "paper_in_cup", "paper_metal", "thumb", "index"):
        fraction = np.mean(f[key][-2000:] > THRESHOLD)
        _same(fraction, r["support_last_half_second"][key], key)
        stages[6].strict(fraction > 0.99, f"Incomplete final support: {key}")


def _dose(stages, f, data, r, volume):
    n = len(f["plunger"])
    t = np.arange(n) / HZ
    tip = _array(data, "tip_m", (n, 3)) * 1000
    cup = tip - _array(data, "cup_m", (n, 3)) * 1000
    well = tip - _array(data, "surface_m", (3,)) * 1000
    stroke = _array(data, "stroke_m", (n,)) * 1000
    extension = float(data["plunger_rest_m"]) * 1000 - stroke
    _same([extension.min(), extension.max()], r["plunger_position_range_mm"], "piston range")
    split = stages[7].metrics["physics_steps"]
    for key in ("pad", "separator", "spacer"):
        gaps = (t > 0.05) & (f[key] < 1e-6)
        _same(gaps.sum(), r["missing_support_steps_after_50ms"][key], key)
        for i, mask in ((7, slice(None, split)), (8, slice(split, None))):
            stages[i].strict(not gaps[mask].any(), f"Missing {key} support")
    # Same immersion windows and piston calibration as the source dose verifier.
    take = (t >= 3.35) & (t < 3.90)
    give = (t >= 7.95) & (t < 8.45)
    inside = (np.linalg.norm(well[:, :2], axis=1) < 8) & (well[:, 2] < 0) & (well[:, 2] > -1.7)
    above = (np.linalg.norm(cup[:, :2], axis=1) < 7) & (cup[:, 2] > 2.2) & (cup[:, 2] < 10)
    drawn = np.maximum.accumulate(np.maximum(0, stroke[take][0] - stroke) * (take & inside))
    out = np.minimum(
        drawn, np.maximum.accumulate(np.maximum(0, stroke - stroke[give][0]) * (give & above))
    )
    calibration = r["simulated_calibration"]
    _same(
        [calibration["nominal_uL"], calibration["metering_stroke_mm"]], [100, 2.65], "dose calibration"
    )
    asp = np.minimum(100, drawn * (100 / 2.65))
    disp = np.minimum(asp, out * (100 / 2.65))
    for key, series in (("aspirated_uL", asp), ("dispensed_uL", disp), ("retained_uL", asp - disp)):
        _same(_array(data, key, (n,)), series, key)
        _same([r[key], volume[key]], [series[-1]] * 2, key)
    _same(volume["balance_error_uL"], 0, "volume balance")
    _same(
        [drawn[-1], out[-1], drawn[-1] - out[-1]],
        [
            r["intake_return_mm"],
            r["delivered_stroke_equivalent_mm"],
            r["retained_stroke_equivalent_mm"],
        ],
        "calibrated stroke",
    )
    stages[8].strict(drawn[-1] == out[-1], "Undelivered piston stroke")
    for i, window, position in ((7, take, inside), (8, give, above)):
        s = stages[i]
        peak = float(f["plunger"][window].max())
        end = split - 1 if i == 7 else n - 1
        s.metrics.update(
            aspirated_uL=float(asp[end]),
            dispensed_uL=float(disp[end]),
            retained_uL=float(asp[end] - disp[end]),
            peak_button_load_N=peak,
        )
        s.outcome(
            (asp[end] == 100 if i == 7 else disp[end] == 100 and asp[end] == disp[end])
            and peak > 0.15
            and position[window].all(),
            "Piston stroke, tip position or dose incomplete",
        )
        s.strict(extension.min() >= -4 and extension.max() <= 0, "Piston outside travel range")


def _lid(stages, f, r, q, edges):
    t = np.arange(len(f["lid_a"])) / HZ
    a, b = f["lid_a"], f["lid_b"]
    missed = int(np.sum(np.minimum(a, b)[(t >= 1.98) & (t < 6.05)] < THRESHOLD))
    _same(missed, r["missed_jaw_load_steps"], "lid transport")
    stages[9].strict(not missed, "At least one blade lost the cap")
    stages[9].outcome(
        stages[9].metrics["lift_above_slot_mm"] > 0
        and (f["cover_seat"][: edges[9] * HOLD - edges[8] * HOLD] > THRESHOLD).any(),
        "Cap not placed",
    )
    pair = a + b
    peak = float(pair[(t >= 9.5) & (t <= 11.4)].max())
    _same(peak, r["peak_alignment_force_N"], "cap alignment")
    s = stages[10]
    pos = q[edges[10]]
    tilt = float(np.degrees(2 * np.arcsin(np.linalg.norm(pos[[10, 13]]))))
    offset = float(1000 * np.linalg.norm(pos[:2] - pos[7:9]))
    _same(
        [tilt, tilt, offset],
        [r["lid_tilt_deg"], s.metrics["tilt_deg"], r["lid_error_xy_mm"]],
        "cap pose",
    )
    seat = bool((f["cover_seat"][-1200:] > THRESHOLD).all() and (pair[-1200:] < THRESHOLD).all())
    _require(r["supported_after_release"] is seat, "cap support")
    s.metrics.update(lid_error_xy_mm=offset, peak_alignment_force_N=peak, supported_after_release=seat)
    s.outcome(
        seat and peak > 0.01 and tilt < stages[9].metrics["tilt_deg"], "Cap unsupported or not levelled"
    )
    s.strict(tilt < 0.5, f"Cap tilt {tilt:.5f} degrees >= 0.5 degrees")
    s.strict(offset < 0.25 and r["tip_return_error_mm"] < 0.25, "Cap or tool offset >= 0.25 mm")


def _press(source, stages, edges, trace, pump, native, r):
    with np.load(source / "records/press_native.npz", allow_pickle=False) as log:
        p = _array(log, "pressure_pa", ((edges[-1] - pump) * HOLD,))
        _same([float(log["begin_s"]), float(log["dt"])], [pump * HOLD / HZ, 1 / HZ], "pressure clock")
        _same(p[HOLD - 1 :: HOLD], trace[pump - edges[10] + 1 :, 4], "native pressure")
        _same(
            [len(p), p.max(), float(log["max_depth_mm"]), float(log["peak_step_end_s"])],
            [native[k] for k in ("samples", "peak_Pa", "max_contact_depth_mm", "t_deepest_s")],
            "native pressure and penetration",
        )
        _same((pump * HOLD + p.argmax() + 1) / HZ, native["t_peak_s"], "peak pressure time")
        _require(log["peak_pair"].tolist() == native["deepest_pair"], "deepest contact")
    stages[13].metrics["pressure_native"] = native
    _same(trace[:, 4].max() / 1e6, r["trace_peak_MPa"], "sampled pressure")
    _same(trace[-1, 4], r["last_pressure_Pa"], "end pressure")
    _same(np.degrees(trace[-1, 5:]), r["plastic_angle_range_deg"], "crimp angle")
    for i in range(11, 16):
        start, stop = edges[i - 1 : i + 1] - edges[10]
        section = trace[start : stop + 1]
        m = stages[i].metrics
        _same(
            [
                section[:, 4].max() / 1e6,
                section[-1, 4] / 1e6,
                section[:, 1].max() * 1000,
                section[-1, 1] * 1000,
                section[-1, 2],
            ],
            [
                m[k]
                for k in (
                    "pressure_peak_MPa",
                    "pressure_end_MPa",
                    "ram_peak_mm",
                    "ram_end_mm",
                    "valve_end_rad",
                )
            ],
            f"stage {i} press readings",
        )
        if i == 13:
            lever = section[:, 0]
            strokes = int(((lever[1:] > 0) & (lever[:-1] <= 0)).sum())
            _same(strokes, m["lever_strokes"], "lever strokes")
            stages[13].outcome(
                strokes > 0
                and m["pressure_peak_MPa"] > 0
                and m["ram_peak_mm"] > 0
                and section[-1, 5] > 0,
                "No manual pumping and crimping",
            )
        if i == 14:
            stages[14].outcome(
                section[-1, 2] < section[0, 2]
                and section[0, 4] > 0
                and section[-1, 4] == 0
                and section[-1, 1] < section[0, 1],
                "Valve or pressure did not return",
            )


def _upper(stages, f, r, q, edges):
    start = edges[10] * HOLD / HZ
    a = int(np.flatnonzero(f["stack_on_pad"] > THRESHOLD)[-1]) + 1
    b = int(np.flatnonzero(f["stack_on_ejector"] > THRESHOLD)[0])
    _require(0 < a < b < (edges[11] - edges[10]) * HOLD, "die transfer window")
    _same([start + a / HZ, start + b / HZ], r["transfer_window_s"], "die transfer time")
    lost = np.maximum(f["thumb_blade_on_stack"], f["index_blade_on_stack"])[a:b] < THRESHOLD
    s = stages[11]
    s.metrics["no_blade_load_during_transfer"] = _verify_runs(
        lost, r["no_blade_load_during_transfer"], "stack transfer"
    )
    entry = float(np.linalg.norm(q[edges[11], 7:9] - [0.616, -0.320]) * 1000)
    _same(entry, r["entry_offset_mm"], "die position")
    s.metrics["entry_offset_mm"] = entry
    s.strict(not lost.any(), "Both blades lost load in transit")
    s.outcome(
        q[edges[11], 2] > q[edges[11], 9] and (f["stack_on_ejector"][b : b + 1000] > THRESHOLD).any(),
        "Stack not inverted in the die",
    )
    _verify_runs(f["left_grip"] <= THRESHOLD, r["left_grip_below_10uN"], "upper left grip")
    hand = np.maximum(f["thumb_on_cell"], f["index_on_cell"]) > THRESHOLD
    lift = int(np.flatnonzero(f["stack_on_ejector"] > THRESHOLD)[-1]) + 1
    release = int(np.flatnonzero(hand)[-1]) + 1
    contact = int(np.flatnonzero(f["stack_on_table"] > THRESHOLD)[0]) + 1
    _require((edges[14] - edges[10]) * HOLD < lift < release, "ejection order")
    _same(
        [start + release / HZ, start + contact / HZ, (contact - release) * 1000 / HZ],
        [r["final_grip_time_s"], r["first_table_support_s"], r["release_to_contact_ms"]],
        "release gap",
    )
    s = stages[15]
    _same(
        [start + lift / HZ, start + release / HZ],
        [s.metrics["last_ejector_support_s"], s.metrics["final_finger_load_s"]],
        "last support and finger load",
    )
    s.metrics["release_to_contact_ms"] = r["release_to_contact_ms"]
    gap = _verify_runs(
        ~hand[lift:release], s.metrics["no_finger_load_after_lift_until_release"], "product grip"
    )
    s.strict(not gap["steps"], f"Product lost both finger loads for {gap['steps']} steps")
    supported = float(np.mean(f["stack_on_table"][-2000:] > THRESHOLD))
    _same(
        [supported, supported],
        [
            s.metrics["table_support_fraction_last_half_second"],
            r["product_table_support_fraction_last_500ms"],
        ],
        "table support",
    )
    _require(r["product_still_held_in_last_500ms"] is bool(hand[-2000:].any()), "product release")
    s.outcome(supported == 1 and not hand[-2000:].any(), "Product not released and supported")
    for k in ("red", "blue"):
        support = float(np.mean(f["tweezers_on_" + k + "_lid"][-2000:] > THRESHOLD))
        _same(support, r["tool_support_end"][k], f"{k} lid support")
        s.outcome(support == 1, f"Tool not resting on {k} lid")
    for k, j in PARTS.items():
        _same(1000 * q[-1, j : j + 3], r["terminal_mm"][k], k)
        shift = 1000 * np.linalg.norm(q[-126:, j : j + 3] - q[-126, j : j + 3], axis=1).max()
        _same(shift, s.metrics["last_500ms_max_shift_mm"][k], k)


def _assess(source, stages, verdicts):
    summary = _json(source / "measurements.json")
    q, edges, trace, pump = _timeline(source, stages, summary)
    failures = []
    if summary["arms_max_limit_excess_rad"] != 0:
        failures.append("Arm exceeded a joint limit")
    for name, lo, hi in GROUPS:
        r = _json(source / "records" / (name + ".json"))
        count = (edges[hi] - edges[lo - 1]) * HOLD
        if name != "upper":
            _require(type(r["passed"]) is bool, name + ".passed")
            verdicts[name] = r["passed"]
            _same(r["physics_steps" if name == "lower" else "steps"], count, name + " duration")
            if not r["passed"]:
                failures.append(f"records/{name}.json: passed=false")
            if r["unexpected_contacts"] != {}:
                failures.append(f"{name}: unexpected contacts")
        if name == "lower":
            for key in ("assembly_outcome", "continuous_pad_load"):
                _require(type(r[key]) is bool, key)
                if not r[key]:
                    failures.append("lower: " + key + "=false")
            if (
                r["warnings"] != 0
                or r["external_forces"] is not False
                or r["max_replay_qpos_error"] != 0
                or r["terminal_state_error"] != 0
            ):
                failures.append("lower: warning, external force or replay mismatch")
        if name == "upper":
            _require(
                [x["section"] for x in r["sections"]] == ["prefix", "rest", "pressaudit"],
                "upper sections",
            )
            _same(sum(x["physics_steps"] for x in r["sections"]), count, "upper steps")
            for section in r["sections"]:
                if section["warnings"] != 0 or section["unclassified_pairs"] != {}:
                    failures.append(f"upper: warning or unexpected contact in {section['section']}")
            _same(
                r["sections"][-1]["peak_penetration_mm"],
                summary["pressure_native"]["max_contact_depth_mm"],
                "press contact",
            )
        path = source / ("meter.npz" if name == "meter" else f"records/{name}.npz")
        with np.load(path, allow_pickle=False) as data:
            f = _loads(data, name, count)
            _contacts(stages, edges, name, f, lo, hi, r)
            if name == "lower":
                _lower(stages, f, data, r, q, edges)
            elif name == "meter":
                _dose(stages, f, data, r, summary["volume"])
            elif name == "lid":
                _lid(stages, f, r, q, edges)
            else:
                _upper(stages, f, r, q, edges)
                _press(source, stages, edges, trace, pump, summary["pressure_native"], r)
    return failures


def evaluate(source: Path) -> dict:
    """Read an already authenticated recording. Invalid evidence cannot pass."""
    source = Path(source)
    stages = {i: _Stage(i) for i in range(1, 16)}
    verdicts = {}
    errors = [f"Missing {p}" for p in REQUIRED_FILES if not (source / p).is_file()]
    failures = []
    if not errors:
        try:
            failures = _assess(source, stages, verdicts)
        except (
            KeyError,
            ValueError,
            TypeError,
            IndexError,
            AttributeError,
            ArithmeticError,
            OSError,
            EOFError,
            BadZipFile,
            zlib.error,
        ) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    if errors:
        for s in stages.values():
            s.outcome(False, "Incomplete or inconsistent audit evidence")
        failures.extend(errors)
    else:
        for s in stages.values():
            failures.extend(f"stage {s.number:02}: {reason}" for reason in s.incomplete + s.failures)
    rows = [s.result() for s in stages.values()]
    return dict(
        passed=not failures,
        completed=all(s["completed"] for s in rows),
        source_verdicts=verdicts,
        stages=rows,
        failures=failures,
        errors=errors,
    )
