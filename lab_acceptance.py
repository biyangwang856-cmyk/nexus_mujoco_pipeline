"""Recheck task results from archived contact, joint and device time series."""

import numpy as np
from lab_scene import CLEANER_HANDOFF, CLEANER_HANDOFF_PAD


def touching(row, first, second):
    return any(first in bodies and (second in bodies or second in geoms) for geoms,bodies in row["contact_pairs"])


def stable_support(rows, name, support):
    if len(rows) < 25:
        return False
    last = rows[-25:]
    positions = np.asarray([r["poses"][name][0] for r in last])
    return (np.max(np.linalg.norm(positions - positions[-1], axis=1)) < .002
            and all(touching(r,name,support) and not any(r["grips"][name].values()) for r in last))


def verify_lab(rows, plan, trace):
    phases = {item["step"]["skill"]: rows[item["start_tick"]:item["end_tick"]] for item in trace}
    expected = ["settle", *(item["phase"] for item in trace), "settled"]
    checks = {"recorded_skills": list(dict.fromkeys(r["phase"] for r in rows)) == expected}
    goal = plan["goal"]
    if goal in {"centrifuge_tube", "assemble_crimp_cell"}:
        result, measurements = verify_advanced(rows,plan,trace)
        return {**checks,**result}, measurements
    if goal == "ultrasonic_clean":
        name = "cleaning_part"
        duration = plan["timer_minutes"] * 60
        wait = phases["wait_cleaner"]
        start = next((r for r in phases["start_cleaner"] if r["cleaner"]["running"]), None)
        finish = next((r for r in wait if r["cleaner"]["finished"]), None)
        during = [r for r in rows if r["cleaner"]["running"]]
        in_basket = [touching(r, name, "uc_basket") for r in during]
        checks.update({"physical_timer_set": any(r["cleaner"]["pending_time_min"] == plan["timer_minutes"]
                       and "right.ccw" in r["panel_events"] for r in phases["set_timer"]),
                       "timer_confirmed": phases["confirm_timer"][-1]["cleaner"]["preset_s"] == duration
                         and not phases["confirm_timer"][-1]["cleaner"]["running"],
                       "physical_panel_contact": all(any(r["dial_hand_force_n"] > .025 for r in phases[k])
                              for k in ("set_timer","confirm_timer","start_cleaner")),
                       "deterministic_cycle_completed": start is not None and finish is not None
                           and abs(finish["t"]-start["t"]-duration) <= .04,
                       "workpiece_supported_by_basket_during_cycle": bool(in_basket) and all(in_basket),
                       "workpiece_released_on_handoff": stable_support(rows,name,CLEANER_HANDOFF_PAD) and
                          np.linalg.norm(np.asarray(rows[-1]["poses"][name][0])[:2] -
                            np.asarray(rows[-1].get("handoff_xyz", CLEANER_HANDOFF))[:2]) < .03})
        return checks, {"preset_s":duration,"cycle_elapsed_s":finish["t"]-start["t"] if start and finish else None,
                        "panel_events":rows[-1]["panel_events"],"cleaning_model":"timer and device state only"}
    if goal == "xs205_weigh":
        open_trace, close_trace = [rows[i["start_tick"]:i["end_tick"]] for i in trace if i["step"]["skill"] == "slide_door"]
        values = np.asarray([r["pan_g"] for r in rows[-40:]])
        expected_g = 25.
        checks.update({"physical_open": any(r["door_hand_force_n"]>.05 for r in open_trace) and max(r["door_m"] for r in open_trace) >= .108,
                       "physical_close": any(r["door_hand_force_n"]>.05 for r in close_trace) and all(r["door_m"] <= .006 for r in rows[-25:]),
                       "sample_supported_and_released": stable_support(rows,"weighing_part","balance_pan")
                          and all(r["sample_on_pan"] for r in rows[-25:]),
                       "stable_measured_load": np.ptp(values) < .10 and abs(np.mean(values)-expected_g) < .25})
        return checks, {"pan_mean_g":float(values.mean()),"pan_range_g":float(np.ptp(values)),"sim_sample_mass_g":expected_g}
    volume = plan["volume_ul"]
    final = rows[-1]
    installed = phases["install_tip"]
    aspirate, dispense = phases["aspirate"], phases["dispense"]
    tip_start = rows[0]["poses"]["pipette_tip"][0][2]
    checks.update({"tip_physically_installed": len(installed) >= 10 and all(r["tip_fit"]["fitted"]
                       and r["poses"]["pipette_tip"][0][2] > tip_start + .035 for r in installed[-10:]),
                   "plunger_contact_on_both_strokes": all(any(r["plunger_m"] < -.0029 and r["plunger_hand_force_n"] > .05
                       for r in phase) for phase in (aspirate,dispense)),
                   "transfer_zones_observed": any(r["source_immersed"] and r["tip_ul"] == volume for r in aspirate)
                       and any(r["over_target"] and r["target_ul"] == volume for r in dispense),
                   "aspiration_into_fitted_tip": aspirate[-1]["tip_ul"] == volume and aspirate[-1]["target_ul"] == 0.,
                   "requested_volume_in_target_proxy": final["target_ul"] == volume and final["tip_ul"] == 0.,
                   "tip_attached_while_carrying_liquid": all(r["tip_fit"]["fitted"] for r in rows if r["tip_ul"] > 0.),
                   "volume_conserved": all(abs(r["water_source_ul"]+r["tip_ul"]+r["target_ul"]-1000.) < 1e-6 for r in rows)})
    return checks, {"requested_ul":volume,"target_ul":final["target_ul"],"fluid_model":"contact-gated volume ledger"}


def verify_advanced(rows, plan, trace):
    def records(skill):
        return [(item["step"],rows[item["start_tick"]:item["end_tick"]])
                for item in trace if item["step"]["skill"] == skill]

    if plan["goal"] == "centrifuge_tube":
        first_open, second_open = [frames for _,frames in records("open_lid")]
        close_records = [frames for _,frames in records("close_lid")]
        closed = close_records[0]
        final_closed = close_records[1] if len(close_records) > 1 else None
        loaded, returned = [frames for _,frames in records("place_held")]
        running = [r for r in rows if r["rotor_running"]]
        final = rows[-25:]
        turn = abs(rows[-1]["rotor_rad"]-rows[0]["rotor_rad"])
        speed = max(abs(r["rotor_speed_rad_s"]) for r in rows)
        lid_phases = (first_open, closed, second_open, *((final_closed,) if final_closed is not None else ()))
        checks = {
            "physical_panel_operations": all(any(r["lid_key_n"]>.05 for r in phase)
                   for phase in lid_phases)
                   and any(r["start_key_n"]>.05 for r in records("start_centrifuge")[0][1]),
            "selected_indexed_well": all(r["tube_slot"] == plan["tube_slot"] and r["tube_seated"]
                                        and not any(r["grips"]["sample_tube"].values()) for r in loaded[-15:]),
            "closed_and_seated_while_spinning": bool(running) and all(r["lid_rad"]<=.045 and r["tube_seated"] for r in running),
            "actual_rotor_program_completed": turn>=12.5 and speed>.8 and "rotor_stopped" in rows[-1]["device_events"],
            "opened_only_after_stop": all(r["rotor_finished"] and abs(r["rotor_speed_rad_s"])<.10 for r in second_open)
                   and second_open[-1]["lid_rad"]>1.30,
            "tube_released_in_rack": all(r["tube_in_rack"] and not any(r["grips"]["sample_tube"].values())
                                        for r in [*returned[-10:],*final]),
        }
        if final_closed is not None or plan.get("close_lid_at_end"):
            checks["lid_closed_at_verdict"] = bool(final_closed is not None and all(r["lid_rad"]<=.045 for r in final))
        return checks, {"tube_slot":plan["tube_slot"],"program":plan["cycle_program"],"rotor_turns":turn/(2*np.pi),
                        "max_simulated_rpm":speed*60/(2*np.pi),
                        "max_running_bore_offset_m":max((r["well_radial_m"] for r in running),default=None),
                        "min_running_tip_support_n":min((r["well_seat_load_n"] for r in running),default=None),
                        "separation_model":"rigid tube and device cycle"}

    order = plan["parts_order"]
    from advanced_lab_scene import PART_DIMENSIONS

    observations = records("place_held")
    recorded = [step["object"] for step,_ in observations]
    pump = records("pump_press")[0][1]
    transfer = records("transfer_cell")[0][1]
    placed = []
    supported = True
    gaps = []
    for step,phase in observations:
        name = step["object"]
        final = phase[-1]
        center = np.asarray(final["nest_xyz"])
        position = np.asarray(final["poses"][name][0])
        actual_support = "press_nest_floor" if not placed else placed[-1]
        supported &= np.linalg.norm(position[:2]-center[:2]) < .006 and final["suction_part"] is None
        supported &= any(touching(r,name,actual_support) for r in phase[-12:])
        if placed:
            beneath = placed[-1]
            surface = final["poses"][beneath][0][2] + (-.001 if beneath == "case_shell" else PART_DIMENSIONS[beneath][1])
            gap = float(position[2]-PART_DIMENSIONS[name][1]-surface)
            gaps.append(gap)
            supported &= -.00014 < gap < .0006 and not touching(final,name,"press_nest_floor")
        placed.append(name)
    max_load = max(r["press_n"] for r in pump)
    use_o6 = str(plan.get("robot_id") or "") in {"g2crsb_o6", "g2crsb_o6_v2"}
    if use_o6:
        pickup_ok = all(
            any(any(r["grips"][step["object"]].values()) for r in phase)
            and any(phase[-1]["grips"][step["object"]].values())
            and phase[-1]["suction_part"] is None
            for step, phase in records("grasp")
        )
    else:
        pickup_ok = all(any(seal["part"] == step["object"] and seal["load_n"] > .00015
            and phase[0]["t"] - .02 <= seal["time_s"] <= phase[-1]["t"] for seal in phase[-1]["suction_seals"])
            and phase[-1]["suction_part"] == step["object"] for step,phase in records("grasp"))
    checks = {
        "work_order_physically_placed": recorded == order and supported,
        "actual_pickup_contacts": pickup_ok,
        "loaded_stack_transferred_under_die": transfer[-1]["shuttle_m"]>.127 and transfer[-1]["stack_on_fixture"]
            and transfer[-1]["shuttle_latched"]
            and any(r["shuttle_hand_n"]>.1 for r in transfer),
        "physical_handle_stroke_and_ram_load": any(r["pump_rad"]>.23 and r["pump_n"]>.08 for r in pump)
                 and max(r["ram_m"] for r in pump)>.018 and min(r["press_n"] for r in pump[-15:])>=8.,
        "stack_retained_after_pressure": all(r["stack_on_fixture"] and r["suction_part"] is None for r in rows[-25:]),
    }
    return checks, {"parts_order":order,"peak_contact_force_n":max_load,
                    "minimum_final_press_hold_n":min(r["press_n"] for r in pump[-15:]),"layer_seating_gaps_m":gaps,
                    "press_model":"instrument contact and proxy force without permanent deformation"}
