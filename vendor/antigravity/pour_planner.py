"""Plan a loaded bottle through the measured opening with upstream BiRRT."""

from dataclasses import dataclass
from itertools import islice

import numpy as np
from scipy.spatial.transform import Rotation

from motion_planner import _plan_birrt


@dataclass(frozen=True)
class PourLimits:
    radius_m: float = 0.034
    lip_min_m: float = 0.012
    landing_guard: bool = True
    planner_ms: float = 9500
    seed: int = 274


def candidate(ctl, dish, initial, spec, seed):
    angle,yaw,x,y,z=spec
    rot=Rotation.from_euler("x",-angle,degrees=True).as_matrix()
    rot=rot @ Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ initial
    mouth=dish+[x,y,z]
    center=mouth-rot[:,2]*0.0275
    dp,rel=ctl.held_transform
    tcp_rot=rot@rel.T
    tcp_pos=center-tcp_rot@dp
    for q,_err in ctl.ik(tcp_pos,tcp_rot,seed,5):
        if ctl.passage_ok(q,q,("sample_vial",)) is None:
            yield q


def solve_vial_path(ctrl, goals, limits):
    plant=ctrl.plant
    initial=plant.body("sample_vial").xmat.reshape(3,3).copy()
    dish=plant.body("petri_dish").xpos.copy()
    allowed=("sample_vial",)
    allowed_tilt=float(np.cos(np.deg2rad(79)))

    def spill_guard(data):
        axis=data.body("sample_vial").xmat.reshape(3,3)[:,2]
        if axis[2]>=allowed_tilt:
            return True
        mouth=data.site("vial_mouth").xpos
        height=mouth[2]-dish[2]
        if height<=limits.lip_min_m or np.linalg.norm(mouth[:2]-dish[:2])>=limits.radius_m:
            return False
        if limits.landing_guard:
            flight_time=np.sqrt(2*height/9.81)
            return all(np.linalg.norm(mouth[:2]-dish[:2]+speed*flight_time*axis[:2])<0.029
                       for speed in (0.16,0.36))
        return True

    def segment_ok(a,b):
        return ctrl.passage_ok(a,b,allowed,spill_guard) is None

    start=ctrl.curr_q()
    timings=[]
    for i,goal in enumerate(goals):
        pose=(goal["tilt_deg"],goal["yaw_deg"],*goal["mouth_offset_m"])
        for target in islice(candidate(ctrl,dish,initial,pose,np.asarray(goal["q"])),1):
            margin=0.75 if limits.landing_guard else 0.48
            q_min=np.maximum(ctrl.low,np.minimum(start,target)-margin)
            q_max=np.minimum(ctrl.high,np.maximum(start,target)+margin)
            status=_plan_birrt(start,target,q_min,q_max,0.30,segment_ok,
                              int(8000*limits.planner_ms/6300),limits.planner_ms,i+limits.seed)
            timings.append({"goal":i,"solved":bool(status["solved"]),
                            "iterations":int(status["iterations"]),
                            "solve_time_ms":float(status["solve_time_ms"])})
            path=np.asarray(status["waypoints"])
            if status["solved"] and len(path)>=2 and all(segment_ok(a,b) for a,b in zip(path,path[1:])):
                return path,timings,initial
    return None,timings,initial
