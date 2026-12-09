"""Contact-based G2 skills shared by the packaging and pen-capping recipes."""

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from component_probe import HOME
from controller import Controller, StageFailure, orientation
from grasp_helpers import close_until_contact
from o6_hand import is_o6_finger_pad_body, is_o6_hand_body, is_o6_model, o6_grip_fraction, o6_pad_geom_names
from plant import Plant


class ManipulationPlant(Plant):
    def __init__(self, scene):
        self.load_scene(scene)
        self.geometry = json.loads(Path(scene).with_name("finemanip.json").read_text())
        self.objects = list(self.geometry["objects"])
        self.object_geoms = {n: np.flatnonzero((self.model.geom_bodyid==self.model.body(n).id)
                                               & (self.model.geom_contype!=0)) for n in self.objects}
        self.reset()

    def pose(self,name,data=None):
        b=self.body(name,data)
        return b.xpos.copy(),b.xmat.reshape(3,3).copy()

    def cap_fit(self):
        pen, pr=self.pose("pen")
        cap, cr=self.pose("cap")
        tip=self.geometry["objects"]["pen"]["bbox"][0][0]
        mouth=self.geometry["objects"]["cap"]["bbox"][1][0]
        local=cr.T@(pen+pr[:,0]*tip-cap)
        return {"depth_m":float(mouth-local[0]),"radial_m":float(np.linalg.norm(local[1:])),
                "angle_rad":float(np.arccos(np.clip(pr[:,0]@cr[:,0],-1,1)))}

    def physics_row(self):
        poses={n:[p.tolist(),r.tolist()] for n in self.objects for p,r in [self.pose(n)]}
        supports=[]
        for _idx,con,names,bodies in self.contacts():
            if con.efc_address>=0 and (set(bodies)&set(self.objects)):
                supports.append([list(names),list(bodies)])
        result={"t":float(self.data.time),"poses":poses,"contact_pairs":supports,
                "grips":{n:{s:self.loaded_grip(n,s) for s in "rl"} for n in self.objects},
                "tcp":{s:self.site(f"tcp_{s}").xpos.tolist() for s in "rl"}}
        if "cap" in self.objects:
            result["cap_fit"]=self.cap_fit()
        return result

    def update_display(self, _value):
        pass


class ManipulationController(Controller):
    def __init__(self,plant,seed=40):
        super().__init__(plant,seed)
        self.held={}
        self.payload_components={}
        self.payload_body_names={}
        self.parked={}
        self.precision=False
        self.cap_roll=0.
        self.select("r")

    def select(self,side):
        self.side=side
        self.ri=[n for n in self.plant.actuator_names if f"_arm_{side}_" in n]
        self.nodes={n:int(self.model.joint(n).qposadr[0]) for n in self.ri}
        self.dofs=[int(self.model.joint(n).dofadr[0]) for n in self.ri]
        self.low,self.high=np.array([self.model.joint(n).range for n in self.ri]).T
        self.tcp_sid=self.model.site(f"tcp_{side}").id
        self.home_ctrl=self.parked.get(side)

    def ik(self,goal,rotation,seed,num_restarts):
        if self.precision:
            yield from super().ik(goal,rotation,seed,num_restarts,0.00019,0.004,0)
        else:
            yield from super().ik(goal,rotation,seed,num_restarts)

    def mark(self,stage):
        self.stage=stage
        self.events.append({"phase":stage,"tick":len(self.rows),"arm":self.side})

    def active_arm(self,body):
        return (f"arm_{self.side}_" in body or body.startswith(f"gripper_{self.side}_")
                or is_o6_hand_body(body, self.side))

    def payload_subtree(self, name):
        if name not in self.payload_body_names:
            body_id = self.model.body(name).id
            members = {body_id}
            for index in range(body_id+1, self.model.nbody):
                if int(self.model.body_parentid[index]) in members:
                    members.add(index)
            self.payload_body_names[name] = {self.model.body(index).name for index in members}
        return self.payload_body_names[name]

    def forbidden(self,data,allowed,*,assembly_contact=False):
        payload=self.held.get(self.side)
        item=payload[0] if payload else None
        items={item,*self.payload_components.get(item,{})}
        if item:
            items.update(self.payload_subtree(item))
        for _,con,names,bodies in self.plant.contacts(data):
            if con.dist>=-0.00045:
                continue
            pair=set(bodies)
            if pair <= items:
                continue
            if assembly_contact and pair=={"pen","cap"}:
                continue
            arm=any(self.active_arm(b) for b in bodies)
            pads=any(b.startswith(f"gripper_{self.side}_support_link") or is_o6_hand_body(b, self.side) for b in bodies)
            pad_tol = -0.018 if is_o6_model(self.plant.actuator_names) else -0.006
            if arm and pads and pair.intersection(allowed) and con.dist > pad_tol:
                continue
            if all(is_o6_finger_pad_body(b, self.side) for b in bodies):
                continue
            if arm and all(self.active_arm(b) for b in bodies) and con.dist>=-0.004:
                continue
            if items.intersection(pair) and not arm:
                allow_tol = -0.010 if is_o6_model(self.plant.actuator_names) else -0.0022
                if pair.intersection(allowed) and con.dist > allow_tol:
                    continue
                return {"geoms":names,"bodies":bodies,"distance_m":float(con.dist)}
            if arm:
                return {"geoms":names,"bodies":bodies,"distance_m":float(con.dist)}
        return None

    def passage_ok(self,q1,q2,allowed,pose_guard=None):
        d=self.plant.scratch
        d.qpos[:]=self.data.qpos
        held=self.held.get(self.side)
        components=self.payload_components.get(held[0],{}) if held else {}
        samples=max(2,int(np.ceil(np.max(np.abs(q2-q1))/0.045)))
        for q in np.linspace(q1,q2,samples+1)[1:]:
            d.qpos[list(self.nodes.values())]=q
            if held:
                name,delta,relative=held
                mujoco.mj_kinematics(self.model,d)
                tool=d.site(self.tcp_sid)
                rot=tool.xmat.reshape(3,3)
                center=tool.xpos+rot@delta
                item_rotation=rot@relative
                free=d.joint(f"{name}_free").qpos
                free[:3]=center
                free[3:]=np.roll(Rotation.from_matrix(item_rotation).as_quat(),1)
                for child,(offset,orientation) in components.items():
                    free=d.joint(f"{child}_free").qpos
                    free[:3]=center+item_rotation@offset
                    free[3:]=np.roll(Rotation.from_matrix(item_rotation@orientation).as_quat(),1)
            mujoco.mj_forward(self.model,d)
            collision=self.forbidden(d,allowed,assembly_contact=bool(components))
            if collision:
                return collision
        return None

    def hold_transform(self,name):
        p,r=self.plant.pose(name)
        tool,rot=self.tcp()
        self.held[self.side]=(name,rot.T@(p-tool),rot.T@r)

    def grip_fraction(self):
        if is_o6_model(self.plant.actuator_names):
            return o6_grip_fraction(self.plant, self.side)
        prefix="idx72_" if self.side=="r" else "idx32_"
        m=next(n for n in self.plant.actuator_names if n.startswith(prefix))
        return self.plant.q(m)/float(self.model.actuator_ctrlrange[self.plant.names[m],0])

    def finger_distances(self,target,data):
        if is_o6_model(self.plant.actuator_names):
            distances=[]
            for geom_name in o6_pad_geom_names(self.side):
                pad=self.model.geom(geom_name).id
                distances.append(min(mujoco.mj_geomDistance(self.model,data,pad,int(g),0.2,None)
                                     for g in self.plant.object_geoms[target]))
            return distances
        distances=[]
        for finger in (1,2):
            pad=self.model.geom(f"pad_gripper_{self.side}_support_link{finger}").id
            distances.append(min(mujoco.mj_geomDistance(self.model,data,pad,int(g),0.2,None)
                                 for g in self.plant.object_geoms[target]))
        return distances

    def grasp_options(self,name):
        ctr,rot=self.plant.pose(name)
        anchor={"pen":[0.035,0,0],"cap":[-0.011,0,0],"phone":[0,0,0]}[name]
        offset, sign_order = getattr(self, "grasp_preferences", {}).get(name, (0., (1, -1)))
        anchor[0] += offset
        ctr=ctr+rot@np.asarray(anchor)
        jaw=rot[:,0] if name=="phone" else rot[:,1]
        upright=name=="cap" and abs(rot[2,0])>0.85
        approach=np.array([1,0,0]) if upright else np.array([0,0,-1])
        if upright:
            jaw=np.array([0,1,0])
        closures=(0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.96,1.0)
        signs=sign_order
        for sign in signs:
            tool=orientation(approach,sign*jaw)
            offsets=(0.025,0.030,0.019,0.034,0.015,0.010,0.040) if upright else (0.041,0.038,0.045,0.035,0.033,0.030,0.049)
            for depth in offsets:
                target=ctr-approach*depth
                for q,_ in self.ik(target,tool,self.curr_q(),5):
                    d=self.plant.scratch
                    d.qpos[:]=self.data.qpos
                    d.qpos[list(self.nodes.values())]=q
                    for amount in closures:
                        for joint,value in self.plant.grip(amount,self.side).items():
                            d.joint(joint).qpos[0]=value
                        mujoco.mj_forward(self.model,d)
                        if self.forbidden(d,(name,)):
                            break
                        gaps=self.finger_distances(name,d)
                        if max(gaps)<=0.0016 and min(gaps)>-0.0055:
                            yield target,tool,amount,gaps
                            break
                    break

    def grasp(self,name):
        options=list(self.grasp_options(name))
        if not options:
            raise StageFailure(f"No unobstructed two-finger grasp candidate for {name}")
        for point,rot,amount,gaps in options:
            try:
                approach=rot[:,2]
                side_grasp=abs(approach[2])<0.5
                self.along(point-approach*0.140+np.array([0,0,0.105 if side_grasp else 0]),rot,direct=True)
                self.along(point-approach*0.051,rot)
                self.along(point,rot,allowed=(name,),distance_step=0.012,position_tolerance=0.004)
                result=close_until_contact(
                    lambda value:self.tick(self.plant.grip(value,self.side),repeat=4),
                    self.grip_fraction,0.,1.,1.,n_steps=28,settle_s=0,stall_steps=5,
                    hold_extra_frac=0.15,
                    read_force_fn=lambda:float(self.plant.loaded_grip(name,self.side)),force_threshold=0.5)
                self.tick(repeat=15)
                self.events.append({"phase":self.stage,"grip":result,"grasp_target":point.tolist(),
                                    "scratch_contact_closure":amount,"scratch_gap_m":gaps})
                if sum(row["grips"][name][self.side] for row in self.rows[-10:]) < 4:
                    raise StageFailure(f"Both pads did not maintain contact on {name}")
                self.hold_transform(name)
                return
            except StageFailure as exc:
                self.events.append({"phase":self.stage,"candidate_rejection":str(exc)})
                self.tick(self.plant.grip(0,self.side),repeat=10)
        raise StageFailure(f"Could not execute a physical grasp for {name}")

    def lift(self,name):
        height=self.plant.body(name).xpos[2]
        p,r=self.tcp()
        self.along(p+[0,0,0.090],r,allowed=(name,),position_tolerance=0.005)
        if self.plant.body(name).xpos[2]-height<0.065 or not self.plant.loaded_grip(name,self.side):
            raise StageFailure(f"{name} did not follow the fingers during lift")
        self.hold_transform(name)

    def item_pose(self,name,center,rotation,*,allow=(),fine=False):
        _,offset,relative=self.held[self.side]
        tool_rot=rotation@relative.T
        tool_pos=center-tool_rot@offset
        self.precision=fine
        try:
            self.along(tool_pos,tool_rot,allowed=(name,*allow),
                       distance_step=0.012 if fine else 0.023,
                       position_tolerance=0.0018 if fine else 0.007)
        finally:
            self.precision=False

    def align_over_box(self,name):
        box,rot=self.plant.pose("phone_box")
        self.item_pose(name,box+rot@[0,0,0.083],rot)

    def release_into_box(self,name):
        box,rot=self.plant.pose("phone_box")
        hi=self.plant.geometry["objects"]["phone_box"]["bbox"][1][2]
        # Release above the lip so the fingertips do not touch the thin walls.
        self.item_pose(name,box+rot@[0,0,hi+0.014],rot)
        self.release()

    def release(self):
        start=max(0.0,min(1.,self.grip_fraction()))
        for amount in np.linspace(start,0.,10):
            self.tick(self.plant.grip(amount,self.side),repeat=3)
        self.held.pop(self.side,None)
        self.tick(repeat=18)

    def retract(self,_name):
        p,r=self.tcp()
        self.along(p+[0,0,0.095],r)
        self.park_right_arm()

    def present(self,name):
        rot=Rotation.from_euler("z",-np.pi/2).as_matrix()
        self.item_pose(name,np.array([0.56,-0.090,1.055]),rot)
        self.hold_transform(name)

    def cap_goal(self,depth):
        p,r=self.plant.pose("pen")
        meta=self.plant.geometry["objects"]
        length=meta["pen"]["bbox"][0][0]-meta["cap"]["bbox"][1][0]+depth
        return p+r[:,0]*length,r@Rotation.from_euler("x",self.cap_roll).as_matrix()

    def align(self,name):
        # The authored cap opening has a square cross section. Quarter
        # turns preserve its fit while moving the wrist cameras apart.
        last=None
        for roll in (-np.pi/2,np.pi/2,np.pi,0.0):
            self.cap_roll=roll
            try:
                p,r=self.cap_goal(-0.115)
                self.item_pose(name,p,r)
                p,r=self.cap_goal(-0.037)
                self.item_pose(name,p,r)
                p,r=self.cap_goal(-0.009)
                self.item_pose(name,p,r,fine=True)
            except StageFailure as exc:
                last=exc
                self.events.append({"phase":self.stage,"cap_roll_rejected":roll,"reason":str(exc)})
                continue
            self.events.append({"phase":self.stage,"cap_roll_rad":roll})
            return
        raise last

    def insert(self,name):
        for depth in np.linspace(-0.005,0.040,19):
            self.hold_transform(name)
            p,r=self.cap_goal(float(depth))
            self.item_pose(name,p,r,allow=("pen",),fine=True)
            if not self.plant.loaded_grip(name,"l") or not self.plant.loaded_grip("pen","r"):
                raise StageFailure("Lost physical grip during cap insertion")
        actual=self.plant.cap_fit()
        self.events.append({"phase":self.stage,"fit":actual})
        if not 0.037<=actual["depth_m"]<=0.043 or actual["radial_m"]>0.0025 or actual["angle_rad"]>0.050:
            raise StageFailure(f"Cap did not seat: {actual}")

    def release_cap(self,name):
        self.release()
        self.retract(name)

    def place_capped_pen(self,name):
        p,r=self.plant.pose(name)
        lo=self.plant.geometry["objects"]["cap"]["bbox"][0][2]
        p[2]=self.plant.geometry["table_z"]-lo+0.004
        self.item_pose(name,p,r,allow=("cap",))
        self.release()

    def execute(self,steps):
        self.plant.reset(HOME)
        self.tick(repeat=60)
        self.parked={s:np.array([self.plant.q(n) for n in self.plant.actuator_names if f"_arm_{s}_" in n]) for s in "rl"}
        skills={s:getattr(self,s) for s in (
            "grasp","lift","align_over_box","release_into_box","retract","present","align",
            "insert","release_cap","place_capped_pen")}
        for step in steps:
            self.select(step["arm"][0])
            name=step["skill"]
            self.mark(name+"_"+step["object"])
            skills[name](step["object"])
        self.mark("settled")
        self.tick(repeat=70)
