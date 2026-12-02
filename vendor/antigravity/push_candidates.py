"""Search fingertip contact frames for unilateral slide-rail strokes."""

import numpy as np
import mujoco


def finger_vertices(controller, closure):
    plant = controller.plant
    dt = plant.scratch
    dt.qpos[:] = plant.data.qpos
    for name, val in plant.grip(closure).items():
        dt.joint(name).qpos[0] = val
    mujoco.mj_forward(plant.model, dt)
    tcp = dt.site("tcp_r")
    local = []
    for i in (1,2):
        item = plant.model.geom(f"pad_gripper_r_support_link{i}")
        mesh = plant.model.mesh(int(item.dataid[0]))
        draw = dt.geom(item.id)
        vertices = plant.model.mesh_vert[
            int(mesh.vertadr[0]):int(mesh.vertadr[0]+mesh.vertnum[0])]
        world = vertices @ draw.xmat.reshape(3,3).T + draw.xpos
        local.append((world-tcp.xpos) @ tcp.xmat.reshape(3,3))
    return local


def find_stroke_frames(controller, frame, sign, closure=0.85):
    """Evaluate actual hulls against the asset's handle and neighboring glass."""
    plant = controller.plant
    handle_id = plant.model.geom("col_mt_xpr204e__door_right__handle").id
    handle = plant.data.geom(handle_id).xpos.copy()
    depth = plant.model.geom_size[handle_id,1]
    support = finger_vertices(controller, closure)
    usable = []
    expected = ("xpr_right_door",)
    angles = (35,49,63,20,5,77,-12) if sign > 0 else (88,102,117,132,147,65,49,35,17)
    for yaw in angles:
        a = np.deg2rad(yaw)
        approach = np.array([np.cos(a),np.sin(a),0])
        cross = np.array([-approach[1],approach[0],0])
        for roll in (0,90,-45,45,180,-90,135):
            b = np.deg2rad(roll)
            y = np.cos(b)*np.array([0.,0.,1.]) + np.sin(b)*cross
            rot = frame(approach,y)
            offsets = ((0.001,0.004),(0.0035,0.004),(0.006,0.004))
            if sign < 0:
                offsets += ((0.001,0.013),(0.0035,0.013),(0.0035,-0.006))
            for finger, (outside, height) in [(f,o) for o in offsets for f in (0,1)]:
                p = support[finger] @ rot.T
                ax = sign*p[:,0]
                leading_p = p[ax>=np.max(ax)-0.002].mean(0)
                contact = handle + [-sign*(depth+0.002),-outside,height]
                tcp = contact-leading_p
                for q, err in controller.ik(tcp,rot,controller.curr_q(),7):
                    scratch = plant.scratch
                    scratch.qpos[list(controller.nodes.values())] = q
                    for name,val in plant.grip(closure).items():
                        scratch.joint(name).qpos[0] = val
                    mujoco.mj_forward(plant.model,scratch)
                    bad = next(controller.forbidden_robot_contacts(scratch,expected),None)
                    if bad:
                        continue
                    gid = plant.model.geom(f"pad_gripper_r_support_link{finger+1}").id
                    gap = float(mujoco.mj_geomDistance(plant.model,scratch,gid,handle_id,0.12,None))
                    if not -0.001 < gap < 0.0045:
                        continue
                    if not stroke_corridor(controller,tcp,rot,q,sign,closure,expected):
                        continue
                    usable.append((tcp,rot,q,{"yaw":yaw,"roll":roll,"finger":finger+1,
                                              "handle_gap_m":gap,"ik_error":err,"closed_fraction":closure,
                                              "outside_m":outside,"height_m":height}))
                    break
            if len(usable)>=5:
                return usable
    return usable


def stroke_corridor(controller, point, rotation, initial_q, sign, closure, allowed):
    plant = controller.plant
    initial_door = plant.q("right_door_slide")
    q = initial_q
    for distance in (0.0045,0.028,0.056,0.082,0.101):
        target = point + [sign*distance,0,0]
        travel = float(np.clip(initial_door+sign*max(0,distance-0.0045),0,0.109))
        clear = None
        for candidate, _error in controller.ik(target,rotation,q,3):
            scratch = plant.scratch
            scratch.qpos[list(controller.nodes.values())] = candidate
            scratch.joint("right_door_slide").qpos[0] = travel
            for name,val in plant.grip(closure).items():
                scratch.joint(name).qpos[0] = val
            mujoco.mj_forward(plant.model,scratch)
            if next(controller.forbidden_robot_contacts(scratch,allowed),None) is None:
                clear = candidate
                break
        if clear is None:
            return False
        q = clear
    return True


def find_panel_swipe(controller, frame, closure):
    """Locate a controlled lateral friction push on the glass exterior."""
    plant = controller.plant
    pane = plant.model.geom("col_mt_xpr204e__door_right__glass")
    reference = plant.data.geom(pane.id).xpos.copy()
    vertices = finger_vertices(controller,closure)
    allowed = ("xpr_right_door",)
    for yaw in (60,75,49,90,35,105,20):
        a = np.deg2rad(yaw)
        d = np.array([np.cos(a),np.sin(a),0])
        cross = np.array([-d[1],d[0],0])
        for roll in (0,90,-45,45,180,-90):
            b = np.deg2rad(roll)
            rot = frame(d,np.cos(b)*np.array([0.,0.,1.])+np.sin(b)*cross)
            for finger,local in enumerate(vertices):
                pts = local @ rot.T
                contact_offset = pts[pts[:,1]>pts[:,1].max()-0.0016].mean(0)
                for dx,dz in ((-0.028,0.),(-0.055,0.035),(-0.05,-0.04),(0.013,0.015)):
                    point = reference+[dx,-0.0031,dz]-contact_offset
                    for q,err in controller.ik(point,rot,controller.curr_q(),5):
                        scratch = plant.scratch
                        scratch.qpos[list(controller.nodes.values())] = q
                        for name,val in plant.grip(closure).items():
                            scratch.joint(name).qpos[0] = val
                        mujoco.mj_forward(plant.model,scratch)
                        if next(controller.forbidden_robot_contacts(scratch,allowed),None):
                            continue
                        geom = plant.model.geom(f"pad_gripper_r_support_link{finger+1}")
                        gap = float(mujoco.mj_geomDistance(plant.model,scratch,geom.id,pane.id,0.12,None))
                        if 0.0<gap<0.0035 and stroke_corridor(controller,point,rot,q,-1,closure,allowed):
                            yield point,rot,q,{"mode":"panel_friction","yaw":yaw,"roll":roll,
                                               "finger":finger+1,"gap_m":gap,"ik_error":err}
                            break
