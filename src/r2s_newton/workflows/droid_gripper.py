"""Invert DROID's measured Robotiq opening against the actual imported collision surfaces."""
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

# DROID normalizes Polymetis GripperState.width by metadata.max_width. The standard
# Robotiq driver reports its 2F-85 stroke as 0.085 m. Episodes here omit per-unit metadata.
NOMINAL_STROKE_M = .085


def actuator_closure(command, initial, fps, response):
    """Replay the original interval actions through a calibrated, causal jaw response."""
    command=np.asarray(command,dtype=float)
    delay=response["delay_frames"]
    gain=float(response["gain_per_frame"])
    closing=float(response["closing_rate_per_s"])
    opening=float(response["opening_rate_per_s"])
    if (command.ndim!=1 or not len(command) or not np.isfinite(command).all()
            or not 0.<=initial<=1. or not 0.<fps<=120 or type(delay) is not int or not 0<=delay<=6
            or not 0.<gain<=1. or not .1<=closing<=4. or not .1<=opening<=4.):
        raise ValueError("Invalid calibrated DROID gripper response")
    closure=np.empty_like(command)
    closure[0]=initial
    for frame in range(1,len(command)):
        index=frame-1-delay
        desired=np.clip(command[index],0.,1.) if index>=0 else initial
        delta=gain*(desired-closure[frame-1])
        closure[frame]=closure[frame-1]+np.clip(delta,-opening/fps,closing/fps)
    return closure


def heldout_gripper_response(inputs, episode, first_frame, last_frame):
    """Fit a causal response on other local episodes and validate on this grasp window."""
    from itertools import product
    from . import droid

    def available(folder):
        return all((folder/file).is_file() for file in ("source.json","trajectory.npz",*(v+".mp4" for v in droid.VIEWS)))

    if not available(inputs/episode):
        return None
    source=droid.load(inputs,episode)
    if source["gripper_action"] is None or not 0<=first_frame<last_frame<source["frames"]:
        return None
    fps=source["fps"]
    candidates=list(product(range(4),(.6,1.),(1.1,1.6,2.2),(1.1,2.2)))
    delay,gain,closing,opening=np.asarray(candidates).T
    loss=np.zeros(len(candidates))
    examples={}
    for folder in sorted(inputs.glob("droid_*/")):
        if folder.name==episode or not available(folder):
            continue
        other=droid.load(inputs,folder.name)
        cmd=other["gripper_action"]
        sha=other["trajectory_sha256"]
        if cmd is None or other["fps"]!=fps or sha==source["trajectory_sha256"] or sha in examples.values():
            continue
        obs=other["motion"]["targets"][:,-1]
        moving=np.abs(np.diff(obs,prepend=obs[0]))>.02
        if moving.sum()<6:
            continue
        examples[folder.name]=sha
        state=np.full(len(candidates),obs[0])
        for frame in range(1,len(cmd)):
            indices=frame-1-delay.astype(int)
            desired=np.where(indices<0,obs[0],np.clip(cmd[np.maximum(0,indices)],0.,1.))
            state+=np.clip(gain*(desired-state),-opening/fps,closing/fps)
            if moving[frame]:
                loss+=np.abs(state-obs[frame])/moving.sum()
    if len(examples)<2:
        return None
    d,g,c,o=candidates[int(np.argmin(loss))]
    response=dict(delay_frames=d,gain_per_frame=g,closing_rate_per_s=c,opening_rate_per_s=o)
    obs=source["motion"]["targets"][:,-1]
    cmd=source["gripper_action"]
    window=slice(first_frame,last_frame+1)
    def gap_error(closure):
        return float(NOMINAL_STROKE_M*np.abs(closure[window]-obs[window]).mean())
    direct=gap_error(np.r_[obs[0],cmd[:-1]])
    calibrated=gap_error(actuator_closure(cmd,obs[0],fps,response))
    return {"response":response,"training_episode_hashes":examples,"holdout":episode,
            "holdout_sha256":source["trajectory_sha256"],"frames":[first_frame,last_frame],
            "uncalibrated_gap_mae_m":direct,"calibrated_gap_mae_m":calibrated}


def finger_geometry(model):
    """Return vertices of each pad collider in its rigid finger's local coordinates."""
    result = []
    for side in ("left", "right"):
        geom = model.geom(side+"_inner_finger_collision0").id
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        rotation = Rotation.from_quat(model.geom_quat[geom],scalar_first=True)
        result.append((model.geom_bodyid[geom],rotation.apply(vertices)+model.geom_pos[geom]))
    return result


@lru_cache(maxsize=1)
def reference_model():
    from .droid import ROBOT
    return mj.MjModel.from_xml_path(str(ROBOT))


def follower_angles(model, angle):
    driver = model.joint("finger_joint").id
    followers = {model.joint(a).name:float(np.polynomial.polynomial.polyval(angle,c[:5]))
                 for a,b,c in zip(model.eq_obj1id,model.eq_obj2id,model.eq_data) if b == driver}
    if len(followers) != 5:
        raise ValueError("Expected five Robotiq linkage followers")
    return followers


def joint_mechanics():
    model = reference_model()
    joints = {}
    for j in range(model.njnt):
        name = model.joint(j).name
        dof = model.jnt_dofadr[j]
        joints["panda_"+name if name.startswith("joint") else name] = [
            float(model.dof_armature[dof]),float(model.dof_damping[dof])]
    return dict(joints=joints, followers={model.joint(a).name:dict(driver=model.joint(b).name,
                solref=ref.tolist(),slope=float(poly[1])) for a,b,ref,poly in
                zip(model.eq_obj1id,model.eq_obj2id,model.eq_solref,model.eq_data)})


@lru_cache(maxsize=1)
def width_curve():
    model = reference_model()
    state = mj.MjData(model)
    driver = model.joint("finger_joint")
    angles = np.linspace(*driver.range,129)
    pads = finger_geometry(model)
    base = model.body("robotiq_85_base_link").id
    widths = []
    for angle in angles:
        state.qpos[driver.qposadr] = angle
        for name,value in follower_angles(model,angle).items():
            state.qpos[model.joint(name).qposadr] = value
        mj.mj_kinematics(model,state)
        axis = state.xmat[base].reshape(3,3)[:,0]
        projections = [(points @ state.xmat[i].reshape(3,3).T + state.xpos[i]) @ axis for i,points in pads]
        widths.append(projections[0].min()-projections[1].max())
    widths = np.asarray(widths)
    if not (np.all(np.diff(widths)<0) and widths[0]>0>widths[-1]):
        raise ValueError("Robotiq collision meshes do not bracket physical closure monotonically")
    return angles,widths


def driver_from_width(closure, scale):
    angles,widths = width_curve()
    desired = NOMINAL_STROKE_M * (1-np.clip(np.asarray(closure)*scale,0,1))
    commands = np.interp(desired,widths[::-1],angles[::-1])
    return commands, dict(width_mapping="inverse collision-face gap",source_stroke_m=NOMINAL_STROKE_M,
                          source_stroke_basis="standard Polymetis Robotiq stroke; per-unit metadata unavailable",
                          model_open_gap_m=float(widths[0]),zero_gap_driver_rad=float(np.interp(0,widths[::-1],angles[::-1])),
                          open_limit_frames=int(np.count_nonzero(desired>widths[0])),
                          open_limit_max_error_m=float(np.maximum(desired-widths[0],0).max(initial=0)))


def arm_tracking_errors(model, measured_joints, replay_base, replay_flange):
    """Compare replay and recorded flange poses in their respective robot-base frames."""
    state = mj.MjData(model)
    base = model.body('link0').id
    flange = model.body('flange').id
    arm = [model.joint(f'joint{i}').qposadr[0] for i in range(1,8)]
    local_positions = []
    local_rotations = []
    for joints in measured_joints:
        state.qpos[arm] = joints
        mj.mj_kinematics(model,state)
        base_matrix = state.xmat[base].reshape(3,3)
        local_positions.append(base_matrix.T @ (state.xpos[flange]-state.xpos[base]))
        local_rotations.append(base_matrix.T @ state.xmat[flange].reshape(3,3))
    inverse_base = Rotation.from_quat(replay_base[:,3:]).inv()
    position = inverse_base.apply(replay_flange[:,:3]-replay_base[:,:3])
    orientation = inverse_base * Rotation.from_quat(replay_flange[:,3:])
    linear = np.linalg.norm(position-np.asarray(local_positions),axis=1)
    angular = np.degrees((Rotation.from_matrix(local_rotations).inv()*orientation).magnitude())
    return linear,angular


def pad_support_clearance(vertices, bounds):
    """Signed vertical distance for pad samples over the modeled support footprint."""
    low,high=np.asarray(bounds)
    inside=np.all((vertices[:,:2]>=low[:2])&(vertices[:,:2]<=high[:2]),axis=1)
    return float(vertices[inside,2].min()-high[2]) if inside.any() else None


def support_approach(source, replay, record, frames):
    """Compare encoder FK and native pad clearances on the approach to a cloth pinch."""
    from .droid_usd import body_path
    track=replay/"render_trajectory.npz"
    if not track.is_file() or not record.get("support_bounds"):
        return []
    with np.load(track,allow_pickle=False) as tr:
        paths=tr["body_paths"].tolist()
        poses=tr["positions_rotations_xyzw"]
    def index(name):
        return paths.index(body_path(name).replace("/Robot/","/World/Franka/",1))
    model=reference_model()
    state=mj.MjData(model)
    flange_base=model.body("link0").id
    base_track=poses[:,index("link0")]
    pads=finger_geometry(model)
    q=source["motion"]["targets"]
    rows=[]
    for frame in sorted(set(frames)):
        if not 0<=frame<min(len(poses),len(q)):
            continue
        for i,value in enumerate(q[frame,:7]):
            state.qpos[model.joint(f"joint{i+1}").qposadr[0]]=value
        driver=driver_from_width(q[frame:frame+1,-1],1.)[0][0]
        for name,value in (follower_angles(model,driver)|{"finger_joint":driver}).items():
            state.qpos[model.joint(name).qposadr[0]]=value
        mj.mj_kinematics(model,state)
        base=base_track[frame]
        clearances={}
        for body,vertices in pads:
            name=model.body(body).name
            local=(vertices@state.xmat[body].reshape(3,3).T+state.xpos[body]-state.xpos[flange_base])
            local=local@state.xmat[flange_base].reshape(3,3)
            ref=Rotation.from_quat(base[3:]).apply(local)+base[:3]
            actual=poses[frame,index(name)]
            native=Rotation.from_quat(actual[3:]).apply(vertices)+actual[:3]
            clearances[name]={"encoder_fk_m":pad_support_clearance(ref,record["support_bounds"]),
                              "replay_m":pad_support_clearance(native,record["support_bounds"])}
        rows.append({"frame":frame,"clearance":clearances})
    return rows


def native_widths(source, body_trace, checks):
    """Measure true pad projections after dynamics, including tracking and contact errors."""
    from .droid_usd import body_path
    model = reference_model()
    with np.load(body_trace,allow_pickle=False) as trace:
        paths = trace["body_paths"].tolist()
        poses = trace["positions_rotations_xyzw"]
        if poses.shape != (source["frames"],len(paths),7) or not np.isclose(trace["fps"],source["fps"]):
            raise ValueError("Expected one native DROID pose for every source frame")
        def body(name):
            return poses[:,paths.index(body_path(name).replace("/Robot/","/World/Franka/",1))]
        base = body("robotiq_85_base_link")
        axis = Rotation.from_quat(base[:,3:]).apply([1.,0.,0.])
        limits = []
        for side,(i,vertices) in enumerate(finger_geometry(model)):
            finger = body(model.body(i).name)
            local_axis = Rotation.from_quat(finger[:,3:]).inv().apply(axis)
            projection = local_axis @ vertices.T
            edge = projection.min(axis=1) if side==0 else projection.max(axis=1)
            limits.append(edge+np.einsum("ij,ij->i",finger[:,:3]-base[:,:3],axis))
        linear,angular = arm_tracking_errors(model,source["motion"]["targets"][:,:7],body('link0'),body('flange'))
    gaps = limits[0]-limits[1]
    target = NOMINAL_STROKE_M*(1-np.clip(source["motion"]["targets"][:,-1],0,1))
    frames = sorted({r["frame"] for r in checks if r["hand"]!="none"})
    measured = [dict(frame=f,native_gap_m=round(float(gaps[f]),5),observed_hardware_gap_m=round(float(target[f]),5),
                     flange_position_error_m=round(float(linear[f]),5),flange_orientation_error_deg=round(float(angular[f]),3))
                for f in frames]
    actions=source.get("gripper_action")
    if actions is not None:
        for row in measured:
            if row["frame"]>0:
                command=NOMINAL_STROKE_M*(1-actions[row["frame"]-1])
                row["preceding_source_action_gap_m"]=round(float(command),5)
    return dict(source_stroke_m=NOMINAL_STROKE_M,minimum_signed_gap_m=round(float(gaps.min()),5),
                p95_absolute_width_error_m=round(float(np.percentile(np.abs(gaps-target),95)),5),
                p95_flange_position_error_m=round(float(np.percentile(linear,95)),5),
                p95_flange_orientation_error_deg=round(float(np.percentile(angular,95)),3),
                at_required_contact=measured)
