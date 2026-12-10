"""Map measured AgiBot encoders into the native USD driver's opening direction."""
import hashlib

import h5py
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

# Independent AgiBot task 359, encoder_full input contract (left, right). No physical encoder unit is assumed.
OPEN = np.array([35.06666666666667, 34.888888888888886])
CLOSED = np.array([120.3, 119.88])


def driver_positions(encoders, jaw_scale=1.0):
    values=np.asarray(encoders,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=2 or not np.isfinite(values).all():
        raise ValueError("AgiBot requires two finite encoder channels")
    # The CAD opens at 1 rad. Larger source encoder readings correspond to closing.
    return np.clip(np.clip((CLOSED-values)/(CLOSED-OPEN),0,1)*jaw_scale,0,1)


def initial_linkage(model, angles):
    data=mj.MjData(model)
    report={}
    for side,angle in zip(("l","r"),angles):
        joints=[model.joint(i) for i in range(model.njnt) if f"gripper_{side}_" in model.joint(i).name]
        free=[j for j in joints if j.name.endswith(("joint0","joint3"))]
        anchors=[(model.site(eq.name+"__anchor0").id,model.site(eq.name+"__anchor1").id)
                 for eq in (model.eq(i) for i in range(model.neq))
                 if f"gripper_{side}_" in eq.name and eq.name.endswith("joint2")]
        if len(free)!=4 or len(anchors)!=2:
            raise ValueError("Expected both native four-bar linkage loops on the G1 hand")
        for joint in joints:
            if joint.name.endswith(("joint1","joint4")):
                data.qpos[joint.qposadr[0]]=angle
        dofs=[j.qposadr[0] for j in free]
        def residual(q):
            data.qpos[dofs]=q
            mj.mj_kinematics(model,data)
            return np.concatenate([data.site_xpos[a]-data.site_xpos[b] for a,b in anchors])
        seed=[angle if j.name.endswith("joint3") else -angle for j in free]
        fit=least_squares(residual,seed,bounds=np.array([j.range for j in free]).T,gtol=1e-13,xtol=1e-13,ftol=1e-13)
        gap=float(np.max(np.linalg.norm(residual(fit.x).reshape(-1,3),axis=1)))
        if not fit.success or gap>.0002:
            raise ValueError(f"Unclosed G1 linkage at its initial pose: {gap} m")
        tips=[data.xpos[model.body(f"gripper_{side}_{tag}_link5").id] for tag in ("inner","outer")]
        report[side]=dict(loop_residual_m=gap,pad_origin_span_m=float(np.linalg.norm(tips[0]-tips[1])),
                          passive_initial={j.name:float(data.qpos[j.qposadr[0]]) for j in joints
                                           if not j.name.endswith("outer_joint1")})
    return report


def measured(model, source, q, scale):
    with h5py.File(source["videos"]["head"].parent/"aux_state.h5") as recording:
        encoders=recording["state/effector/position"][:]
        commands=recording["action/effector/position"][:]
    if encoders.shape != (len(q),2) or commands.shape != encoders.shape:
        raise ValueError("Gripper state and action rows must match the source trajectory")
    if not np.isfinite(commands).all() or np.any((commands < 0) | (commands > 1)):
        raise ValueError("Expected normalized AgiBot gripper closure commands")
    observed=driver_positions(encoders)
    q[0,-2:]=observed[0]
    q[1:,-2:]=np.clip((1-commands[:-1])*scale,0,1)
    report=dict(source="state/effector/position",jaw_scale=scale,
                gripper_control_source="action/effector/position",interval_action="action[t] drives frames t to t+1",
                initial_gripper_source="state/effector/position[0]",
                action_sha256=hashlib.sha256(commands.tobytes()).hexdigest(),
                encoder_sha256=hashlib.sha256(encoders.tobytes()).hexdigest(),open_encoder=OPEN.tolist(),
                closed_encoder=CLOSED.tolist(),open_driver_rad=1.0,closed_driver_rad=0.0,
                calibration="Inverse affine estimate using independent task 359 observed endpoints; per-hand encoder units unspecified",
                linkage=initial_linkage(model,q[0,-2:]))
    return q,report,None


def compare_encoders(source, simulated, checks):
    with h5py.File(source["videos"]["head"].parent/"aux_state.h5") as recording:
        observed=driver_positions(recording["state/effector/position"][:])
    if simulated.shape != observed.shape or not np.isfinite(simulated).all():
        raise ValueError("Newton driver trace must cover both hands at every source frame")
    return dict(reference="state/effector/position", units="CAD driver radians", hands=["left","right"],
                absolute_error_p95=np.percentile(np.abs(simulated-observed),95,axis=0).tolist(),
                events=[dict(frame=i, observed=observed[i].tolist(), simulated=simulated[i].tolist())
                        for i in sorted({row["frame"] for row in checks})])
