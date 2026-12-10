"""Resume a measured two-arm trajectory correction on its registered source and workspace."""
import hashlib
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest
from . import dual_franka as dual
from .motion import calibration


def fixed_geometry(assets):
    return digest({k:v for k,v in assets.items() if not v["dynamic"]})


def compatible(folder, source, assets, adjustment):
    path = folder / "trajectory-repair.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    offset, scale = calibration(adjustment or {})
    rot, translation = dual.source_registration(source["motion"], offset)
    if (record["source"] != digest(json.loads((folder.parent/"input.json").read_text()))
            or record["fixed_geometry"] != fixed_geometry(assets) or record["jaw_scale"] != scale
            or not np.allclose(record["registration_R"], rot, rtol=0, atol=1e-8)
            or not np.allclose(record["registration_t_m"], translation, rtol=0, atol=1e-8)):
        return None
    if hashlib.sha256((folder/"trajectory-repair.npz").read_bytes()).hexdigest() != record["controls_sha256"]:
        raise ValueError("Measured dual-arm correction archive changed")
    return record


def preceding(candidate, source, assets, adjustment):
    for folder in sorted(candidate.parent.glob("round-*"),reverse=True):
        if folder.name >= candidate.name:
            continue
        record = compatible(folder, source, assets, adjustment)
        if record:
            return folder, record
        if (folder/"next-retarget.json").is_file():
            break
    return None


def apply(model, source, folder, record):
    from .dual_posture import improves, preserves_tracking
    with np.load(folder/"trajectory-repair.npz", allow_pickle=False) as track:
        q = track["q"]
    if q.shape != (source["frames"],16) or not np.isfinite(q).all():
        raise ValueError("Incomplete dual-arm trajectory on the recorded video clock")
    lo, hi = np.array([model.joint(j).range for j in dual.JOINTS[:14]]).T
    if np.any(q[:,:14] < lo-1e-6) or np.any(q[:,:14] > hi+1e-6):
        raise ValueError("Trajectory correction exceeds Panda joint limits")
    baseline = json.loads((folder/"solution/control-fit.json").read_text())
    for i,side in enumerate(dual.SIDES):
        widths = np.asarray(source["motion"][side+"_width"]).reshape(-1)*record["jaw_scale"]
        if not np.allclose(q[:,14+i], np.clip(widths/2,0,.04), rtol=0, atol=1e-8):
            raise ValueError("Dual-arm correction changed the source aperture")
        pos = model.body(side+"_link0").id
        mount = record["mounts"][i]
        model.body_pos[pos] = mount[:3]
        model.body_quat[pos] = Rotation.from_euler("z",mount[3]).as_quat(scalar_first=True)
    mj.mj_setConst(model, mj.MjData(model))
    measured = dual.pose_collisions(model,q)
    rotation = np.asarray(record["registration_R"])
    translation = np.asarray(record["registration_t_m"])
    data = mj.MjData(model)
    indices = [model.joint(j).qposadr[0] for j in dual.JOINTS]
    fingers = [model.joint(s+"_finger_joint2").qposadr[0] for s in dual.SIDES]
    sites = [model.site(s+"_pinch").id for s in dual.SIDES]
    positions, axes = [], []
    for row in q:
        data.qpos[indices] = row
        data.qpos[fingers] = row[14:]
        mj.mj_kinematics(model,data)
        positions.append(data.site_xpos[sites].copy())
        axes.append(data.site_xmat[sites].reshape(2,3,3)[:,:,1].copy())
    tracking = {}
    for i,side in enumerate(dual.SIDES):
        motion = source["motion"][side]
        error = np.linalg.norm(np.array(positions)[:,i]-(motion[:,:3,3]@rotation.T+translation),axis=1)
        cosine = np.einsum("ni,ni->n",np.array(axes)[:,i],motion[:,:3,1]@rotation.T)
        angle = np.arccos(np.clip(abs(cosine),0,1))
        tracking[side] = dict(rms_ik_error_m=float(np.sqrt(np.mean(error**2))),
                              p95_ik_error_m=float(np.percentile(error,95)),
                              rms_source_closure_axis_error_rad=float(np.sqrt(np.mean(angle**2))),
                              peak_joint_speed_rad_s=float(abs(np.diff(q[:,7*i:7*i+7],axis=0)).max()*source["fps"]))
    if not improves(baseline["pose_collisions"]["selected"], measured) or not preserves_tracking(baseline, tracking):
        raise ValueError("Measured dual-arm correction lost its clearance or source-tracking improvement")
    fit = {k:baseline[k] for k in ("embodiment","registration_R","registration_t_m","jaw_scale")}
    fit.update(tracking,trajectory_repair=record["controls_sha256"],mounts=record["mounts"],
               registration=baseline["registration"],pose_collisions=dict(reference=baseline["pose_collisions"]["selected"],
               selected=measured,fixed_scene_geometry=True))
    camera = source["motion"]["camera"].copy()
    camera[:,:3,:3] = rotation@camera[:,:3,:3]@np.diag([1,-1,-1])
    camera[:,:3,3] = camera[:,:3,3]@rotation.T+translation
    return q,fit,camera
