"""Replay AgiBot measured joints, or solve both arms against recorded EgoDex pinch poses."""

import mujoco as mj
import numpy as np

from . import droid, dual_franka
from scipy.spatial.transform import Rotation

ARMS = [
    [f"idx{start + i}_arm_{side}_joint{i + 1}" for i in range(7)] for side, start in (("l", 21), ("r", 61))
]
JOINTS = (
    ARMS[0]
    + ARMS[1]
    + [
        "idx01_body_joint1",
        "idx02_body_joint2",
        "idx11_head_joint1",
        "idx12_head_joint2",
        "idx41_gripper_l_outer_joint1",
        "idx81_gripper_r_outer_joint1",
    ]
)


def calibration(value):
    if not isinstance(value, dict) or value.keys() - {"registration_offset_m", "jaw_scale"}:
        raise ValueError("Invalid oracle calibration keys")
    offset = np.asarray(value.get("registration_offset_m", [0.0, 0.0, 0.0]), dtype=float)
    scale = float(value.get("jaw_scale", 1.0))
    if (
        offset.shape != (3,)
        or not np.isfinite(offset).all()
        or max(abs(offset)) > 0.1
        or not 0.75 <= scale <= 1.25
    ):
        raise ValueError("Oracle adjustment outside supported registration or jaw range")
    return offset, scale


def control_joints(source):
    if source.get("embodiment") == "dual_franka":
        return dual_franka.JOINTS
    return droid.JOINTS if source["family"] == "droid" else JOINTS


def targets(model, source, adjustment=None):
    offset, scale = calibration(adjustment or {})
    if source.get("embodiment") == "dual_franka":
        return dual_franka.targets(model,source,offset,scale)
    if source["family"] == "droid":
        return droid.targets(source, scale)
    motion = source["motion"]
    limits = np.asarray([model.joint(k).range for k in JOINTS])
    if source["family"] == "agibot":
        q = motion["targets"].copy()
        if source.get("embodiment") == "AgiBot G1":
            from .agibot_gripper import measured
            return measured(model,source,q,scale)
        q[:, -2:] = limits[-2:, 0] + (q[:, -2:] * scale).clip(0, 1) * np.diff(limits[-2:], axis=1).ravel()
        return q, {"jaw_scale": scale}, None
    # Register the horizontal view direction to the robot's forward (+X) axis.
    forward = motion["camera"][0, :3, 2]
    yaw = np.arctan2(forward[1], forward[0])
    rot = Rotation.from_euler("z", -yaw).as_matrix()
    center = (motion["left"][0, :3, 3] + motion["right"][0, :3, 3]) / 2
    translation = np.array([0.52, 0, 0.86]) + offset - rot @ center
    n = source["frames"]
    q = np.zeros((n, len(JOINTS)))
    q[:, 14] = 0.22
    data = mj.MjData(model)
    data.qpos[model.joint(JOINTS[14]).qposadr[0]] = q[0, 14]
    report = {
        "jaw_scale": scale,
        "registration_R": rot.tolist(),
        "registration_t_m": translation.tolist(),
        "registration": "initial hand midpoint and horizontal camera heading; estimated",
    }
    for k, hand in enumerate(("left", "right")):
        arm = ARMS[k]
        body = model.body(f"gripper_{hand[0]}_center_link").id
        tips = [model.body(f"gripper_{hand[0]}_{side}_link5").id for side in ("inner", "outer")]
        qadr = [model.joint(j).qposadr[0] for j in arm]
        vadr = [model.joint(j).dofadr[0] for j in arm]
        bounds = limits[7 * k : 7 * k + 7]
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        errors = []
        for i, pose in enumerate(motion[hand]):
            goal = rot @ pose[:3, 3] + translation
            desired = rot @ pose[:3, :3]
            for _ in range(30 if i == 0 else 8):
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                pinch = data.xpos[tips].mean(axis=0)
                delta = goal - pinch
                angular = Rotation.from_matrix(desired @ data.xmat[body].reshape(3, 3).T).as_rotvec()
                if np.linalg.norm(delta) < 0.002 and np.linalg.norm(angular) < 0.05:
                    break
                mj.mj_jac(model, data, jp, jr, pinch, body)
                jac = np.vstack([jp[:, vadr], 0.15 * jr[:, vadr]])
                step = jac.T @ np.linalg.solve(jac @ jac.T + 0.001 * np.eye(6), np.r_[delta, 0.15 * angular])
                data.qpos[qadr] = np.clip(data.qpos[qadr] + np.clip(step, -0.12, 0.12), *bounds.T)
            mj.mj_kinematics(model, data)
            errors.append(np.linalg.norm(goal - data.xpos[tips].mean(axis=0)))
            q[i, k * 7 : k * 7 + 7] = data.qpos[qadr]
        # G1 outer drivers open with increasing angle. Interpolate the measured
        # native linkage span (metres) rather than treating the closed rest as open.
        spans = np.array([0.0040, 0.03238, 0.06018, 0.08566, 0.10724])
        driver = np.interp(motion[hand + "_width"] * scale, spans, [0.0, 0.25, 0.5, 0.75, 1.0])
        q[:, 18 + k] = driver.clip(*limits[18 + k])
        report[hand] = {
            "median_ik_error_m": float(np.median(errors)),
            "max_ik_error_m": max(errors),
            "estimated_open_span_m": float(spans[-1]),
        }
    cameras = motion["camera"].copy()
    cameras[:, :3, :3] = rot @ cameras[:, :3, :3] @ np.diag([1, -1, -1])
    cameras[:, :3, 3] = cameras[:, :3, 3] @ rot.T + translation
    return q, report, cameras
