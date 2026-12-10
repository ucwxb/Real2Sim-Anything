"""Check gripper contact and door motion against the recorded hinge events."""
import numpy as np
from scipy.spatial.transform import Rotation


def evaluate(evidence):
    with np.load(evidence / "render_trajectory.npz", allow_pickle=False) as trace:
        paths = trace["body_paths"].tolist()
        poses = trace["positions_rotations_xyzw"]
        if len(poses) < 170:
            return {"verdict": "failure", "frames": len(poses), "required_release_frame": 169}
        door = "/World/Assets/microwave_door_hinge/"
        base = Rotation.from_quat(poses[:, paths.index(door + "Base"), 3:])
        moving = Rotation.from_quat(poses[:, paths.index(door + "Moving"), 3:])
        relative = base.inv() * moving
        delta = (relative[0].inv() * relative).as_quat()
        angles = np.rad2deg(np.unwrap(2 * np.arctan2(delta[:, 2], delta[:, 3])))
    with np.load(evidence / "robot_trajectory.npz", allow_pickle=False) as trace:
        obj = trace["object_names"].tolist().index("microwave_door_hinge")
        times = trace["time"]
        stamps = trace["timestamps"]
        push = (times >= stamps[92]) & (times <= stamps[107])
        force = np.linalg.norm(trace["contact_forces"][push, obj], axis=-1).max()
    # Source annotation: 30 ± 15 degrees at frame 107, door seated by 138,
    # final rotation 70 ± 20 degrees at frame 169, relative to its open pose.
    checks = {
        "gripper_contact_during_push": bool(force > 0),
        "push_angle_in_window": bool(abs(angles[107] - 30) <= 15),
        "seated_through_release": bool(np.all(np.abs(angles[138:170] - 70) <= 20)),
    }
    return {"verdict": "success" if all(checks.values()) else "failure",
            "checks": checks, "peak_gripper_force_n": float(force),
            "angle_deg": {str(i): float(angles[i]) for i in (0, 107, 138, 169)}}
