"""Task-state verifier for a named rigid object lifted and left in a goal region."""

import json
from pathlib import Path

import numpy as np


def evaluate(evidence):
    goal = json.loads(Path(__file__).with_name("goal.json").read_text())
    task = json.loads((evidence / "source/task_spec.json").read_text())
    sensors = task["evidence"].get("contact_sensors", [])
    target = task["objects"].get(goal["object"])
    if target not in sensors:
        return {"verdict": "inconclusive", "reason": "The target has no recorded finger contact sensor"}
    with np.load(evidence / "robot_trajectory.npz", allow_pickle=False) as trace:
        names = trace["object_names"].tolist()
        if goal["object"] not in names:
            return {"verdict": "inconclusive", "reason": "Tracked target is missing"}
        object_index = names.index(goal["object"])
        positions = trace["object_poses"][:, object_index, :3]
        times = trace["time"][1:]
        contact_field = task["evidence"].get("contact_field", "contact_forces")
        forces = trace[contact_field][1:, sensors.index(target)]
    if (len(positions) < 2 or len(times) != len(positions) or len(forces) != len(positions)
            or not np.isfinite(positions).all() or not np.isfinite(forces).all()):
        return {"verdict": "inconclusive", "reason": "Incomplete target or contact trace"}
    tail = times >= times[-1] - goal["hold_s"]
    xyz = positions[tail]
    motion = float(np.linalg.norm(xyz - xyz[-1], axis=1).max())
    rise = float(positions[:, 2].max() - positions[0, 2])
    lower, upper = np.asarray(goal["goal_bounds_m"])
    checks = {
        "grasped": bool(np.linalg.norm(forces, axis=-1).max() >= goal["contact_n"]),
        "lifted": rise >= goal["lift_m"],
        "in_goal": bool(np.all((lower <= xyz) & (xyz <= upper))),
        "settled": bool(times[-1] - times[0] >= goal["hold_s"] and motion <= goal["hold_drift_m"]),
        "released": bool(np.linalg.norm(forces[tail], axis=-1).max() < goal["contact_n"]),
    }
    return {"verdict": "success" if all(checks.values()) else "failure",
            "checks": checks, "terminal_xyz_m": positions[-1].tolist(),
            "rise_m": rise, "terminal_drift_m": motion}
