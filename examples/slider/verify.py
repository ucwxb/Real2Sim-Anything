"""Score terminal joint position and settling from the executed simulation."""
import numpy as np


def evaluate(evidence):
    with np.load(evidence / "robot_trajectory.npz", allow_pickle=False) as trace:
        x = trace["joint_position"][:, 0]
    # Four control samples span the last 0.20 seconds at 15 Hz.
    reached = abs(float(x[-1]) - 0.24) < 0.015
    settled = float(np.ptp(x[-4:])) < 0.005
    return {"verdict": "success" if reached and settled else "failure",
            "final_position_m": float(x[-1]), "settled": settled}
