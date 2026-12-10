"""Validate the real trajectory of the Newton ball-drop fixture."""

import numpy as np


def evaluate(evidence):
    with np.load(evidence / "robot_trajectory.npz", allow_pickle=False) as trajectory:
        z = trajectory["object_poses"][:, 0, 2]
        vz = trajectory["object_velocities"][:, 0, 2]
    success = (len(z) == 160 and 0.275 < z[0] <= 0.28 and vz.min() < -0.8
               and z.min() <= 0.2 and 0.19 < z[-1] < 0.21 and abs(vz[-1]) < 0.1)
    return {"verdict": "success" if success else "failure", "initial_z_m": float(z[0]),
            "minimum_z_m": float(z.min()), "final_z_m": float(z[-1]),
            "minimum_vz_m_s": float(vz.min()), "final_vz_m_s": float(vz[-1])}
