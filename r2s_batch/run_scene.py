"""Run from an exported scene directory with NumPy and MuJoCo 3.3.7 installed."""

from pathlib import Path

import mujoco as mj
import numpy as np


def run(folder):
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mj.MjData(model)
    with np.load(folder / "robot_trajectory.npz", allow_pickle=False) as trace:
        controls = trace["controls"]
        times = trace["time"]
        expected = trace["q"]
        names = trace["control_joint_names"].tolist()
        drivers = [model.actuator(name + "__source_pd").id for name in names]
        scale = -model.actuator_biasprm[drivers, 1] / model.actuator_gainprm[drivers, 0]
        data.qpos[:] = expected[0]
        data.qvel[:] = trace["qd"][0]
        data.ctrl[drivers] = scale * controls[0]
        mj.mj_forward(model, data)
        ticks = 0
        max_error = 0.0
        for i in range(1, len(times)):
            end_tick = round(times[i] / model.opt.timestep)
            for step in range(ticks, end_tick):
                alpha = (step + 1 - ticks) / (end_tick - ticks)
                data.ctrl[drivers] = scale * ((1 - alpha) * controls[i - 1] + alpha * controls[i])
                mj.mj_step(model, data)
            ticks = end_tick
            mj.mj_forward(model, data)
            max_error = max(max_error, float(np.max(np.abs(data.qpos - expected[i]))))
    return {"frames": len(times), "steps": ticks, "max_abs_qpos_difference": max_error}


if __name__ == "__main__":
    print(run(Path(__file__).resolve().parent))
