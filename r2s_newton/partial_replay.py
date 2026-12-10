"""Retain finite solver readbacks for repairing a failed trajectory."""
import numpy as np


def save_prefix(output, boundary, rows, stride, dt, names, commands, servo):
    """Frame zero is the boundary. Subsequent samples follow complete control intervals only."""
    if boundary is None:
        return
    samples = [boundary, *rows[stride-1::stride]]
    poses, velocities, joints, _, forces = map(np.stack,zip(*samples))
    intervals = len(samples)-1
    with (output/"partial-trajectory.npz.tmp").open("wb") as dst:
        np.savez_compressed(dst,object_names=names,source_frame=np.arange(len(samples)),
                            time_s=np.arange(len(samples))*stride*dt,
                            last_finite_time_s=len(rows)*dt,object_xyz_m=poses[:,:,:3],
                            object_velocities=velocities,joint_position=joints,contact_forces=forces,
                            controls=commands[:intervals],**{k:v[:intervals] for k,v in servo.items()})
    (output/"partial-trajectory.npz.tmp").replace(output/"partial-trajectory.npz")
