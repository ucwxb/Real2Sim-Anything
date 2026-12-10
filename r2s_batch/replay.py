"""Execute the fixed demonstration, render measured states, and package the selected run."""

import subprocess
import time
from contextlib import ExitStack, contextmanager

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .motion import control_joints, targets
from .provider import save
from .sources import video_info


class InvalidRollout(ValueError):
    """The generated scene could not sustain the recorded trajectory."""


@contextmanager
def encoder(path, width, height, fps):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"Encoding {path.name} failed")


def run(folder, source, assets, controller=None):
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mj.MjData(model)
    if controller is None:
        controller = targets(model, source)
    q, mapping, cameras = controller
    save(folder / "retarget.json", mapping)
    joints = control_joints(source)
    drivers = np.array([model.actuator(j + "__source_pd").id for j in joints])
    adr = [model.joint(j).qposadr[0] for j in joints]
    kp = -model.actuator_biasprm[drivers, 1]
    # Native affine PD actuators take kp * position as their input.
    gain = model.actuator_gainprm[drivers, 0]
    if min(kp) <= 0 or min(gain) <= 0:
        raise ValueError("Expected the native G1 position drives")
    data.qpos[adr] = q[0]
    if source.get("embodiment") == "dual_franka":
        for i,side in enumerate(("left","right")):
            data.joint(side+"_finger_joint2").qpos[:] = q[0,14+i]
    data.ctrl[drivers] = kp * q[0] / gain
    mj.mj_forward(model, data)
    names = [a["id"] for a in assets]
    bodies = [model.body("asset_" + name).id for name in names]
    active_ids = {body for body, a in zip(bodies, assets) if a["dynamic"]}
    fingers = {i for i in range(model.nbody) if model.body(i).name.startswith("gripper_")}
    finger_side = {
        i: s
        for i in fingers
        for s, side in enumerate(("l", "r"))
        if model.body(i).name.startswith((f"gripper_{side}_inner_", f"gripper_{side}_outer_"))
    }
    if source["family"] == "droid":
        fingers = {
            i for i in range(model.nbody) if model.body(i).name.endswith(("_inner_finger", "_outer_finger"))
        }
        finger_side = dict.fromkeys(fingers, 1)
    if source.get("embodiment") == "dual_franka":
        finger_side = {model.body(side+"_"+jaw+"_finger").id:i for i,side in enumerate(("left","right")) for jaw in ("left","right")}
        fingers = set(finger_side)
    asset_index = {b: j for j, b in enumerate(bodies)}
    named_contacts = np.zeros((len(q), 2, len(names)), dtype=bool)
    positions, velocities, object_poses, forces, times = [], [], [], [], []
    dt = model.opt.timestep
    frame_times = source["motion"].get("times", np.arange(len(q)) / source["fps"])
    start = time.monotonic()
    penetration = 0.0
    deepest_contact = None
    ticks = 0
    force = np.empty(6)
    with ExitStack() as stack:
        w = 480
        h = 2 * round(w * source["height"] / source["width"] / 2)
        renderer = mj.Renderer(model, h, w)
        stack.callback(renderer.close)
        videos = {
            cam: stack.enter_context(encoder(folder / f"{cam}.mp4", w, h, source["fps"]))
            for cam in source["videos"]
        }
        for i in range(len(q)):
            end_tick = round(frame_times[i] / dt)
            peak_force = 0.0
            for step in range(ticks, end_tick):
                alpha = (step + 1 - ticks) / (end_tick - ticks)
                target = (1 - alpha) * q[max(0, i - 1)] + alpha * q[i]
                data.ctrl[drivers] = kp * target / gain
                mj.mj_step(model, data)
                for c in range(data.ncon):
                    contact = data.contact[c]
                    a, b = model.geom_bodyid[contact.geom]
                    if (a in finger_side and b in asset_index) or (b in finger_side and a in asset_index):
                        finger, obj = (a, b) if a in finger_side else (b, a)
                        mj.mj_contactForce(model, data, c, force)
                        if force[0] > 0.01:
                            named_contacts[i, finger_side[finger], asset_index[obj]] = True
                    if (a in fingers and b in active_ids) or (b in fingers and a in active_ids):
                        mj.mj_contactForce(model, data, c, force)
                        peak_force = max(peak_force, float(force[0]))
                    if -contact.dist > penetration:
                        penetration = -float(contact.dist)
                        deepest_contact = {
                            "frame": i,
                            "geoms": [model.geom(int(g)).name for g in contact.geom],
                            "bodies": [model.body(int(j)).name for j in (a, b)],
                        }
            ticks = end_tick
            if cameras is not None:
                cam = model.camera("ego")
                cam.pos[:] = cameras[i, :3, 3]
                cam.quat[:] = Rotation.from_matrix(cameras[i, :3, :3]).as_quat()[[3, 0, 1, 2]]
                cam.fovy[:] = np.degrees(
                    2 * np.arctan(source["height"] / (2 * source["motion"]["intrinsic"][1, 1]))
                )
            mj.mj_forward(model, data)
            if (
                not np.isfinite(data.qpos).all()
                or abs(data.time - ticks * dt) > dt
                or any(data.warning[k].number for k in range(len(data.warning)))
            ):
                raise InvalidRollout(f"MuJoCo numerical or capacity warning at frame {i}")
            times.append(data.time)
            forces.append(peak_force)
            positions.append(data.qpos.copy())
            velocities.append(data.qvel.copy())
            object_poses.append(np.column_stack([data.xpos[bodies], data.xquat[bodies]]))
            for cam, pipe in videos.items():
                renderer.update_scene(data, camera=cam)
                pipe.write(renderer.render().tobytes())
    for cam in source["videos"]:
        if video_info(folder / f"{cam}.mp4")[0] != len(q):
            raise ValueError(f"Incomplete simulation video for {cam}")
    poses = np.asarray(object_poses)
    tracks = dict(
        time=times,
        controls=q,
        control_joint_names=joints,
        q=positions,
        qd=velocities,
        joint_position=np.array(positions)[:, adr],
        object_names=names,
        object_poses=poses,
        gripper_contact_peak_N=forces,
        named_gripper_contact=named_contacts,
    )
    if cameras is not None:
        tracks["camera_world_from_mujoco"] = cameras
    np.savez_compressed(folder / "robot_trajectory.npz", **tracks)
    metrics = dict(
        backend="mujoco",
        frames=len(q),
        physics_steps=ticks,
        timestep_s=dt,
        elapsed_s=time.monotonic() - start,
        max_penetration_m=penetration,
        deepest_contact=deepest_contact,
        gripper_contact_frames=int(np.count_nonzero(np.asarray(forces) > 0.01)),
        max_displacement_m={
            n: float(np.max(np.linalg.norm(poses[:, j, :3] - poses[0, j, :3], axis=1)))
            for j, n in enumerate(names)
        },
        control_tracking_rms=float(np.mean((tracks["joint_position"] - q) ** 2) ** 0.5),
    )
    save(folder / "physics.json", metrics)
    return metrics, controller


def export_usd(folder, source):
    from mujoco.usd.exporter import USDExporter
    from pxr import Usd, UsdGeom

    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mj.MjData(model)
    with np.load(folder / "robot_trajectory.npz", allow_pickle=False) as trace:
        data.qpos[:] = trace["q"][0]
        if "camera_world_from_mujoco" in trace:
            pose = trace["camera_world_from_mujoco"][0]
            cam = model.camera("ego")
            cam.pos[:] = pose[:3, 3]
            cam.quat[:] = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
            cam.fovy[:] = np.degrees(
                2 * np.arctan(source["height"] / (2 * source["motion"]["intrinsic"][1, 1]))
            )
    mj.mj_forward(model, data)
    exp = USDExporter(
        model,
        width=320,
        height=240,
        output_directory_root=str(folder),
        output_directory="usd",
        camera_names=list(source["videos"]),
        verbose=False,
    )
    exp.update_scene(data)
    UsdGeom.SetStageMetersPerUnit(exp.stage, 1.0)
    exp.save_scene("usdc")
    path = folder / "scene.usda"
    path.write_text(
        '#usda 1.0\n(\n defaultPrim = "World"\n metersPerUnit = 1\n upAxis = "Z"\n'
        " subLayers = [@./usd/frames/frame_1.usdc@]\n)\n"
    )
    stage = Usd.Stage.Open(str(path))
    if not stage or stage.GetCompositionErrors() or not any(p.IsA(UsdGeom.Mesh) for p in stage.Traverse()):
        raise ValueError("USD export did not reopen as a composed mesh scene")
