"""Locate camera occlusion in a partial RTX video using measured Panda joint states."""
import json
from collections import Counter

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import dual_franka as dual


def camera_rays(source, columns, rows):
    pixels = np.array([[x*source["width"], y*source["height"], 1.]
                       for y in np.linspace(.05, .95, rows) for x in np.linspace(.05, .95, columns)])
    k = source["motion"]["intrinsic"]
    local = (pixels @ np.linalg.inv(k[0] if k.ndim == 3 else k).T) * [1, -1, -1]
    return local / np.linalg.norm(local, axis=1)[:, None]


def failed_view(folder, source, assets):
    output = folder / "output"
    solution = folder / "solution"
    video = output / "ego.mp4"
    trace = output / "robot_trajectory.npz"
    if not video.is_file() or not trace.is_file():
        return None
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    with np.load(solution / "camera.npz", allow_pickle=False) as tracks:
        cameras = tracks["ego"]
    with np.load(trace, allow_pickle=False) as recording:
        states = recording["joint_position"]
    if not 0 <= count < len(cameras) or len(states) != len(cameras):
        return None

    model = dual.clearance_model(folder.parent.parent/"kinematics/dual-franka/scene.xml", assets)
    with np.load(output/"render_trajectory.npz", allow_pickle=False) as trace:
        labels = trace["body_paths"].tolist()
        poses = trace["positions_rotations_xyzw"][0]
    for side in dual.SIDES:
        mount = poses[labels.index(f"/World/{side.title()}Franka/panda_link0")]
        body = model.body(side + "_link0").id
        model.body_pos[body] = mount[:3]
        model.body_quat[body] = Rotation.from_quat(mount[3:]).as_quat(scalar_first=True)
    data = mj.MjData(model)
    mj.mj_setConst(model, data)
    spec = json.loads((solution/"task_spec.json").read_text())
    addresses = []
    for robot in spec["robots"]:
        side = {"/World/LeftFranka": "left", "/World/RightFranka": "right"}[robot["path"]]
        addresses.extend(model.joint(side+"_"+name.removeprefix("panda_")).qposadr[0] for name in robot["dofs"])
    if len(addresses) != states.shape[1]:
        raise ValueError("Recorded Panda joint columns disagree with the authored task")
    local = camera_rays(source, 11, 7)
    rows = []
    for frame in sorted({0, max(0, count-1), count}):
        data.qpos[addresses] = states[frame]
        mj.mj_forward(model,data)
        camera = cameras[frame]
        origin = np.ascontiguousarray(camera[:3,3])
        hit = np.zeros(1, dtype=np.int32)
        near = []
        for vector in np.ascontiguousarray(local @ camera[:3,:3].T):
            distance = mj.mj_ray(model,data,origin,vector,None,True,-1,hit)
            if hit[0]>=0 and 0<=distance<.26:
                near.append((model.body(model.geom_bodyid[hit[0]]).name,distance))
        robot = [(body, dist) for body, dist in near if body.startswith(("left_", "right_"))]
        rows.append(dict(frame=frame, sampled_rays=len(local), near_robot_rays=len(robot),
                         near_links=dict(Counter(name for name, _ in robot)),
                         nearest_robot_m=min((float(dist) for name, dist in robot), default=None)))
    return dict(encoded_frames=count, first_missing_frame=count, total_frames=len(cameras),
                basis="Measured joints and registered camera. First collision-mesh hits within 0.26 m.", frames=rows)


def commanded(solution):
    spec = json.loads((solution/"task_spec.json").read_text())
    with np.load(solution/"controls.npz", allow_pickle=False) as recording:
        raw = np.vstack([np.concatenate([robot["initial"] for robot in spec["robots"]]), recording["controls"]])
    return raw[:, [*range(7), *range(9, 16), 7, 16]]


def mount_model(model, fit):
    for side, mount in zip(dual.SIDES, fit.get("mounts", [])):
        body = model.body(side+"_link0")
        body.pos[:] = mount[:3]
        body.quat[:] = Rotation.from_euler("z", mount[3]).as_quat(scalar_first=True)
    mj.mj_setConst(model, mj.MjData(model))


def near_arm_coverage(model, q, cameras, rays):
    data = mj.MjData(model)
    active = [model.joint(name).qposadr[0] for name in dual.JOINTS]
    passive = [model.joint(side+"_finger_joint2").qposadr[0] for side in dual.SIDES]
    sides = [model.body(body).name.partition("_")[0] for body in model.geom_bodyid]
    hit = np.zeros(1,dtype=np.int32)
    count = np.zeros((len(q), 2), dtype=int)
    for i,(row,camera) in enumerate(zip(q, cameras, strict=True)):
        data.qpos[active] = row
        data.qpos[passive] = row[-2:]
        mj.mj_kinematics(model, data)
        origin = np.ascontiguousarray(camera[:3,3])
        for direction in np.ascontiguousarray(rays @ camera[:3,:3].T):
            distance = mj.mj_ray(model,data,origin,direction,None,True,-1,hit)
            if hit[0] >= 0 and 0 <= distance < .12 and sides[hit[0]] in dual.SIDES:
                count[i, dual.SIDES.index(sides[hit[0]])] += 1
    return count / len(rays)


def clearance_trial(model, source, adjustment, folder, recipes):
    from .dual_posture import solve

    solution = folder/"solution"
    original = json.loads((solution/"control-fit.json").read_text())
    mount_model(model, original)
    q = commanded(solution)
    fit = dict(original)
    cache = {}
    for i,side in enumerate(dual.SIDES):
        if side in recipes:
            controls, report, _ = solve(model, source, adjustment, recipes[side], cache)
            q[:,i*7:i*7+7] = controls[:,i*7:i*7+7]
            fit[side] = report[side] | {"downward":recipes[side]["downward"]}
    with np.load(solution/"camera.npz", allow_pickle=False) as track:
        cameras = track["ego"]
    return q, fit, cameras


def propose_clearance(folder, source, assets, adjustment, evidence):
    """Search continuous arm paths after measuring an arm-sized occlusion in the recorded camera."""
    from r2s_newton.contract import digest
    from .dual_posture import preserves_arm_tracking, solve
    from .provider import save

    inputs = digest([assets, adjustment])
    record = folder/"camera-clearance-repair.json"
    if record.exists():
        return json.loads(record.read_text())["candidate_inputs"] == inputs
    if (folder.parent/f"round-{int(folder.name[6:])+1:02d}"/"solution/task_spec.json").is_file():
        return False
    if not any(r["near_robot_rays"] >= r["sampled_rays"]*.5 and any(
               name.startswith(("left_link", "right_link")) and count >= r["sampled_rays"]*.35
               for name,count in r["near_links"].items()) for r in evidence["frames"]):
        return False
    model = dual.clearance_model(folder.parent.parent/"kinematics/dual-franka/scene.xml", assets)
    original, fit, cameras = clearance_trial(model, source, adjustment, folder, {})
    rays = camera_rays(source, 7, 5)
    coverage = near_arm_coverage(model, original, cameras, rays)
    collisions = dual.pose_collisions(model, original)
    options, cache = {}, {}
    for i,side in enumerate(dual.SIDES):
        columns = slice(i*7, i*7+7)
        options[side] = [(None, original[:,columns], coverage[:,i])]
        if coverage[:,i].max() < .2:
            continue
        seed = fit[side].get("elbow_seed_rad", original[0,columns].tolist())
        # Explore the free wrist approach around the measured closing axis, with both finger orders.
        for angle in (-145, -115, -85, -55, -25, 0, 25, 55, 85, 115, 145, 180):
            for roll in (0, 180):
                recipe = dict(angle=angle, downward=0., roll=roll, seed=seed)
                q, candidate, _ = solve(model, source, adjustment, recipe, cache)
                if not preserves_arm_tracking(fit[side], candidate[side]):
                    continue
                trial = original.copy()
                trial[:,columns] = q[:,columns]
                counts = near_arm_coverage(model, trial, cameras, rays)[:,i]
                if counts.mean() < coverage[:,i].mean() and counts.max() <= coverage[:,i].max():
                    options[side].append((recipe, q[:,columns], counts))
        options[side][1:] = sorted(options[side][1:], key=lambda x: (x[2].max(),x[2].mean()))[:5]
    best = None
    old = coverage.sum(axis=1)
    for left in options["left"]:
        for right in options["right"]:
            recipe = {side:r[0] for side,r in zip(dual.SIDES,(left,right)) if r[0] is not None}
            if not recipe:
                continue
            q = np.column_stack((left[1],right[1],original[:,14:]))
            depths = dual.pose_collisions(model, q)
            if any(depths[g][m]>collisions[g][m]+.001 for g in collisions for m in ("peak_m","rms_m")):
                continue
            new = near_arm_coverage(model, q, cameras, rays).sum(axis=1)
            critical = evidence["first_missing_frame"]
            if (new.max() >= old.max() or new[critical] > old[critical]
                    or new.max() > max(.35,old.max()-.15) or new[critical] > max(.3,old[critical]-.15)):
                continue
            rank = (float(new.max()),float(new.mean()))
            if best is None or rank < best[0]:
                best = (rank, recipe, depths)
    if best is None:
        return False
    (peak,mean),recipe,depths = best
    save(record,dict(candidate_inputs=inputs,recipe=recipe,baseline_peak=float(old.max()),
                      selected_peak=peak,selected_mean=mean,first_missing_frame=evidence["first_missing_frame"],
                      baseline_collisions=collisions,selected_collisions=depths,frames=len(cameras)))
    return True


def preceding_clearance(candidate, assets, adjustment):
    from r2s_newton.contract import digest

    for folder in sorted(candidate.parent.glob("round-*"), reverse=True):
        if folder.name >= candidate.name:
            continue
        path = folder/"camera-clearance-repair.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if record["candidate_inputs"] == digest([assets, adjustment]):
                return folder, record
        if any((folder/name).is_file() for name in ("next-retarget.json", "trajectory-repair.json")):
            break
    return None
