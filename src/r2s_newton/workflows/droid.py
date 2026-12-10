"""DROID RLDS observations, Franka/Robotiq control and source-backed exterior camera fits."""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
import os
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from .scene import make_body
from .sources import sheet, video_info

ROBOT = Path(os.environ.get("R2S_DROID_MJCF", "assets/robots/droid/robot.xml")).expanduser()
JOINTS = [f"joint{i}" for i in range(1, 8)] + ["finger_joint"]
VIEWS = ("exterior_1_left", "exterior_2_left", "wrist_left")


def catalog(root):
    names = json.loads((root / "selection.json").read_text())
    if not names or len(set(names)) != len(names) or any(not n.startswith("droid_") or "/" in n for n in names):
        raise ValueError("Expected distinct DROID recording IDs")
    return [(n, "droid", n, None) for n in names]


def load(root, name):
    folder = root / name
    manifest = json.loads((folder / "source.json").read_text())
    videos = {v: folder / (v + ".mp4") for v in VIEWS}
    infos = [video_info(v) for v in videos.values()]
    n, fps, w, h = infos[0]
    if len(set(infos)) != 1 or n != manifest["frames"]:
        raise ValueError("DROID camera lengths, resolutions or rates disagree")
    trajectory = folder/"trajectory.npz"
    with trajectory.open("rb") as stream:
        trajectory_sha = hashlib.file_digest(stream,"sha256").hexdigest()
    if manifest.get("trajectory",{}).get("sha256",trajectory_sha)!=trajectory_sha:
        raise ValueError("Extracted DROID trajectory differs from its source manifest")
    with np.load(trajectory, allow_pickle=False) as t:
        q = t["observation.joint_position"]
        grip = t["observation.gripper_position"].reshape(-1, 1)
        # During a hold, gripper_position can echo the loaded encoder while
        # target_gripper_position retains the hardware command.
        command_key = next((key for key in ("action_dict.target_gripper_position",
                                            "action_dict.gripper_position") if key in t), None)
        command = t[command_key].reshape(-1) if command_key else None
        times = t["timestamp_s_nominal"]
    if q.shape != (n, 7) or grip.shape != (n, 1) or not all(np.isfinite(a).all() for a in [q, grip, times]):
        raise ValueError("Missing finite measured Franka joints or gripper positions")
    if command is not None and (command.shape!=(n,) or not np.isfinite(command).all()
                                or command.min() < -1e-6 or command.max()>1.000001):
        raise ValueError("Invalid recorded DROID gripper position commands")
    return dict(
        id=name,
        family="droid",
        instruction=manifest["instruction"],
        videos=videos,
        frames=n,
        fps=fps,
        width=w,
        height=h,
        motion=dict(targets=np.column_stack([q, grip]), times=times),
        gripper_action=command, gripper_action_key=command_key, trajectory_sha256=trajectory_sha,
        reference="DROID RLDS measured arm joints and gripper encoders, original gripper actions when available",
        gripper_mapping="Franka Panda and Robotiq 2F-85, normalized closure mapped to finger_joint",
    )


def targets(source, scale, *, response=None):
    from .droid_gripper import actuator_closure, driver_from_width, follower_angles, reference_model
    q = source["motion"]["targets"].copy()
    command = source.get("gripper_action")
    if command is None:
        if response is not None:
            raise ValueError("A calibrated gripper response requires the original action trace")
        q[:, -1],fit = driver_from_width(q[:, -1],scale)
        fit["gripper_control_source"] = "observation.gripper_position"
    else:
        # Row zero initializes the articulation. Subsequent rows are interval
        # setpoints: action[t] is applied from observation[t] to observation[t+1].
        effective=command[:-1]
        if response is not None:
            effective=actuator_closure(command,q[0,-1],source["fps"],response)[1:]
        q[1:,-1],fit = driver_from_width(effective,scale)
        q[0,-1] = driver_from_width(q[:1,-1],1.)[0][0]
        fit.update(gripper_control_source=source.get("gripper_action_key", "action_dict.gripper_position"),
                   initial_gripper_source="observation.gripper_position[0]",
                   interval_action="action[t] drives video frames t to t+1",
                   source_trajectory_sha256=source["trajectory_sha256"])
        if response is not None:
            fit["gripper_actuator_response"]=response
    return q, {"jaw_scale": scale, "gripper": "Robotiq 2F-85",
               "passive_initial":follower_angles(reference_model(),q[0,-1]), **fit}, None


def calibration_observations(root, source, ask, cached):
    frames = np.linspace(0, source["frames"] - 1, 24).astype(int)
    measurements = []
    for view in VIEWS[:2]:
        file = root / ("pinch_" + view + ".json")

        def validate(result):
            rows = result["points"]
            if not isinstance(rows, list) or len({r["frame"] for r in rows}) != len(rows):
                raise ValueError("Expected distinct labelled frames")
            for row in rows:
                xy = np.asarray(row["uv"], dtype=float)
                if (
                    row["frame"] not in frames
                    or xy.shape != (2,)
                    or not np.isfinite(xy).all()
                    or xy.min() < 0
                    or xy.max() > 1
                ):
                    raise ValueError("Use the printed frame and within-tile normalized xy")

        def generate(error):
            prompt = (
                "Only inspect this original DROID exterior camera. In each numbered tile locate "
                "the midpoint between the TWO pinching fingertip pads of the single Robotiq gripper. "
                "Return JSON {points:[{frame:printed integer,uv:[u,v]}]}. Coordinates are fractions "
                "of the width and height of ONE tile, origin top left. Measure all visible frames "
                "including approach and withdrawal. Omit occluded or uncertain points. " + error
            )
            return ask("oracle", prompt, {view: sheet(source["videos"][view], frames)})

        v = cached(file, generate, validate, attempts=3)
        measurements.extend(
            dict(frame=row["frame"], observations=[dict(view=view, pinch=row["uv"])]) for row in v["points"]
        )
    return {"checks": measurements}


def fit_cameras(robot, source, contract):
    model = mj.MjModel.from_xml_path(str(robot))
    data = mj.MjData(model)
    adr = [model.joint(j).qposadr[0] for j in JOINTS]
    q, _, _ = targets(source, 1.0)
    w, h = source["width"], source["height"]
    results = {}
    for view in VIEWS[:2]:
        observed = {}
        for row in contract["checks"]:
            for obs in row["observations"]:
                if obs["view"] == view and obs.get("pinch") is not None:
                    observed.setdefault(row["frame"], []).append(obs["pinch"])
        samples = sorted(observed)
        result = results[view] = dict(status="insufficient_landmarks", frames=samples)
        if len(samples) < 7:
            continue
        xyz = []
        for i in samples:
            data.qpos[adr] = q[i]
            mj.mj_forward(model, data)
            xyz.append(data.site("tcp").xpos.copy())
        xyz = np.array(xyz)
        uv = np.array([np.median(observed[i], axis=0) for i in samples]) * [w, h]
        # One held-out frame per four, fixed before fitting.
        train = np.arange(len(samples)) % 4 != 2
        fovy = 65.0
        f = h / (2 * np.tan(np.radians(fovy) / 2))
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        ok, r, t, inliers = cv2.solvePnPRansac(
            xyz[train],
            uv[train],
            K,
            None,
            flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=float(0.035 * np.hypot(w, h)),
        )
        if not ok or inliers is None or len(inliers) < 4:
            result["status"] = "fit_failed"
            continue

        # Fit the episode's focal length and pose on the training frames only.
        # The held-out landmarks remain untouched until scoring.
        def residual(params):
            intrinsic = K.copy()
            intrinsic[0, 0] = intrinsic[1, 1] = np.exp(params[-1])
            projected = cv2.projectPoints(xyz[train], params[:3], params[3:6], intrinsic, None)[0]
            return (projected.reshape(-1, 2) - uv[train]).ravel()

        fit = least_squares(
            residual,
            np.r_[r.ravel(), t.ravel(), np.log(f)],
            bounds=(np.r_[np.full(6, -np.inf), np.log(h * 0.35)], np.r_[np.full(6, np.inf), np.log(h * 2)]),
            loss="soft_l1",
            f_scale=0.012 * np.hypot(w, h),
        )
        r, t = fit.x[:3], fit.x[3:6].reshape(3, 1)
        K[0, 0] = K[1, 1] = np.exp(fit.x[-1])
        fovy = float(np.degrees(2 * np.arctan(h / (2 * K[1, 1]))))
        rot = cv2.Rodrigues(r)[0]
        pred = cv2.projectPoints(xyz, r, t, K, None)[0].reshape(-1, 2)
        errors = np.linalg.norm(pred - uv, axis=1) / np.hypot(w, h)
        if not np.isfinite(errors).all() or np.min((xyz @ rot.T + t.ravel())[:, 2]) <= 0:
            result["status"] = "invalid_projection"
            continue
        R = rot.T @ np.diag([1, -1, -1])
        result.update(
            status="fit" if max(errors[~train]) <= 0.06 else "heldout_residual",
            pos=(-rot.T @ t.ravel()).tolist(),
            quat=Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]].tolist(),
            fovy=fovy,
            heldout_frames=np.array(samples)[~train].tolist(),
            heldout_max_diagonal=float(max(errors[~train])),
        )
    return results



def source_view_obstructions(root, assets, landmarks, fits=None):
    from .asset_sightlines import blocked_source_rays
    if fits is None:
        fits=json.loads((root/"camera_fits.json").read_text())
    cameras={v:fits[v]["pos"] for v in VIEWS[:2] if fits[v].get("status")=="fit"}
    return blocked_source_rays(assets,landmarks,cameras)


def contact_camera_matrices(calibration, source, frame):
    """World-from-optical transforms on the recorded clock, including the moving flange."""
    matrices = {}
    for view, fit in calibration.get("cameras", {}).items():
        if fit.get("status") != "fit" or view not in VIEWS:
            continue
        world = np.eye(4)
        world[:3, :3] = Rotation.from_quat(np.asarray(fit["quat"])[[1,2,3,0]]).as_matrix() @ np.diag([1,-1,-1])
        world[:3, 3] = fit["pos"]
        if view == "wrist_left":
            if not calibration.get("checks", {}).get(view, {}).get("selected"):
                continue
            model = mj.MjModel.from_xml_path(str(ROBOT))
            data = mj.MjData(model)
            data.qpos[[model.joint(j).qposadr[0] for j in JOINTS[:7]]] = source["motion"]["targets"][frame,:7]
            mj.mj_kinematics(model,data)
            flange = np.eye(4)
            flange[:3,:3] = data.body("flange").xmat.reshape(3,3)
            flange[:3,3] = data.body("flange").xpos
            world = flange @ world
        focal = source["height"]/(2*np.tan(np.radians(fit["fovy"])/2))
        k = fit.get("K", [[focal,0,source["width"]/2],[0,focal,source["height"]/2],[0,0,1]])
        matrices[view] = np.asarray(k), world
    return matrices


def stereo_landmarks(root, source, checks, fits=None):
    """Triangulate annotated silhouettes from the two held-out-tested exterior cameras."""
    if fits is None:
        fits=json.loads((root/"camera_fits.json").read_text())
    views=VIEWS[:2]
    if any(fits.get(v,{}).get("status")!="fit" for v in views):
        return []
    dims=np.array([source["width"],source["height"]])
    diagonal=float(np.linalg.norm(dims))
    projections=[]
    for v in views:
        fit=fits[v]
        focal=dims[1]/(2*np.tan(np.radians(fit["fovy"])/2))
        intrinsic=np.asarray(fit.get("K",[[focal,0,dims[0]/2],[0,focal,dims[1]/2],[0,0,1]]))
        rotation=np.diag([1,-1,-1])@Rotation.from_quat(np.array(fit["quat"])[[1,2,3,0]]).as_matrix().T
        projections.append(intrinsic@np.column_stack([rotation,-rotation@fit["pos"]]))
    results=[]
    for row in checks:
        point={o["view"]:np.asarray(o["center"])*dims for o in row["observations"]}
        if not all(v in point for v in views):
            continue
        homogeneous=cv2.triangulatePoints(*projections,point[views[0]][:,None],point[views[1]][:,None]).ravel()
        if abs(homogeneous[3])<1e-9:
            continue
        xyz=homogeneous[:3]/homogeneous[3]
        predictions=[p@np.r_[xyz,1.] for p in projections]
        if any(uv[2]<=0 for uv in predictions):
            continue
        residual=max(np.linalg.norm(uv[:2]/uv[2]-point[v])/diagonal for v,uv in zip(views,predictions))
        rays=[xyz-np.asarray(fits[v]["pos"]) for v in views]
        angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(*rays)),np.dot(*rays)))
        if residual<=.035 and 10<=angle<=170:
            results.append(dict(frame=row["frame"],body=row["body"],silhouette_xyz_m=xyz.round(4).tolist(),
                                max_reprojection_diagonals=round(float(residual),4),ray_angle_deg=round(float(angle),1)))
    return results

def wrist_mount(root, source, checks):
    """Estimate a lateral wrist-camera offset from the original three views and measured arm."""
    rows = stereo_landmarks(root, source, checks)
    dims = np.array([source["width"],source["height"]])
    wrist = {(row["frame"],row["body"]): np.asarray(obs["center"])*dims
             for row in checks for obs in row["observations"]
             if obs["view"] == "wrist_left" and obs["center"] is not None}
    model = mj.MjModel.from_xml_path(str(ROBOT))
    data = mj.MjData(model)
    camera = model.camera("19824535").id
    focal = dims[1]/(2*np.tan(np.radians(model.cam_fovy[camera])/2))
    addresses = [model.joint(name).qposadr[0] for name in JOINTS[:7]]
    samples = {}
    for row in rows:
        frame = row["frame"]
        key = (frame,row["body"])
        if key not in wrist or key in samples:
            continue
        data.qpos[addresses] = source["motion"]["targets"][frame,:7]
        mj.mj_forward(model,data)
        world = np.asarray(row["silhouette_xyz_m"])
        point = (world-data.cam_xpos[camera]) @ data.cam_xmat[camera].reshape(3,3)*[1,-1,-1]
        if point[2] > .03:
            samples[key] = (point,wrist[key])
    report = dict(selected="nominal",candidate_xy_camera_cv_m=None,samples=len(samples),
                  validation="three disjoint frame folds and leave-one-object-out; fixed depth, rotation and focal length")
    frames = np.array([key[0] for key in samples])
    bodies = np.array([key[1] for key in samples])
    names,counts = np.unique(bodies,return_counts=True)
    distinct = np.unique(frames)
    if len(distinct)<6 or (counts>=3).sum()<2:
        return report
    xyz,pixels = map(np.array,zip(*samples.values()))
    def residual(shift):
        return (focal*(xyz[:,:2]-shift)/xyz[:,2:]+dims/2-pixels)/np.linalg.norm(dims)
    def solve(mask):
        return least_squares(lambda xy:np.r_[residual(xy)[mask].ravel(),xy],np.zeros(2),
                             bounds=(-.03,.03),loss="soft_l1",f_scale=.02).x
    original = np.linalg.norm(residual(np.zeros(2)),axis=1)
    held = np.empty_like(original)
    for fold in range(3):
        mask = np.isin(frames,distinct[fold::3])
        held[mask] = np.linalg.norm(residual(solve(~mask))[mask],axis=1)
    scores = {}
    for name in names[counts>=3]:
        mask = bodies==name
        errors = np.linalg.norm(residual(solve(~mask))[mask],axis=1)
        scores[str(name)] = dict(original=float(np.median(original[mask])),heldout=float(np.median(errors)))
    shift = solve(np.full(len(xyz),True))
    baseline = np.quantile(original,[.5,.9])
    candidate = np.quantile(held,[.5,.9])
    report.update(candidate_xy_camera_cv_m=shift.tolist(),original_p50_p90_diagonals=baseline.tolist(),
                  heldout_p50_p90_diagonals=candidate.tolist(),heldout_by_body=scores)
    if (np.linalg.norm(shift)<=.035 and np.all(baseline-candidate>[.005,.01])
            and all(s["heldout"]<s["original"] for s in scores.values())):
        report["selected"] = "measured lateral offset"
    return report


def build(robot, assets, out, cameras):
    out.mkdir(parents=True)
    tree = ET.parse(robot)
    root = tree.getroot()
    for mesh in root.findall("asset/mesh"):
        rel = Path(mesh.get("file"))
        src = (robot.parent / rel).resolve(strict=True)
        dest = out / src.relative_to(robot.parent.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    for i, a in enumerate(root.find("actuator")):
        joint = a.get("joint")
        a.set("name", joint + "__source_pd")
        if joint != "finger_joint":
            kp = (500, 500, 400, 100, 100, 80, 60)[i]
            kd = (25, 25, 20, 4, 4, 3, 3)[i]
            a.set("gainprm", str(kp))
            a.set("biasprm", f"0 {-kp} {-kd}")
            a.set("ctrllimited", "false")
    for cam, name in zip(
        [root.find(f".//camera[@name='{k}']") for k in ("23404442", "29838012", "19824535")], VIEWS
    ):
        cam.set("name", name)
        fit = cameras.get(name, {})
        if "pos" in fit:
            for field in ("pos", "quat"):
                cam.set(field, " ".join(map(str, fit[field])))
            cam.set("fovy", str(fit["fovy"]))
    for asset in assets:
        root.find("worldbody").append(make_body(asset))
    if not any(a["dynamic"] for a in assets):
        raise ValueError("DROID task needs a movable target")
    tree.write(out / "scene.xml", encoding="utf-8", xml_declaration=True)


def frame_zero_stereo(root, previous, source, *, real_fits=None, sim_solution=None):
    """Pair every fixed source annotation with the same frame and body in the native view."""
    measures=previous/"sim-observations.json"
    if not measures.is_file():
        return {}
    checks=json.loads((root/"source_checks.json").read_text())["checks"]
    real=[r for r in checks if r["frame"]==0]
    seen=[dict(frame=r["frame"],body=r["body"],observations=[
            dict(view=view,center=obs["center"]) for view,obs in r["views"].items() if obs.get("center") is not None])
          for r in json.loads(measures.read_text())["rows"] if r["frame"]==0]
    from .droid_camera_release import bound_cameras
    native=bound_cameras(root,sim_solution or previous/"solution")["cameras"]
    actual={r["body"]:r for r in stereo_landmarks(root,source,real,native if real_fits is None else real_fits)}
    simulated={r["body"]:r for r in stereo_landmarks(root,source,seen,native)}
    return {name:dict(real=actual[name],simulated=simulated[name]) for name in sorted(actual.keys() & simulated.keys())}


def register_start_positions(root, previous, source, assets):
    """Correct visible targets and their supports together, checking resulting geometry."""
    from .usd_assets import initial_support_overlaps
    from .droid_camera_release import bound_cameras
    paired = frame_zero_stereo(root, previous, source, real_fits=bound_cameras(root)["cameras"])
    if not paired:
        return {}
    last_specs=previous/"solution/asset-specs.json"
    if last_specs.is_file():
        last=json.loads(last_specs.read_text())
    elif previous.name=="round-01":
        last={p.stem:json.loads(p.read_text()) for p in (root/"assets").glob("*.json")}
    else:
        return {}
    repairs={}
    for name, pair in paired.items():
        spec,prior=assets[name],last[name]
        if spec["dynamic"]!=prior["dynamic"] or spec["rotation_rad"]!=prior["rotation_rad"]:
            continue
        def geometry(a):
            return [[p[k] for k in ("shape","size","offset_m","rotation_rad")] for p in a["parts"]]
        if geometry(prior)!=geometry(spec):
            continue
        a,s=pair["real"],pair["simulated"]
        if max(a["max_reprojection_diagonals"],s["max_reprojection_diagonals"])>.02:
            continue
        shift=np.subtract(a["silhouette_xyz_m"][:2],s["silhouette_xyz_m"][:2])
        target=np.array(prior["position_m"][:2])+shift
        remaining=target-spec["position_m"][:2]
        if .003<=np.linalg.norm(shift)<=.12 and .003<=np.linalg.norm(remaining)<=.12:
            repairs[name]=dict(real=a,simulated=s,old_xyz_m=spec["position_m"],
                               new_xyz_m=[*target.round(6).tolist(),spec["position_m"][2]])
    # Test the whole proposed layout. A matched silhouette can still place a ring
    # inside the tray edge. Preserve the model's candidate for the conflicting pair.
    prior_depth = {(x["body"],x["support"]): x["overlap_m"] for x in initial_support_overlaps(assets)}
    while repairs:
        proposed = {name:(a | {"position_m": repairs[name]["new_xyz_m"]}) if name in repairs else a
                    for name,a in assets.items()}
        conflicts = set()
        for row in initial_support_overlaps(proposed):
            key = row["body"], row["support"]
            if row["overlap_m"] > prior_depth.get(key, 0.) + .001:
                conflicts.update(key)
        discard = conflicts.intersection(repairs)
        if not discard:
            break
        for name in discard:
            del repairs[name]
    return repairs


def recorded_support(root):
    from .droid_camera_release import bound_cameras
    from r2s_newton.contract import digest

    path = root / "support-registration.json"
    if path.is_file():
        record = json.loads(path.read_text())
        if (record["source"] == digest(json.loads((root / "input.json").read_text()))
                and record["cameras"] == digest(bound_cameras(root))):
            return record
    return None


def apply_recorded_support(assets, record):
    """Bind the measured tabletop and objects resting on it as a single assembly."""
    if not record:
        return assets
    from .usd_assets import asset_bounds
    revised = dict(assets)
    for name, change in record["geometry"].items():
        asset = assets.get(name)
        if not asset or [p["shape"] for p in asset["parts"]] != change["shapes"]:
            return assets
        changes = change["pose"]
        pos = list(asset["position_m"])
        for i, value in enumerate(changes["position_m"]):
            if value is not None:
                pos[i] = value
        body = asset | changes | {"position_m": pos}
        if "parts" in change:
            body["parts"] = [part | dimensions for part, dimensions in
                             zip(asset["parts"], change["parts"], strict=True)]
        if "rest_on_z" in change:
            low, _ = asset_bounds(body)
            pos[2] = round(pos[2] + change["rest_on_z"] - low[2], 7)
        revised[name] = body
    return revised


def measured_assets(root, assets):
    """Apply registered geometry and any held-out, source-measured grasp feature."""
    from .droid_bowl import apply_measurement as bowl
    from .droid_tabletop import apply_measurement as table
    from .droid_camera_release import bound_cameras
    from .usd_assets import initial_support_overlaps
    from r2s_newton.contract import digest

    assets = apply_recorded_support(bowl(root, table(root, assets)), recorded_support(root))
    path = root / "grasp-placement.json"
    if not path.is_file():
        return assets
    record = json.loads(path.read_text())
    if (record["source"] != digest(json.loads((root / "input.json").read_text()))
            or record["cameras"] != digest(bound_cameras(root))):
        return assets
    asset = assets[record["body"]]
    part = next((p for p in asset["parts"] if p["shape"] == record["shape"]
                 and p["offset_m"] == record["local_feature_m"]), None)
    if part is None:
        return assets
    offset = Rotation.from_euler("XYZ", asset["rotation_rad"]).apply(part["offset_m"])
    if abs(asset["position_m"][2] + offset[2] - record["feature_z_m"]) > .004:
        return assets
    xy = np.asarray(record["feature_xy_m"]) - offset[:2]
    pos = [*xy.round(6).tolist(), asset["position_m"][2]]
    if pos == asset["position_m"]:
        return assets
    revised = assets | {asset["id"]: asset | {"position_m": pos}}
    baseline = {(s["body"], s["support"]): s["overlap_m"] for s in initial_support_overlaps(assets)}
    for s in initial_support_overlaps(revised):
        if s["overlap_m"] > baseline.get((s["body"], s["support"]), 0.) + .0001:
            raise ValueError("Measured grasp placement introduces support penetration")
    return revised
