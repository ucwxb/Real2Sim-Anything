"""EgoDex hand contacts registered against independent annotations in the real video."""
import json

import numpy as np


def stationary_placement(samples, dims, height):
    """Estimate horizontal shift on the fixed support and check untouched observations on later frames."""
    points = []
    scores = []
    for frame, center, rotation, intrinsic, real, simulated in samples:
        pixels = np.array([real,simulated])*dims
        rays = rotation @ np.linalg.solve(intrinsic, np.column_stack((pixels,np.ones(2))).T)
        if not np.isfinite(rays).all() or not np.isfinite(center).all() or np.any(rays[2] >= -.1) or center[2] <= height:
            return None
        xyz = (center[:,None] + rays*((height-center[2])/rays[2])).T
        if not points:
            if frame != 0:
                return None
            shift = xyz[0]-xyz[1]
            if not .003 <= np.linalg.norm(shift) <= .12:
                return None
        else:
            predicted = intrinsic @ rotation.T @ (xyz[1]+shift-center)
            if predicted[2] <= 0:
                return None
            errors = [np.linalg.norm(pixel-pixels[0])/np.linalg.norm(dims)
                      for pixel in [pixels[1], predicted[:2]/predicted[2]]]
            scores.append(dict(frame=frame,before=float(errors[0]),after=float(errors[1])))
        points.append(xyz)
    if len(scores) < 2:
        return None
    # A transported lid can improve in projection while ending far from its start.
    # Both the real target and the simulated target must stay near the initial silhouette.
    drift = np.linalg.norm(np.array(points)-points[0],axis=2).max(axis=0)
    gain = np.array([row["before"]-row["after"] for row in scores])
    if max(drift) > .05 or np.median(gain) < .005 or gain.min() < -.003:
        return None
    return dict(shift_xy_m=shift[:2].tolist(),support_plane_silhouette_height_m=float(height),
                heldout_diagonal_errors=scores,real_sim_max_drift_m=drift.tolist())


def register_start_positions(root, previous, source, assets, adjustment):
    from .dual_franka import source_registration
    from .motion import calibration
    from .usd_assets import asset_bounds, initial_support_overlaps
    folder = previous/"output/source"
    evidence = previous/"sim-observations.json"
    if not evidence.is_file() or not all((folder/f).is_file() for f in ("asset-specs.json","control-fit.json")):
        return {}
    def read(path):
        return json.loads(path.read_text())
    prior = read(folder/"asset-specs.json")
    fit = read(folder/"control-fit.json")
    motion = source["motion"]
    R,t = source_registration(motion,calibration(adjustment)[0])
    if not np.allclose(R,fit["registration_R"]) or not np.allclose(t,fit["registration_t_m"]):
        return {}
    rows = read(root/"source_checks.json")["checks"]
    seen = read(evidence)["rows"]
    dims = np.array([source["width"],source["height"]])
    groups = {}
    for row, rendered in zip(rows,seen,strict=True):
        frame, name = row["frame"],row["body"]
        if (frame,name) != (rendered["frame"],rendered["body"]):
            raise ValueError("EgoDex source and rendered observations are on different events")
        if row["hand"]!="none" or name not in assets or not assets[name]["dynamic"]:
            continue
        real = next((v["center"] for v in row["observations"] if v["view"]=="ego"),None)
        sim = rendered["views"].get("ego",{}).get("center")
        if real is None or sim is None:
            continue
        cam = motion["camera"][frame]
        intrinsic = motion["intrinsic"]
        groups.setdefault(name,{})[frame] = (frame,t+R@cam[:3,3],R@cam[:3,:3],
                                             intrinsic if intrinsic.ndim==2 else intrinsic[frame],real,sim)
    bounds = {name:asset_bounds(a) for name,a in assets.items() if a["dynamic"]}
    corrections = {}
    for name, group in groups.items():
        a,p = assets[name],prior.get(name,{})
        if any(a.get(k)!=p.get(k) for k in ("parts","rotation_rad","dynamic")) or a["position_m"][2]!=p["position_m"][2]:
            continue
        height = np.mean(bounds[name],axis=0)[2]
        result = stationary_placement([group[f] for f in sorted(group)],dims,height)
        if result:
            target = np.array(p["position_m"])+[*result["shift_xy_m"],0.]
            if .003 <= np.linalg.norm(target-a["position_m"]) <= .12:
                corrections[name] = dict(**result,old_xyz_m=a["position_m"],new_xyz_m=target.round(6).tolist())
    # The displacement must not insert a target into a support or another movable object.
    base = {(row["body"],row["support"]):row["overlap_m"] for row in initial_support_overlaps(assets)}
    while corrections:
        proposed = {n:(a|{"position_m":corrections[n]["new_xyz_m"]}) if n in corrections else a
                    for n,a in assets.items()}
        conflicts = set()
        for row in initial_support_overlaps(proposed):
            pair = row["body"],row["support"]
            if row["overlap_m"] > base.get(pair,0)+.001:
                conflicts.update(pair)
        moved = {n:np.asarray(box)+np.subtract(proposed[n]["position_m"],assets[n]["position_m"])
                 for n,box in bounds.items()}
        for name in corrections:
            for other in bounds.keys()-{name}:
                def overlap(boxes):
                    a,b=boxes[name],boxes[other]
                    return np.maximum(0,np.minimum(a[1],b[1])-np.maximum(a[0],b[0]))
                if overlap(moved).min() > overlap(bounds).min()+.001:
                    conflicts.update([name,other])
        discard = conflicts.intersection(corrections)
        if not discard:
            break
        for name in discard:
            del corrections[name]
    return corrections


def contact_landmarks(source, checks, fit_path):
    if not fit_path.is_file():
        return []
    fit=json.loads(fit_path.read_text())
    if "registration_R" not in fit or "registration_t_m" not in fit:
        return []
    rotation=np.asarray(fit["registration_R"])
    translation=np.asarray(fit["registration_t_m"])
    motion=source["motion"]
    extent=np.array([source["width"],source["height"]])
    diagonal=np.linalg.norm(extent)
    records=[]
    from .qualification import MAX_DIAGONAL_ERROR
    for row in checks:
        frame=row["frame"]
        camera=motion["camera"][frame]
        K=motion["intrinsic"] if motion["intrinsic"].ndim==2 else motion["intrinsic"][frame]
        for view in row["observations"]:
            hand=view["pinch_side"]
            if hand is None or view["pinch"] is None or row["hand"] not in ("both",hand):
                continue
            source_pinch=motion[hand][frame,:3,3]
            local=camera[:3,:3].T @ (source_pinch-camera[:3,3])
            if local[2]<=0:
                continue
            pixel=K@local
            error=np.linalg.norm(pixel[:2]/pixel[2]-extent*view["pinch"])/diagonal
            if not np.isfinite(error) or error>MAX_DIAGONAL_ERROR:
                continue
            records.append(dict(frame=frame,body=row["body"],hand=hand,
                                observed_pinch_stage_m=(rotation@source_pinch+translation).round(4).tolist(),
                                source_projection_error_diagonals=round(float(error),4)))
    return records


def native_pinch_tracking(source, fit_path, body_trace, contacts):
    """Compare measured human pinches with both simulated Panda pad centers on the video clock."""
    from scipy.spatial.transform import Rotation

    if not fit_path.is_file() or not body_trace.is_file():
        return {}
    fit = json.loads(fit_path.read_text())
    rotation = np.asarray(fit["registration_R"])
    translation = np.asarray(fit["registration_t_m"])
    result = {}
    with np.load(body_trace, allow_pickle=False) as trace:
        paths = trace["body_paths"].tolist()
        poses = trace["positions_rotations_xyzw"]
        if poses.shape != (source["frames"], len(paths), 7) or not np.isclose(trace["fps"], source["fps"]):
            raise ValueError("Native Panda poses must include the original frame zero and every source frame")
        for side in ("left", "right"):
            base = "/World/" + side.title() + "Franka/panda_"
            pads = []
            for finger in ("leftfinger", "rightfinger"):
                pose = poses[:, paths.index(base + finger)]
                # Panda finger origins are 58.4 mm from the hand; its pinch site is at 102.9 mm.
                pads.append(pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply([0, 0, .0445]))
            actual = (pads[0] + pads[1]) / 2
            target = source["motion"][side][:, :3, 3] @ rotation.T + translation
            delta = actual - target
            distance = np.linalg.norm(delta, axis=1)
            width = np.linalg.norm(pads[0] - pads[1], axis=1)
            result[side] = dict(p50_m=round(float(np.median(distance)), 5),
                                p95_m=round(float(np.percentile(distance, 95)), 5),
                                worst_frame=int(np.argmax(distance)),
                                peak_m=round(float(distance.max()), 5))
            for point in contacts:
                if point["hand"] == side:
                    frame = point["frame"]
                    point.update(native_minus_source_pinch_xyz_m=delta[frame].round(4).tolist(),
                                 native_pad_separation_m=round(float(width[frame]), 4),
                                 source_thumb_index_separation_m=round(float(np.ravel(source["motion"][side+"_width"])[frame]), 4))
    return result


def compare_to_native(contacts, assets, labels, poses, stride):
    """Distance from the source pinch to the nearest modelled solid at the same native instant."""
    from scipy.optimize import brentq
    from scipy.spatial.transform import Rotation

    for point in contacts:
        body,frame=point["body"],point["frame"]
        if body not in labels or frame==0:
            continue
        # Object poses start after the first physics step. They store the quaternion as wxyz.
        pose=poses[frame*stride-1,labels.index(body)]
        orientation=Rotation.from_quat(pose[[4,5,6,3]])
        pinch=orientation.inv().apply(np.asarray(point["observed_pinch_stage_m"])-pose[:3])
        closest=None
        for part in assets[body]["parts"]:
            rotation=Rotation.from_euler("XYZ",part["rotation_rad"])
            p=rotation.inv().apply(pinch-part["offset_m"])
            s=np.asarray(part["size"])
            kind=part["shape"]
            if kind=="box":
                target=np.clip(p,-s,s)
            elif kind=="ellipsoid":
                target=p
                if np.linalg.norm(p/s)>1.:
                    square=s**2
                    def residual(t):
                        return np.sum((s*p/(square+t))**2)-1.
                    t=brentq(residual,0.,np.linalg.norm(s*p))
                    target=square*p/(square+t)
            elif kind=="cylinder":
                target=p.copy()
                target[:2]*=min(1.,s[0]/max(np.linalg.norm(p[:2]),1e-15))
                target[2]=np.clip(p[2],-s[1],s[1])
            else:
                center=np.zeros(3)
                if kind=="capsule":
                    center[2]=np.clip(p[2],-s[1],s[1])
                target=center+(p-center)*min(1.,s[0]/max(np.linalg.norm(p-center),1e-15))
            diff=orientation.apply(rotation.apply(target-p))
            if closest is None or np.linalg.norm(diff)<np.linalg.norm(closest):
                closest=diff
        if closest is not None:
            point.update(distance_to_native_solid_m=round(float(np.linalg.norm(closest)),4),
                         pinch_to_native_solid_xyz_m=closest.round(4).tolist())
    return contacts
