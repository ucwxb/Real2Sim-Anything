"""Locate authored static boxes between a native camera and a target in failed image checks."""
from collections import Counter

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .physics_modeling import kind

def box_entry(origin, targets, half_size):
    """Return the first intersection on each finite ray segment in the box's local frame."""
    direction = targets - origin
    parallel = abs(direction) < 1e-12
    outside = (parallel & (abs(origin) > half_size)).any(axis=1)
    lo = np.divide(-half_size-origin, direction, out=np.zeros_like(direction), where=~parallel)
    hi = np.divide(half_size-origin, direction, out=np.zeros_like(direction), where=~parallel)
    entry = np.maximum(np.where(parallel, -np.inf, np.minimum(lo,hi)).max(axis=1), 0)
    leave = np.where(parallel, np.inf, np.maximum(lo,hi)).min(axis=1)
    return np.where(~outside & (leave >= entry) & (entry < 1) & (leave > 0), entry, np.inf)


def static_boxes(assets):
    boxes = []
    for name, asset in assets.items():
        if asset["dynamic"] or asset.get("wrist_attachment"):
            continue
        parent = Rotation.from_euler("XYZ", asset["rotation_rad"])
        for index,part in enumerate(asset["parts"]):
            if part["shape"] == "box" and part.get("opacity", 1.) == 1:
                center = np.asarray(asset["position_m"]) + parent.apply(part["offset_m"])
                orientation = parent * Rotation.from_euler("XYZ", part["rotation_rad"])
                boxes.append((name, index, center, orientation.inv(), np.asarray(part["size"])))
    return boxes


def blocked_source_rays(assets, landmarks, cameras):
    """Find a box intercepting a calibrated line of sight to an observed stereo target."""
    boxes = static_boxes(assets)
    findings = []
    for row in landmarks:
        target = np.asarray(row["silhouette_xyz_m"])
        for view,origin in cameras.items():
            origin = np.asarray(origin)
            length = np.linalg.norm(target-origin)
            first = 1.
            hit = None
            for name,index,center,inverse,size in boxes:
                if name == row["body"]:
                    continue
                entry = box_entry(inverse.apply(origin-center),inverse.apply([target-center]),size)[0]
                if entry < first:
                    hit, first = (name,index), entry
            if hit:
                findings.append(dict(frame=row["frame"],body=row["body"],view=view,blocking_asset=hit[0],
                                     part=hit[1],entry_xyz_m=(origin+first*(target-origin)).round(4).tolist(),
                                     entry_to_observed_target_m=round(float((1-first)*length),4)))
    return findings


def blocked_part_centers(output, spec, assets, checks):
    """Trace only a missing target's part centers. A clear ray provides no visibility guarantee."""
    missing = [(row["frame"], row["body"], issue.split()[0]) for row in checks
               for issue in row["issues"] if issue.endswith(" center invisible")]
    if not missing:
        return []
    boxes = static_boxes(assets)
    stage = Usd.Stage.Open(str((output/"assembly.usda").resolve()))
    cache = UsdGeom.XformCache()
    report = []
    with np.load(output/"render_trajectory.npz",allow_pickle=False) as data:
        paths = data["body_paths"].tolist()
        poses = data["positions_rotations_xyzw"]
        mapping = {}
        if (output/"path_map.json").is_file():
            import json
            mapping = json.loads((output/"path_map.json").read_text())["original_to_newton"]
        camera_tracks = {}
        if track_file := spec["evidence"].get("camera_trajectory"):
            with np.load(output/"source"/track_file, allow_pickle=False) as tracks:
                camera_tracks = {name: values[:,:3,3] for name,values in tracks.items()}
        for view,(path,_,_) in spec["cameras"].items():
            if view in camera_tracks:
                continue
            camera = stage.GetPrimAtPath(path)
            parent = camera.GetParent()
            while parent and str(parent.GetPath()) not in paths:
                parent = parent.GetParent()
            world = np.array(cache.GetLocalToWorldTransform(camera)).T
            if parent:
                local = np.linalg.solve(np.array(cache.GetLocalToWorldTransform(parent)).T,world)[:3,3]
                states = poses[:,paths.index(str(parent.GetPath()))]
                camera_tracks[view] = states[:,:3]+Rotation.from_quat(states[:,3:]).apply(local)
            else:
                camera_tracks[view] = np.broadcast_to(world[:3,3],(len(poses),3))
        for frame,name,view in missing:
            asset = assets[name]
            wearable=asset.get("wrist_attachment")
            root = wearable["parent"] if wearable else spec["objects"].get(name, "/World/Assets/"+name)
            root = mapping.get(root, root)
            if asset["dynamic"] and root not in paths:
                continue
            center = np.asarray(asset["position_m"])
            orientation = Rotation.from_euler("XYZ",asset["rotation_rad"])
            if root in paths:
                pose = poses[frame,paths.index(root)]
                center,orientation = pose[:3],Rotation.from_quat(pose[3:])
                if wearable:
                    center=center+orientation.apply(wearable["local_xyz_m"])
                    orientation=orientation*Rotation.from_euler("XYZ",wearable["local_rotation_rad"])
            parts = asset["parts"]
            if kind(asset) == "hinge":
                parts = [parts[i] for i in asset["physics"]["moving_parts"]]
            offsets = np.unique([part["offset_m"] for part in parts],axis=0)
            targets = center + orientation.apply(offsets)
            origin = camera_tracks[view][frame]
            distances = np.full(len(targets),np.inf)
            hits = np.full(len(targets),"",dtype=object)
            for blocker,_,box_center,inverse,half_size in boxes:
                if blocker == name:
                    continue
                t = box_entry(inverse.apply(origin-box_center), inverse.apply(targets-box_center), half_size)
                closer = t < distances
                distances[closer] = t[closer]
                hits[closer] = blocker
            if any(hits):
                report.append(dict(frame=frame,body=name,view=view,part_centers=len(targets),
                                   first_static_box_hits=dict(Counter(h for h in hits if h)),
                                   camera_inside=sorted(set(hits[distances==0]))))
    return report
