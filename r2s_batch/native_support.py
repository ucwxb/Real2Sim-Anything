"""Measure support geometry and solver contacts for the same source frame."""
from itertools import combinations
import json
import numpy as np
from scipy.spatial.transform import Rotation

from .physics_modeling import kind as physics_kind
from .usd_assets import lowest_point


def support_faces(asset):
    root = Rotation.from_euler("XYZ", asset["rotation_rad"])
    faces = []
    for p in asset["parts"]:
        rotation = root * Rotation.from_euler("XYZ", p["rotation_rad"])
        if p["shape"] not in ("box","cylinder") or rotation.as_matrix()[2,2] < .99999:
            continue
        size = np.asarray(p["size"])
        if size[-1] > min(size[:-1]):
            continue
        center = asset["position_m"] + root.apply(p["offset_m"])
        faces.append((p["shape"], size, rotation, center))
    return faces


def surface_gap(asset, pose, faces):
    root = Rotation.from_quat(pose[3:], scalar_first=True)
    gap = np.inf
    parts = asset["parts"]
    if physics_kind(asset) == "hinge":
        parts = [parts[i] for i in asset["physics"]["moving_parts"]]
    for p in parts:
        center = pose[:3] + root.apply(p["offset_m"])
        rotation = root * Rotation.from_euler("XYZ",p["rotation_rad"])
        low = center + rotation.apply(lowest_point(p["shape"],p["size"],rotation.inv().apply([0.,0.,1.])))
        for kind, size, axes, origin in faces:
            if center[2] < origin[2]:
                continue
            xyz = axes.inv().apply(low-origin)
            inside = np.linalg.norm(xyz[:2]) <= size[0] if kind=="cylinder" else np.all(np.abs(xyz[:2]) <= size[:2])
            if inside:
                gap = min(gap,xyz[2]-size[-1])
    return round(float(gap),6) if np.isfinite(gap) else None


def event_supports(output, assets, checks, spec, trace):
    return event_evidence(output, assets, checks, spec, trace)[0]


def event_evidence(output, assets, checks, spec, trace):
    groups = {}
    for row in checks:
        groups.setdefault(row["frame"],set()).add(row["body"])
    names = trace["object_names"].tolist()
    poses = trace["object_poses"]
    initial = {}
    rendered = output/"render_trajectory.npz"
    if 0 in groups and spec.get("render_initial") and rendered.is_file():
        with np.load(rendered,allow_pickle=False) as track:
            paths = track["body_paths"].tolist()
            first = track["positions_rotations_xyzw"][0]
        path_map = output/"path_map.json"
        mapping = json.loads(path_map.read_text())["original_to_newton"] if path_map.is_file() else {}
        for body, original in spec["objects"].items():
            path = mapping.get(original,original)
            if path in paths:
                initial[body] = first[paths.index(path)][[0,1,2,6,3,4,5]]
    faces = {n:support_faces(a) for n,a in assets.items() if not a["dynamic"] and not a.get("wrist_attachment")}
    archive = output/"asset-contacts.npz"
    pairs, pair_names = None, {}
    if archive.is_file():
        with np.load(archive,allow_pickle=False) as recorded:
            pairs = dict(recorded)
        pair_names = {name: index for index, name in enumerate(pairs["names"].tolist())
                      if pairs["geom_count"][index] > 0}

    def pair_at_frame(body, other, step):
        if body not in pair_names or other not in pair_names:
            return {}
        a, b = sorted((pair_names[body], pair_names[other]))
        hz = int(pairs["substeps_per_second"])
        event = round(step * hz / spec["physics_hz"]) - 1
        selected = ((pairs["pair"] == a * len(pairs["names"]) + b)
                    & (np.abs(pairs["substep"] - event) <= round(.15 * hz)))
        steps = pairs["substep"][selected]
        gaps = pairs["min_signed_distance_m"][selected]
        exact = gaps[steps == event]
        touching = steps[gaps <= 0]
        nearest = round(float((touching[np.argmin(abs(touching - event))] - event) / hz), 6) if len(touching) else None
        return dict(solver_pair_at_frame_m=float(exact[0]) if len(exact) else None,
                    nearest_nonpositive_solver_gap_dt_s=nearest)

    supports, dynamic_contacts = [], []
    dynamic = {name for name, asset in assets.items() if asset["dynamic"]}
    for frame, bodies in groups.items():
        step = frame*spec["control_stride"]
        for body in sorted(bodies.intersection(names)):
            for support in sorted(bodies.intersection(faces)):
                if not faces[support]:
                    continue
                row = dict(frame=frame, body=body, support=support)
                pose = poses[step-1,names.index(body)] if step else initial.get(body)
                if pose is not None:
                    gap = surface_gap(assets[body],pose,faces[support])
                    if gap is not None:
                        row["lowest_point_to_supported_face_m"] = gap
                row.update(pair_at_frame(body, support, step))
                if "lowest_point_to_supported_face_m" in row or "solver_pair_at_frame_m" in row:
                    supports.append(row)
        for body, other in combinations(sorted(bodies.intersection(dynamic)), 2):
            contact = pair_at_frame(body, other, step)
            if contact:
                dynamic_contacts.append(dict(frame=frame, bodies=[body, other], **contact))
    return supports, dynamic_contacts
