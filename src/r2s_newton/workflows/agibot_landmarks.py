"""Metric diagnostics from independently annotated centres in the source pinhole videos."""
import itertools
import json

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def held_assembly(root):
    """Read a source-bound frame-zero measurement of a load already in the hands."""
    from r2s_newton.contract import digest
    path = root / "held-assembly.json"
    if path.is_file():
        record = json.loads(path.read_text())
        if record["source"] == digest(json.loads((root / "input.json").read_text())):
            return record
    return None


def solid_geometry(asset):
    from r2s_newton.contract import digest
    return digest([[part[k] for k in ("shape", "size", "offset_m", "rotation_rad")]
                   for part in asset["parts"]])


def register_load(assets, record):
    if not record:
        return assets
    revised = dict(assets)
    for name, change in record["load"].items():
        asset = assets.get(name)
        if not asset or solid_geometry(asset) not in change["compatible_geometry"]:
            return assets
        parts = [part | dimensions for part, dimensions in
                 zip(asset["parts"], change["dimensions"], strict=True)]
        revised[name] = asset | change["pose"] | {"parts": parts}
    return revised


def load_bound(root, solution):
    from r2s_newton.contract import digest
    record = held_assembly(root)
    if not record:
        return True
    report = solution / "camera-mounts.json"
    authored = solution / "asset-specs.json"
    if not report.is_file() or not authored.is_file():
        return False
    camera = json.loads(report.read_text())["head"]
    assets = json.loads(authored.read_text())
    if camera.get("held_assembly") != digest(record):
        return False
    # Later rounds may correct load geometry again from new native evidence.
    if solution.parent.name.startswith("round-") and int(solution.parent.name[6:]) > record["round"]:
        return True
    return all(n in assets and solid_geometry(assets[n]) == item["compatible_geometry"][-1]
                    and all(assets[n][k] == value for k, value in item["pose"].items())
                    for n, item in record["load"].items())


def register_head(mounts, record):
    from r2s_newton.contract import digest
    if not record:
        return
    fit = record["head"]
    head = mounts["head"]
    if not np.allclose(head["selected_link_from_usd_camera"], fit["base"], atol=1e-8, rtol=0):
        return
    splits = fit["source_pinch_errors_diagonals"]
    if not all(splits[split]["frames"] >= 2 and
               splits[split]["refined_p90"] < min(.06, splits[split]["vendor_p90"])
               for split in ("train", "heldout")):
        return
    head.update(selected="source-fitted mount", selected_link_from_usd_camera=fit["result"],
                held_assembly=digest(record), source_pinch_errors_diagonals=splits)


def triangulate(cameras, points, dimensions):
    """Require every available view to agree and at least one well-conditioned baseline."""
    if len(points) < 2:
        return None
    projections, origins, rays, system = [], [], [], []
    for view, normalized in points.items():
        intrinsic, camera_to_world = cameras[view]
        pixel = np.asarray(normalized, dtype=float) * dimensions
        rotation = camera_to_world[:3, :3]
        origin = camera_to_world[:3, 3]
        direction = rotation @ np.linalg.solve(intrinsic, np.r_[pixel, 1.])
        ray = direction / np.linalg.norm(direction)
        projection = intrinsic @ np.column_stack((rotation.T, -rotation.T @ origin))
        projections.append((pixel, projection))
        origins.append(origin)
        rays.append(ray)
        system.append(np.eye(3) - np.outer(ray, ray))
    angles = [np.degrees(np.arccos(np.clip(np.dot(a, b), -1., 1.)))
              for a, b in itertools.combinations(rays, 2)]
    usable = [angle for angle in angles if 10 <= angle <= 170]
    if not usable:
        return None
    xyz = np.linalg.solve(np.sum(system, axis=0),
                          sum(plane @ origin for plane, origin in zip(system, origins)))
    residuals = []
    for pixel, projection in projections:
        image = projection @ np.r_[xyz, 1.]
        if image[2] <= 0:
            return None
        residuals.append(np.linalg.norm(image[:2] / image[2] - pixel) / np.linalg.norm(dimensions))
    worst = max(residuals)
    if not np.isfinite(worst) or worst > .02:
        return None
    return dict(silhouette_xyz_m=xyz.round(4).tolist(), views=list(points),
                max_reprojection_diagonals=round(float(worst), 4),
                ray_angle_deg=round(float(min(usable, key=lambda v: abs(v-90))), 1))


def register_left_base(source, output):
    # In the pinned CAD the left base_link is the source left end frame.
    # The right side uses a different TCP and cannot be substituted.
    poses = output / "render_trajectory.npz"
    if not poses.is_file():
        poses = output / "partial-initial-bodies.npz"
    if not poses.is_file():
        return None
    with np.load(poses, allow_pickle=False) as trace:
        index = trace["body_paths"].tolist().index("/World/G1/gripper_l_base_link")
        native = trace["positions_rotations_xyzw"][0, index]
    with h5py.File(source["videos"]["head"].parent / "aux_state.h5") as recording:
        xyz = recording["state/end/position"][0, 0]
        quat = recording["state/end/orientation"][0, 0]
    rotation = Rotation.from_quat(native[3:]) * Rotation.from_quat(quat).inv()
    offset = native[:3] - rotation.apply(xyz)
    # The survey MJCF's base is at z=-0.30 m and the native base is at zero.
    # Guard against a moved initial pose or a different robot/model convention.
    if np.linalg.norm(offset - [0., 0., .30]) > .002 or np.degrees(rotation.magnitude()) > .5:
        return None
    return rotation, offset


def source_landmarks(source, checks, output=None, *, mounts=None):
    """Use same source frame and original camera poses, never accept a candidate from this fit."""
    dimensions = np.array([source["width"], source["height"]])
    directory = source["videos"]["head"].parent
    if mounts is None and output is not None:
        mounts = next((p for p in (output/"source/camera-mounts.json",output.parent/"solution/camera-mounts.json")
                       if p.is_file()),None)
    selected_poses = None
    if mounts is not None:
        from .agibot_camera import validated_source_poses
        selected_poses = validated_source_poses(source,checks,json.loads(mounts.read_text()))
    cameras = {}
    for view in (source["videos"] if selected_poses is None else selected_poses):
        with np.load(directory / (view + ".calibration.npz"), allow_pickle=False) as data:
            cameras[view] = data["virtual_pinhole_K"], (data["source_raw_extrinsic"] if selected_poses is None else selected_poses[view])
    results = []
    for row in checks:
        views = {o["view"]: o["center"] for o in row["observations"] if o.get("center") is not None and o["view"] in cameras}
        at_frame = {view: (cameras[view][0], cameras[view][1][row["frame"]]) for view in views}
        result = triangulate(at_frame, views, dimensions)
        if result:
            results.append(dict(frame=row["frame"], body=row["body"], **result))
    registration = register_left_base(source, output) if output is not None else None
    transform = None
    if registration is not None:
        rotation, offset = registration
        transform = dict(offset_m=offset.round(5).tolist(), rotation_xyzw=rotation.as_quat().tolist(),
                         basis="frame-zero recorded left end pose to native left gripper base pose")
        for item in results:
            item["estimated_stage_xyz_m"] = (rotation.apply(item["silhouette_xyz_m"]) + offset).round(4).tolist()
    return dict(frame="source robot world in metres", source_to_stage=transform,
                camera_basis="recorded packet only" if selected_poses is None else "source FK with image-checked mounts",
                camera_views=list(cameras),
                interpretation="Visible silhouette centres, not body origins. A stage estimate is available only with a measured frame-zero registration. Cross-camera timing and partial occlusion remain uncertain. Use as repair evidence only.",
                landmarks=results)
