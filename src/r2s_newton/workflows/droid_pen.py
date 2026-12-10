"""Reproject pen terminals from the current Newton replay into the three recorded views."""
import hashlib
import json

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .usd_assets import asset_bounds


def terminal_evidence(root, source, output, assets):
    marks = root / "diagnostics/pen-support/source-observations.json"
    if "green_pen" not in assets or not marks.is_file():
        return None
    original = json.loads(marks.read_text())
    raw = source["videos"]["wrist_left"].parent / "raw-calibration/MP4"
    for name, expected in original["video_sha256"].items():
        with (raw / name).open("rb") as video:
            if hashlib.file_digest(video, "sha256").hexdigest() != expected:
                raise ValueError("Pen annotations reference a different original DROID video")
    stage = Usd.Stage.Open(str((output / "assembly.usda").resolve()))
    cache = UsdGeom.XformCache()
    with np.load(output / "render_trajectory.npz", allow_pickle=False) as archive:
        paths = archive["body_paths"].tolist()
        trace = archive["positions_rotations_xyzw"]
    body = paths.index("/World/Assets/green_pen")
    flange = "/World/Franka/panda_link8"
    hand = paths.index(flange)
    pen = assets["green_pen"] | dict(position_m=[0,0,0], rotation_rad=[0,0,0])
    low, high = asset_bounds(pen)
    terminals = np.array([[0., 0., low[2]], [0., 0., high[2]]])
    dims = np.asarray([source["width"], source["height"]])
    annotated_dims = np.array([1280,720])
    views = dict(ext1="/World/exterior_1_left", ext2="/World/exterior_2_left", wrist=flange+"/wrist_left")

    def transform(path):
        return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T

    def pixels(frame, view):
        pose = trace[frame,body]
        xyz = Rotation.from_quat(pose[3:]).apply(terminals) + pose[:3]
        path = views[view]
        cam = UsdGeom.Camera(stage.GetPrimAtPath(path))
        world = transform(path)
        if view == "wrist":
            pose = trace[frame,hand]
            moving = np.eye(4)
            moving[:3,:3] = Rotation.from_quat(pose[3:]).as_matrix()
            moving[:3,3] = pose[:3]
            world = moving @ np.linalg.solve(transform(flange), world)
        xyz = (xyz-world[:3,3]) @ world[:3,:3] * [1,-1,-1]
        aperture = np.array([cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get()])
        offsets = np.array([-cam.GetHorizontalApertureOffsetAttr().Get(), cam.GetVerticalApertureOffsetAttr().Get()])
        if np.any(xyz[:,2] <= 0):
            return None
        return dims * (.5 + (xyz[:,:2]/xyz[:,2:] * cam.GetFocalLengthAttr().Get() + offsets) / aperture)

    def compare(frame, view, annotations, endpoint, partial):
        uv = pixels(frame, view)
        row = dict(frame=frame, view=view, terminal=endpoint)
        if uv is None:
            return row | dict(behind_camera=True)
        reference = np.asarray(annotations) / annotated_dims * dims
        row["terminal_error_px"] = round(float(np.linalg.norm(uv[endpoint]-reference[0])), 3)
        if partial:
            axis = uv[1]-uv[0]
            normal = np.array([-axis[1],axis[0]]) / max(np.linalg.norm(axis), 1.e-9)
            row["shaft_line_error_px"] = round(float(abs((reference[1]-uv[0]) @ normal)), 3)
        else:
            row["other_terminal_error_px"] = round(float(np.linalg.norm(uv[1-endpoint]-reference[1])), 3)
        return row

    rows = []
    for key, observations in original["shaft"].items():
        view, index = key.split("/")
        rows.append(compare(int(index), view, observations, 1, True))
    for index, observations in original["lifted_pen"].items():
        for view, points in observations.items():
            rows.append(compare(int(index), view, points, 0, view == "ext1"))
    return dict(body="green_pen", dimensions_wh=dims.tolist(), observations=rows,
                method="Original visible cap at rest, writing tip in transport, and visible shaft line or opposite tip. "
                       "A hidden terminal is only a line constraint. Errors are in replay pixels, indexed tip=0, cap=1.")
