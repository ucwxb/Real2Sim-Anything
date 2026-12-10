"""Select reproducible source episodes and read the recorded embodiment."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import h5py
import numpy as np

ARKIT_TO_ZUP = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
AGIBOT = {378: 686227, 414: 685520, 433: 753210, 446: 687682, 525: 767066}
EGODEX = (
    "basic_pick_place",
    "add_remove_lid",
    "insert_dump_blocks",
    "pick_place_food",
    "insert_remove_utensils",
)
ROBOT = "robots/g1/scene.xml"


def pinch_frames(wrist, thumb, index, knuckle):
    center = (thumb + index) / 2
    span = index - thumb
    widths = np.linalg.norm(span, axis=1)
    transforms = np.tile(np.eye(4), (len(wrist), 1, 1))
    for i, forward in enumerate(knuckle - wrist):
        length = np.linalg.norm(forward)
        if length < 1e-8:
            raise ValueError("Wrist and knuckle coincide")
        z = forward / length
        y = span[i] - z * np.dot(span[i], z)
        if np.linalg.norm(y) < 1e-4:
            prior = transforms[i-1, :3, 1] if i else np.eye(3)[np.argmin(abs(z))]
            y = prior - z * np.dot(prior, z)
            if np.linalg.norm(y) < 1e-8:
                prior = np.eye(3)[np.argmin(abs(z))]
                y = prior - z * np.dot(prior, z)
        y /= np.linalg.norm(y)
        transforms[i, :3, :3] = np.column_stack((np.cross(y, z), y, z))
        transforms[i, :3, 3] = center[i]
    return transforms, widths


def catalog():
    return [(f"agibot_{task}_{ep}", "agibot", task, ep) for task, ep in AGIBOT.items()] + [
        (f"egodex_{task}_1", "egodex", task, 1) for task in EGODEX
    ]


def video_info(path):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ]
    )
    (info,) = json.loads(probe)["streams"]
    return int(info["nb_frames"]), float(Fraction(info["avg_frame_rate"])), info["width"], info["height"]


def load(scene, real_root, ego_root, fetch):
    name, family, task, ep = scene
    if family == "agibot":
        matches = sorted(
            (real_root / "physics_asset_repairs").glob(
                f"**/packages/AGIBOT_AGIBOTWORLD_BETA_TASK_{task}/source"
            )
        )
        source = next(
            (
                p
                for p in matches
                if json.loads((p / "preparation_result.json").read_text())["reference_episode_id"] == str(ep)
            ),
            None,
        )
        if source is None:
            raise ValueError(f"Missing prepared AgiBot task {task}, episode {ep} under {real_root}")
        instruction = json.loads((source / "source_task_contract.json").read_text())["instruction"]
        videos = {key: source / (key + ".mp4") for key in ("head", "left_wrist", "right_wrist")}
        with h5py.File(source / "aux_state.h5") as h:
            waist = h["state/waist/position"][:]
            grip = h["action/effector/position"][:]
            q = np.column_stack(
                [h["state/joint/position"][:], waist[:, ::-1], h["state/head/position"][:], grip]
            )
            hardware = h["timestamp"][:]
            times = (hardware - hardware[0]) * 1e-9
        controls = dict(targets=q, times=times)
        metadata = {
            "reference": "measured joint positions and commanded gripper values",
            "gripper_mapping": "unit command mapped to G1 driver range; CAD hypothesis",
        }
    else:
        folder = ego_root / task
        stem = folder / f"{task}_{ep}"
        if not stem.with_suffix(".hdf5").is_file():
            raise FileNotFoundError(f"Supply the EgoDex video and pose recording at {stem}")
        videos = {"ego": stem.with_suffix(".mp4")}
        with h5py.File(stem.with_suffix(".hdf5")) as h:
            instruction = str(
                h.attrs.get("description") or h.attrs.get("llm_description") or task.replace("_", " ")
            )
            cam = h["transforms/camera"][:].copy()
            intrinsic = h["camera/intrinsic"][:]
            controls = {}
            for hand in ("left", "right"):
                points = [h["transforms/" + hand + joint][:, :3, 3] @ ARKIT_TO_ZUP.T
                          for joint in ("Hand", "ThumbTip", "IndexFingerTip", "IndexFingerKnuckle")]
                controls[hand], controls[hand + "_width"] = pinch_frames(*points)
        cam[:, :3] = ARKIT_TO_ZUP @ cam[:, :3]
        controls["camera"] = cam
        controls["intrinsic"] = intrinsic
        metadata = {
            "reference": "recorded pinch and wrist landmarks in a Z-up frame",
            "gripper_mapping": "G1 pinch-site IK and estimated jaw aperture mapping",
        }
    n, fps, width, height = video_info(next(iter(videos.values())))
    for video in videos.values():
        if video_info(video)[:2] != (n, fps):
            raise ValueError("Source video clocks differ")
    rows = len(controls["targets"] if family == "agibot" else controls["left"])
    if rows != n or n < 2 or not all(np.isfinite(v).all() for v in controls.values()):
        raise ValueError(f"{name}: source trajectory invalid or differs from {n} video frames")
    if family == "agibot" and (np.diff(controls["times"]) <= 0).any():
        raise ValueError("Nonmonotonic source timestamps")
    return dict(
        id=name,
        family=family,
        instruction=instruction,
        videos=videos,
        fps=fps,
        frames=n,
        width=width,
        height=height,
        motion=controls,
        **metadata,
    )


def read_video_frames(path, frames):
    """Read selected frames by decoded order, including streams with irregular timestamps."""
    requested = {int(frame) for frame in frames}
    if not requested:
        return {}
    if min(requested) < 0:
        raise ValueError(f"Negative frame index for {path}")
    images = {}
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for frame in range(max(requested) + 1):
            # Seeking by nominal frame can return another picture when packet timestamps vary.
            if not capture.grab():
                raise ValueError(f"Cannot decode {path} frame {frame}")
            if frame in requested:
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve {path} frame {frame}")
                images[frame] = image
    finally:
        capture.release()
    return images


def sheet(path, frames):
    frames = tuple(frames)
    if not frames:
        raise ValueError("Contact sheet needs at least one frame")
    decoded = read_video_frames(path, frames)
    first = next(iter(decoded.values()))
    width = 360
    height = round(width * first.shape[0] / first.shape[1])
    columns = (len(frames) + 2) // 3
    rows = (len(frames) + columns - 1) // columns
    grid = np.zeros((rows * height, columns * width, 3), dtype=first.dtype)
    for i, frame in enumerate(frames):
        row, col = divmod(i, columns)
        tile = grid[row*height:(row+1)*height, col*width:(col+1)*width]
        cv2.resize(decoded[int(frame)], (width, height), dst=tile)
        cv2.putText(tile, str(frame), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 240, 240), 2)
    ok, data = cv2.imencode(".jpg", grid)
    if not ok:
        raise ValueError("Cannot encode contact sheet")
    return data.tobytes()
