"""Compare diagnostic replay frames with the corresponding sealed RTX camera frames."""
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .render import ffmpeg_executable


def errors(reference, candidate):
    diff = np.abs(reference.astype(np.int16) - candidate).mean(axis=2)
    gray = reference.astype(np.float32).mean(axis=2)
    edge = np.maximum(np.abs(np.diff(gray, append=gray[:, -1:], axis=1)),
                      np.abs(np.diff(gray, append=gray[-1:], axis=0))) >= 12
    tiles = [tile.mean() for row in np.array_split(diff, min(6, len(diff)))
             for tile in np.array_split(row, min(8, diff.shape[1]), axis=1)]
    return dict(mean_rgb=float(diff.mean()), edge_rgb=float(diff[edge].mean()) if edge.any() else None,
                worst_tile_rgb=float(max(tiles)))


def translucent_regions(geometry, poses, camera_world, intrinsics, size):
    """Projected convex hulls include occluded pixels, so these are diagnostic regions."""
    regions = {}
    fx, fy, cx, cy = intrinsics
    camera_inverse = np.linalg.inv(camera_world)
    for path, (link, vertices) in geometry.items():
        world = vertices
        if link < len(poses):
            pose = poses[link]
            world = Rotation.from_quat(pose[3:]).apply(vertices) + pose[:3]
        xyz = world @ camera_inverse[:3, :3].T + camera_inverse[:3, 3]
        xyz = xyz[xyz[:, 2] < -0.012]
        if len(xyz) < 3:
            continue
        xy = np.column_stack((cx - fx * xyz[:, 0] / xyz[:, 2], cy + fy * xyz[:, 1] / xyz[:, 2]))
        try:
            hull = xy[ConvexHull(xy).vertices]
        except QhullError:
            continue
        mask = Image.new("1", size)
        ImageDraw.Draw(mask).polygon([tuple(point) for point in hull], fill=1)
        if mask.getbbox():
            regions[path] = np.asarray(mask)
    return regions


def review(evidence, output, views, frames, *, camera, poses, transforms):
    indices = np.unique(np.linspace(0, frames - 1, min(12, frames), dtype=int))
    result = {}
    for name, (_, w, h) in views.items():
        source = evidence / (name + ".mp4")
        if not source.exists():
            result[name] = {"status": "missing_rtx_reference"}
            continue
        select = "+".join(f"eq(n\\,{i})" for i in indices)
        raw = subprocess.check_output([ffmpeg_executable(), "-v", "error", "-threads", "1", "-i", str(source),
                                       "-vf", f"select={select}", "-fps_mode", "passthrough", "-f", "rawvideo", "-threads", "1",
                                       "-pix_fmt", "rgb24", "-"])
        images = np.frombuffer(raw, np.uint8).reshape(len(indices), h, w, 3)
        samples = []
        for index, ref in zip(indices, images, strict=True):
            with Image.open(output / name / f"{index:06}.png") as image:
                pixels = np.asarray(image)
                regions = translucent_regions(camera.translucent_geometry, poses[index], transforms[name][index],
                                              camera.intrinsics[name], (w, h))
                diff = np.abs(ref.astype(np.int16) - pixels).mean(axis=2)
                materials = {path: dict(pixels=int(mask.sum()), mean_rgb=float(diff[mask].mean()))
                             for path, mask in regions.items()}
                samples.append(dict(frame=int(index), **errors(ref, pixels), translucent_regions=materials))
        result[name] = dict(status="measured", samples=samples)
    return result
