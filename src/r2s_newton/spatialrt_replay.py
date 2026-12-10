"""Batch-render archived Newton poses and deforming particle states for Oracle or Astra camera inspection."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd

from .spatialrt_camera import SpatialRTCameras


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--geometry-only",
        action="store_true",
        help="Explicitly request the simplified preview without a static RGB-D bake",
    )
    mode.add_argument("--capsule", type=Path, help="Static RTX RGB-D probes from spatialrt_bake")
    p.add_argument("--visual-optics", type=Path, help="Apply the same reviewed material edits as an RTX comparison")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch size must be positive")
    evidence = args.evidence
    spec = json.loads((evidence / "source/task_spec.json").read_bytes())
    stage = Usd.Stage.Open(str(evidence / "assembly.usda"))
    with np.load(evidence / "render_trajectory.npz") as archive:
        poses = archive["positions_rotations_xyzw"]
        labels = archive["body_paths"].tolist()
    views = spec["cameras"]
    tracks = {}
    if camera_track := spec.get("evidence", {}).get("camera_trajectory"):
        with np.load(evidence / "source" / camera_track) as archive:
            tracks = {k: archive[k] for k in archive.files}
    update_particles = None
    particle_path = evidence / "scene-particle-trajectory.npz"
    declared = (evidence / "particle-scene.json").is_file()
    if declared != particle_path.is_file():
        raise ValueError("Particle evidence requires both its scene configuration and solver trajectory")
    if particle_path.is_file():
        from .scene_particles import render_particles

        config = json.loads((evidence / "particle-scene.json").read_bytes())
        update_particles = render_particles(
            stage, config, particle_path, len(poses), material_root=evidence / "source"
        )
        update_particles(0)
    batch_size = 1 if update_particles else args.batch_size
    if not args.geometry_only and not args.capsule:
        key = json.loads((evidence / "solver-metrics.json").read_bytes())["compiled_key"]
        cache = Path(
            os.environ.get("R2S_NEWTON_CACHE_DIR", Path(os.environ.get("R2S_NEWTON_WORK_DIR", Path.cwd())) / ".cache/newton")
        )
        args.capsule = cache / "spatialrt" / (key + ".npz")
        from .spatialrt_cache import capsule_issue
        issue = capsule_issue(args.capsule, key)
        if issue:
            p.error(f"{issue}. Run spatialrt_bake or explicitly select a diagnostic capsule.")
    probe_spacing = None
    if args.capsule:
        key = json.loads((evidence / "solver-metrics.json").read_bytes())["compiled_key"]
        with np.load(args.capsule) as baked:
            if "probe_spacing_m" in baked:
                probe_spacing = float(baked["probe_spacing_m"])
            if str(baked["compiled_key"]) != key or labels != baked["body_paths"].tolist():
                raise ValueError("Static capsule belongs to a different compiled scene")
    visual_receipt = evidence / "visual-replay.json"
    recorded_review = json.loads(visual_receipt.read_bytes()) if visual_receipt.is_file() else None
    edits = json.loads(args.visual_optics.read_bytes()) if args.visual_optics else None
    if recorded_review is not None:
        if edits is not None and edits != recorded_review["optical_edits"]:
            p.error("RTX and SpatialRT must use matching optical edits")
        if recorded_review["source_compiled_key"] != json.loads((evidence/"solver-metrics.json").read_bytes())["compiled_key"]:
            p.error("Optical comparison belongs to a different source scene")
        edits = recorded_review["optical_edits"]
    scale = recorded_review.get("render_scale", 1) if recorded_review else 1
    if type(scale) is not int or scale < 1:
        p.error("Invalid raster scale in the RTX render receipt")
    views = {name: (path, w * scale, h * scale) for name, (path, w, h) in views.items()}
    if edits:
        from .visual_optics import apply_reviewed_optics
        if args.capsule:
            with np.load(args.capsule) as baked:
                fixed = list(baked["fixed_paths"]) if "fixed_paths" in baked else []
            if any(not any(path.startswith(body+"/") for body in labels if body not in fixed) for path in edits):
                p.error("Changing baked geometry requires a new static capsule")
        apply_reviewed_optics(stage, edits)
    camera = SpatialRTCameras(stage, labels, views, batch_size, capsule=args.capsule)
    args.out.mkdir(parents=True, exist_ok=False)
    for name in views:
        (args.out / name).mkdir()
    camera_world = {name: [] for name in views}
    render_seconds = 0.0
    for start in range(0, len(poses), batch_size):
        end = min(start + batch_size, len(poses))
        overrides = {k: v[np.minimum(np.arange(start, end), len(v) - 1)] for k, v in tracks.items()}
        begin = time.perf_counter()
        if update_particles:
            update_particles(start)
        matrices = {}
        frames = camera.render(poses[start:end], overrides, camera_transforms=matrices)
        for name, track in matrices.items():
            camera_world[name].extend(track)
        render_seconds += time.perf_counter() - begin
        for name, batch in frames.items():
            for i, pixels in enumerate(batch, start):
                Image.fromarray(pixels).save(args.out / name / f"{i:06}.png")
    from .spatialrt_review import review

    stats = dict(
        rtx_comparison=review(evidence, args.out, views, len(poses), camera=camera, poses=poses, transforms=camera_world),
        backend="spatialrt-capsule" if args.capsule else "spatialrt-geometry-only",
        trajectory_sha256=hashlib.sha256((evidence / "render_trajectory.npz").read_bytes()).hexdigest(),
        compiled_key=json.loads((evidence / "solver-metrics.json").read_bytes())["compiled_key"],
        frames=len(poses),
        render_scale=scale,
        probe_spacing_m=probe_spacing,
        views=len(views),
        batch_size=batch_size,
        render_seconds=render_seconds,
        camera_images_per_second=len(poses) * len(views) / render_seconds,
    )
    if edits is not None:
        stats["optical_edits"] = edits
    (args.out / "render.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
