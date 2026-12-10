"""Bake a static RTX RGB/radial-depth cubemap capsule for a frozen Newton scene."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .spatialrt_cache import PROBE_SPACING_M

# Optical forward, image right and image up, in right-handed USD coordinates.
FACES = [
    ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (0, -1, 0), (-1, 0, 0)),
    ((0, 0, -1), (0, -1, 0), (1, 0, 0)),
]


def probe_positions(stage, evidence, spec, poses, labels, spacing_m=PROBE_SPACING_M):
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation

    cache = UsdGeom.XformCache()
    tracks = {}
    if track := spec.get("evidence", {}).get("camera_trajectory"):
        with np.load(evidence / "source" / track) as archive:
            tracks = dict(archive)
    positions = []
    for name, (path, *_) in spec["cameras"].items():
        prim = stage.GetPrimAtPath(path)
        world = lambda p: np.array(cache.GetLocalToWorldTransform(p)).T
        parent = prim.GetParent()
        mount = world(parent)
        node = parent
        while not node.IsPseudoRoot() and str(node.GetPath()) not in labels:
            node = node.GetParent()
        local = tracks.get(name, np.array([np.array(UsdGeom.Xformable(prim).GetLocalTransformation()).T]))
        if not node.IsPseudoRoot():
            body = poses[:, labels.index(str(node.GetPath()))]
            transforms = np.broadcast_to(np.eye(4), (len(body), 4, 4)).copy()
            transforms[:, :3, :3] = Rotation.from_quat(body[:, 3:]).as_matrix()
            transforms[:, :3, 3] = body[:, :3]
            mount = transforms @ np.linalg.inv(world(node)) @ mount
        transforms = mount @ local[np.minimum(np.arange(len(poses)), len(local) - 1)]
        for pos in transforms[:, :3, 3]:
            if not positions or np.min(np.linalg.norm(np.array(positions) - pos, axis=1)) > spacing_m:
                positions.append(pos.copy())
    return positions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument(
        "--probe-spacing-m",
        type=float,
        default=PROBE_SPACING_M,
        help="Minimum separation of sampled camera centres in metres",
    )
    args = p.parse_args()
    if not np.isfinite(args.probe_spacing_m) or args.probe_spacing_m <= 0:
        p.error("Probe spacing must be a finite positive length")
    if args.resolution < 16:
        p.error("Use a cubemap face width of at least 16 pixels")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "renderer": "RayTracedLighting",
            "limit_cpu_threads": 8,
            "extra_args": ["--portable-root", os.environ.get("R2S_KIT_CACHE", "/tmp/kit")],
        }
    )
    import omni.usd
    import omni.replicator.core as rep
    from scipy.spatial.transform import Rotation
    from pxr import Gf, UsdGeom

    ctx = omni.usd.get_context()
    e = args.evidence.resolve()
    spec = json.loads((e / "source/task_spec.json").read_bytes())
    if not ctx.open_stage(str(e / "assembly.usda")):
        raise RuntimeError("Could not open frozen scene")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    with np.load(e / "render_trajectory.npz") as ar:
        labels = ar["body_paths"].tolist()
        poses = ar["positions_rotations_xyzw"]
        probes = probe_positions(stage, e, spec, poses, labels, args.probe_spacing_m)
        # A kinematic fixture can contribute baked appearance only while it remains at its USD rest pose.
        fixed = []
        fixed_poses = []
        cache = UsdGeom.XformCache()
        for i, path in enumerate(labels):
            prim = stage.GetPrimAtPath(path)
            if not prim.GetAttribute("physics:kinematicEnabled").Get():
                continue
            world = np.array(cache.GetLocalToWorldTransform(prim)).T
            track = poses[:, i]
            rest = Rotation.from_matrix(world[:3, :3]).as_quat()
            if np.allclose(track[:, :3], world[:3, 3], atol=1e-5, rtol=0) and np.all(
                np.abs(track[:, 3:] @ rest) > 1 - 1e-6
            ):
                fixed.append(path)
                fixed_poses.append(track[0])

    for path in [p for p in labels if p not in fixed] + ["/World/SceneParticles"]:
        prim = stage.GetPrimAtPath(path)
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()
    side = args.resolution
    sensors = []
    for i, (fwd, right, up) in enumerate(FACES):
        cam = UsdGeom.Camera.Define(stage, f"/SpatialRTBake/Face{i}")
        cam.CreateHorizontalApertureAttr(20.0)
        cam.CreateVerticalApertureAttr(20.0)
        cam.CreateFocalLengthAttr(10.0)
        cam.CreateClippingRangeAttr((0.005, 500.0))
        op = cam.AddTransformOp()
        prod = rep.create.render_product(str(cam.GetPath()), (side, side))
        annotators = [rep.AnnotatorRegistry.get_annotator(key) for key in ("rgb", "distance_to_camera")]
        for a in annotators:
            a.attach(prod)
        rotation = np.eye(4)
        rotation[:3, :3] = [right, up, -np.array(fwd)]
        sensors.append((op, prod, annotators, rotation))
    rgb = []
    depth = []
    for index, pos in enumerate(probes):
        for op, _, _, m in sensors:
            m[3, :3] = pos
            op.Set(Gf.Matrix4d(m.tolist()))
        for _ in range(3):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=4, pause_timeline=False)
        colors = np.stack([np.asarray(a.get_data())[..., :3].copy() for _, _, (a, _), _ in sensors])
        depths = np.stack(
            [np.asarray(a.get_data()).reshape(side, side).copy() for _, _, (_, a), _ in sensors]
        )
        if (
            colors.shape != (6, side, side, 3)
            or not np.any(colors)
            or not np.any((depths > 0) & np.isfinite(depths))
        ):
            raise ValueError("Empty static probe")
        print(f"PROBE {index + 1}/{len(probes)}", flush=True)
        rgb.append(colors)
        depth.append(np.where(np.isfinite(depths) & (depths > 0), np.minimum(depths, 500.0), 500.0) * 100)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, suffix=".npz", delete=False) as pending:
        tmp = Path(pending.name)
    np.savez_compressed(
        tmp,
        probe_spacing_m=args.probe_spacing_m,
        probes_pos_m=probes,
        probes_rgb_u8=rgb,
        probes_rad_cm=depth,
        compiled_key=json.loads((e / "solver-metrics.json").read_bytes())["compiled_key"],
        body_paths=labels,
        fixed_paths=np.array(fixed, dtype=str),
        fixed_poses=np.asarray(fixed_poses).reshape(-1, 7),
    )
    tmp.replace(args.out)
    print(f"BAKED {len(probes)} static RGB-D probes", flush=True)
    app.close()


if __name__ == "__main__":
    main()
