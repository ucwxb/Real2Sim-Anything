"""Publish only independently accepted USD/Newton deliveries to the dev gallery."""
import argparse
import collections
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation

from . import gallery
from .native_batch import catalog, droid, INPUTS, REAL, load


def read(path):
    return json.loads(path.read_text())


def check_evidence(tests, expected_events, frozen, physical_assets=()):
    if read(tests / "source_checks.json") != frozen:
        raise ValueError("Delivery source checks differ from the recorded source annotations")
    targets = [(r["frame"], r["body"]) for r in frozen["checks"]]
    for prefix in ("", "independent-"):
        audit = read(tests / (prefix + "event-audit.json"))
        events = read(tests / (prefix + "comparison.json"))["events"]
        rows = audit["checks"]
        if (not targets or [(r["frame"], r["body"]) for r in rows] != targets
                or audit["global_issues"] or any(r["issues"] for r in rows)
                or not events or [e["event"] for e in events] != expected_events
                or any(e["verdict"] != "match" for e in events)):
            raise ValueError("Event evidence did not pass both native runs")
        for name in physical_assets:
            measured = audit.get("mechanisms", {}).get(name, {}).get("checks", [])
            source_rows = sorted((r for r in frozen.get("physical", []) if r["body"] == name),
                                 key=lambda row: row["frame"])
            if ({r["role"] for r in source_rows} != {"fit", "holdout"} or len(source_rows) != len(measured)
                    or not all(m.get("passed") is True and all(m.get(k) == v for k, v in r.items())
                               for m, r in zip(measured, source_rows))):
                raise ValueError(f"{name}: missing passing source physics measurements in both native runs")


def qualified(root):
    delivery = root / "delivery"
    manifest = read(delivery / "manifest.json")
    status = read(root / "rollout-status.json")
    if (status.get("status") != "accepted" or status["round"] != manifest["rounds"]
            or manifest["scene_id"] != root.name or manifest["backend"] != "newton"
            or manifest["renderer"] != "Isaac Sim RTX" or manifest["status"] != "accepted"
            or manifest["independent_replay"] is not True):
        raise ValueError("Delivery is missing independent native acceptance")
    if (root/"hardware-cameras.json").is_file():
        from .droid_camera_release import bound_cameras
        if bound_cameras(root,delivery/"solution")!=bound_cameras(root):
            raise ValueError("Delivery predates the verified recording-specific camera calibration")
    from .droid_opening import bound as opening_bound
    if not opening_bound(root,delivery/"solution"):
        raise ValueError("Delivery predates the hardware-validated gripper release response")
    if root.name.startswith("agibot_"):
        from .agibot_camera import untested_wrist_mount
        if untested_wrist_mount(read(delivery/"solution/camera-mounts.json")):
            raise ValueError("Delivery predates the wrist camera housing visibility check")
    if root.name.startswith("droid_"):
        assets=read(delivery/"solution/asset-specs.json")
        if droid.measured_assets(root,assets)!=assets:
            raise ValueError("Delivery predates the recorded asset geometry or grasp placement")
    from .egodex_wearable import bound
    if not bound(root,delivery/"solution"):
        raise ValueError("Delivery predates the recorded wrist accessory binding")
    entrypoint = delivery / manifest["scene"]
    stage = Usd.Stage.Open(str(entrypoint.resolve()))
    if (not stage or stage.GetCompositionErrors() or not stage.GetDefaultPrim()
            or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z"):
        raise ValueError("Published USD entry point must preserve the simulated stage coordinates")
    expected = read(root / "plan.json")["events"]
    from .physics_modeling import kind
    assets = read(delivery / "solution/asset-specs.json")
    check_evidence(delivery / "tests", expected, read(root / "source_checks.json"),
                   [name for name, asset in assets.items() if kind(asset) != "rigid"])
    return manifest


def mesh_for(prim):
    kind = prim.GetTypeName()
    def attr(name):
        return prim.GetAttribute(name).Get()
    if kind == "Mesh":
        counts = np.array(attr("faceVertexCounts"))
        indices = np.array(attr("faceVertexIndices"))
        if np.all(counts == 3):
            faces = indices.reshape(-1, 3)
        else:
            faces = [(face[0], face[i], face[i + 1])
                     for face in np.split(indices, counts.cumsum()[:-1])
                     for i in range(1, len(face) - 1)]
        mesh = trimesh.Trimesh(vertices=np.array(attr("points")), faces=faces, process=False)
        if attr("orientation") == "leftHanded":
            mesh.invert()
    elif kind == "Cube":
        mesh = trimesh.creation.box([attr("size")] * 3)
    elif kind == "Sphere":
        mesh = trimesh.creation.icosphere(radius=attr("radius"))
    elif kind in ("Capsule", "Cylinder"):
        constructor = trimesh.creation.capsule if kind == "Capsule" else trimesh.creation.cylinder
        mesh = constructor(radius=attr("radius"), height=attr("height"))
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        if attr("axis") != "Z":
            axis = {"X": [1, 0, 0], "Y": [0, 1, 0]}[attr("axis")]
            mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
    else:
        raise ValueError(f"Unsupported visible USD geometry {kind} at {prim.GetPath()}")
    gprim = UsdGeom.Gprim(prim)
    if kind == "Mesh" and prim.GetName() == "RecordedPrint":
        from PIL import Image
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        surface = mat.ComputeSurfaceSource()[0]
        tex = surface.GetInput("diffuseColor").GetConnectedSource()[0]
        asset = UsdShade.Shader(tex.GetPrim()).GetInput("file").Get()
        uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        with Image.open(asset.resolvedPath) as bitmap:
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=bitmap.convert("RGB"),
                                                           metallicFactor=0., roughnessFactor=.65)
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv.Get()), material=material)
        return mesh
    colors = gprim.GetDisplayColorAttr().Get()
    if colors:
        opacity = gprim.GetDisplayOpacityAttr().Get()
        alpha = float(opacity[0]) if opacity is not None and len(opacity) == 1 else 1.
        rgba = np.rint(255*np.clip([*colors[0],alpha],0,1)).astype(np.uint8)
        if alpha < 1:
            material = trimesh.visual.material.PBRMaterial(baseColorFactor=rgba, alphaMode="BLEND",
                                                           metallicFactor=0., roughnessFactor=.5)
            mesh.visual = trimesh.visual.TextureVisuals(material=material)
        else:
            mesh.visual.face_colors = rgba
    return mesh


def recording(output, web):
    with np.load(output / "render_trajectory.npz", allow_pickle=False) as data:
        paths = data["body_paths"].tolist()
        poses = data["positions_rotations_xyzw"]
        times = np.arange(len(poses)) / float(data["fps"])
    if poses.shape != (len(times), len(paths), 7) or not np.isfinite(poses).all():
        raise ValueError("Incomplete native render poses")
    stage = Usd.Stage.Open(str((output / "assembly.usda").resolve()))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Unexpected USD units or up axis")
    xforms = UsdGeom.XformCache()
    def transform(prim):
        return np.array(xforms.GetLocalToWorldTransform(prim)).T
    anchors = {p: np.linalg.inv(transform(stage.GetPrimAtPath(p))) for p in paths}
    groups = collections.defaultdict(list)
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() in ("guide", "proxy"):
            continue
        parent = prim
        while parent and str(parent.GetPath()) not in anchors:
            parent = parent.GetParent()
        key = str(parent.GetPath()) if parent else None
        mesh = mesh_for(prim)
        world = transform(prim)
        mesh.apply_transform(anchors[key] @ world if key else world)
        groups[key].append(mesh)
    scene = trimesh.Scene(base_frame="Scene")
    channels = []
    for path, meshes in groups.items():
        pose = np.eye(4)
        pose[:3, :3] = gallery.Y_UP.as_matrix()
        name = "static"
        if path:
            j = paths.index(path)
            name = f"body_{j}"
            xyz = gallery.Y_UP.apply(poses[:, j, :3])
            quat = (gallery.Y_UP * Rotation.from_quat(poses[:, j, 3:])).as_quat()
            signs = np.where(np.sum(quat[1:] * quat[:-1], axis=1) < 0, -1, 1)
            quat[1:] *= np.cumprod(signs)[:, None]
            channels.append(dict(node=name, translation=xyz.round(6).tolist(), rotation_xyzw=quat.round(7).tolist()))
            pose[:3, 3] = xyz[0]
            pose[:3, :3] = Rotation.from_quat(quat[0]).as_matrix()
        opaque = [m for m in meshes if m.visual.kind != "texture"]
        if opaque:
            scene.add_geometry(trimesh.util.concatenate(opaque), node_name=name, geom_name=name, transform=pose)
        else:
            scene.graph.update(frame_to=name,frame_from=scene.graph.base_frame,matrix=pose)
        for i, mesh in enumerate(m for m in meshes if m.visual.kind == "texture"):
            child = f"{name}_translucent_{i}"
            scene.add_geometry(mesh, node_name=child, geom_name=child, parent_node_name=name)
    if not channels:
        raise ValueError("No recorded visible rigid bodies")
    (web / "scene.glb").write_bytes(scene.export(file_type="glb"))
    (web / "replay.json").write_text(json.dumps(dict(timestamps_seconds=times.tolist(), channels=channels),
                                                allow_nan=False, separators=(",", ":")))
    return dict(model="scene.glb", recording="replay.json")


def publish(root, scene, site):
    manifest = qualified(root)
    source = droid.load(INPUTS / "droid", root.name) if scene[1] == "droid" else load(scene, REAL, INPUTS / "egodex", False)
    output = root / "delivery/environment/sim/workspace/output"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        web = stage / "tasks" / root.name / "environment/sim/workspace/output/web"
        videos = gallery.paired_videos(source, output, web)
        entry = dict(id=root.name.replace("_", "-"), task=root.name, title=gallery.TITLES[scene[2]],
                     dataset={"droid": "DROID · Franka", "agibot": "AgiBot", "egodex": "EgoDex · 双 Franka"}[scene[1]],
                     description=f"第 {manifest['rounds']} 轮通过实拍对照与 Newton 独立复跑。",
                     videos=videos, replay3d=recording(output, web), round=manifest["rounds"], provisional=False)
        lock = os.open(site, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            qualified(root)
            gallery._publish(stage, site, [entry])
        finally:
            os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    selected = set(read(args.out / "selected-scenes.json"))
    scenes = [s for s in catalog() + droid.catalog(INPUTS / "droid") if s[0] in selected]
    while True:
        listed = {entry["task"] for entry in read(args.site / "catalog.json")}
        for scene in scenes:
            root = args.out / scene[0]
            status = root / "rollout-status.json"
            if root.name in listed or not status.is_file() or read(status).get("status") != "accepted":
                continue
            try:
                publish(root, scene, args.site)
            except Exception as exc:
                if not args.watch:
                    raise
                print(f"{root.name}: {exc}", flush=True)
        if not args.watch or selected <= listed:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
