"""Project the visible surface of a rigid USD target using the recorded solver poses."""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


def triangles(output, target, frame=0):
    from .native_gallery import mesh_for

    stage = Usd.Stage.Open(str((output / "assembly.usda").resolve()))
    cache = UsdGeom.XformCache()
    def matrix(prim):
        return np.asarray(cache.GetLocalToWorldTransform(prim)).T
    with np.load(output / "render_trajectory.npz", allow_pickle=False) as archive:
        bodies = archive["body_paths"].tolist()
        poses = archive["positions_rotations_xyzw"][frame]
    target_path = "/World/Assets/" + target
    if target_path not in bodies:
        raise ValueError("Expected a recorded body for the silhouette target")
    transforms = {}
    for path, pose in zip(bodies, poses, strict=True):
        world = np.eye(4)
        world[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        world[:3, 3] = pose[:3]
        transforms[path] = world @ np.linalg.inv(matrix(stage.GetPrimAtPath(path)))
    vertices, targets = [], []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        geom = UsdGeom.Imageable(prim)
        if geom.ComputeVisibility() == "invisible" or geom.ComputePurpose() in ("guide", "proxy"):
            continue
        mesh = mesh_for(prim)
        parent = prim
        while parent and str(parent.GetPath()) not in transforms:
            parent = parent.GetParent()
        world = matrix(prim)
        if parent:
            world = transforms[str(parent.GetPath())] @ world
        xyz = mesh.vertices @ world[:3, :3].T + world[:3, 3]
        vertices.append(xyz[mesh.faces])
        targets.append(np.full(len(mesh.faces), str(prim.GetPath()).startswith(target_path + "/")))
    return stage, np.concatenate(vertices), np.concatenate(targets)


def visible_pixels(stage, triangles_world, target, view, width, height):
    """Cast rays in the target's image box, with nearest hits on other stage meshes occluding it."""
    cam = UsdGeom.Camera(stage.GetPrimAtPath("/World/" + view))
    pose = np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(0)).T
    xyz = ((triangles_world-pose[:3, 3]) @ pose[:3, :3]) * [1, -1, -1]
    focal = cam.GetFocalLengthAttr().Get()
    h, v = cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get()
    fx, fy = width*focal/h, height*focal/v
    cx = width*(.5-cam.GetHorizontalApertureOffsetAttr().Get()/h)
    cy = height*(.5+cam.GetVerticalApertureOffsetAttr().Get()/v)
    z = xyz[:, :, 2]
    near, far = cam.GetClippingRangeAttr().Get()
    depth = np.maximum(z, 1.e-9)
    xy = xyz[:, :, :2] / depth[:, :, None] * [fx, fy] + [cx, cy]
    lo, hi = xy.min(axis=1), xy.max(axis=1)
    # Triangles crossing the eye plane can cover the image without containing a projected vertex.
    crossing = (z.min(axis=1) <= 0) & (z.max(axis=1) > 0)
    lo[crossing], hi[crossing] = [0, 0], [width, height]
    valid = (z.max(axis=1) >= near) & (z.min(axis=1) <= far)
    selected = valid & target
    if not np.any(selected):
        return None
    first = np.maximum(np.floor(lo[selected].min(axis=0)), 0).astype(int)
    last = np.minimum(np.ceil(hi[selected].max(axis=0)), [width-1, height-1]).astype(int)
    mask = np.zeros((height, width), dtype=bool)
    for y in range(first[1], last[1]+1, 8):
        for x in range(first[0], last[0]+1, 8):
            x2, y2 = min(last[0]+1, x+8), min(last[1]+1, y+8)
            keep = valid & np.all(hi >= [x+.5, y+.5], axis=1) & np.all(lo <= [x2-.5, y2-.5], axis=1)
            if not np.any(keep & target):
                continue
            verts = xyz[keep]
            e1, e2 = verts[:,1]-verts[:,0], verts[:,2]-verts[:,0]
            normal = np.cross(e1, e2)
            cross = np.cross(-verts[:,0], e1)
            yy, xx = np.mgrid[y:y2, x:x2]
            rays = np.c_[(xx.ravel()+.5-cx)/fx, (yy.ravel()+.5-cy)/fy, np.ones(xx.size)]
            determinant = -rays @ normal.T
            determinant[np.abs(determinant)<1.e-12] = np.nan
            u = (rays @ np.cross(e2, -verts[:,0]).T) / determinant
            v = (rays @ cross.T) / determinant
            t = np.einsum("ij,ij->i", e2, cross) / determinant
            distance = np.where((u>=0)&(v>=0)&(u+v<=1)&(t>=near)&(t<=far), t, np.inf)
            closest = np.argmin(distance, axis=1)
            mask[y:y2, x:x2] = (target[keep][closest] & np.isfinite(distance.min(axis=1))).reshape(xx.shape)
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return None
    return dict(pixels=len(xx), center_px=[float(xx.mean()), float(yy.mean())],
                bounds_xyxy=[int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())])


def wrapper_frame_zero(root, output, source, recorded, simulated):
    """Keep actual silhouette centroids separate from a triangulated rigid-body origin."""
    if root.name != "droid_s00000_r00009":
        return None
    target = "lunch_bar"
    required = next((row for row in recorded if row["frame"] == 0 and row["body"] == target), None)
    measured = next((row for row in simulated if row["frame"] == 0 and row["body"] == target), None)
    if not required or not measured:
        return None
    stage, scene, ids = triangles(output, target)
    dims = np.array([source["width"], source["height"]])
    result = {}
    for o in required["observations"]:
        view = o["view"]
        if not view.startswith("exterior_") or o["center"] is None:
            continue
        visible = visible_pixels(stage, scene, ids, view, *dims)
        if visible is None:
            result[view] = {"visible_pixels": 0}
            continue
        center = np.asarray(visible["center_px"])
        real = np.asarray(o["center"])*dims
        obs = measured["views"][view]["center"]
        result[view] = dict(visible, original_center_px=real.tolist(),
                            original_distance_px=float(np.linalg.norm(center-real)),
                            native_annotation_distance_px=None if obs is None else float(np.linalg.norm(center-np.asarray(obs)*dims)))
    return dict(body=target, frame=0, camera_dimensions_px=dims.tolist(), views=result,
                method="Nearest visible hit in the native USD using measured body poses. A silhouette centroid is view dependent; compare each original image coordinate independently before proposing a world-space translation.")
