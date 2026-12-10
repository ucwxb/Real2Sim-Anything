"""Batched SpatialRT policy cameras for metre-scale Z-up Newton scenes."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation


def _geometry(prim):
    import trimesh

    kind = prim.GetTypeName()
    attr = lambda name: prim.GetAttribute(name).Get()
    if kind == "Mesh":
        points = np.asarray(attr("points"))
        counts = np.asarray(attr("faceVertexCounts"))
        indices = np.asarray(attr("faceVertexIndices"))
        if np.all(counts == 3):
            return points, indices.reshape(-1, 3)
        faces = []
        for start, count in zip(np.cumsum(counts) - counts, counts):
            face = indices[start : start + count]
            faces.extend((face[0], face[k], face[k + 1]) for k in range(1, count - 1))
        return points, np.asarray(faces)
    if kind == "Cube":
        mesh = trimesh.creation.box(extents=[attr("size")] * 3)
    elif kind == "Sphere":
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=attr("radius"))
    elif kind in ("Cone", "Cylinder", "Capsule"):
        factory = getattr(trimesh.creation, kind.lower())
        options = {"count": [8, 12]} if kind == "Capsule" else {"sections": 20}
        mesh = factory(radius=attr("radius"), height=attr("height"), **options)
        # Trimesh versions differ in their choice of origin for cones and capsules.
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        axis = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[attr("axis")]
        mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
    else:
        raise ValueError(f"SpatialRT cannot render visible {kind} at {prim.GetPath()}")
    return mesh.vertices, mesh.faces


def _render_rgb(sensor, poses, cameras, views):
    """Keep every triangle when a crowded tile exceeds the upstream fixed bin."""
    from spatialrt.ops.splitspace import MAX_TILE_TRIS, TILE_SZ
    import torch

    def render_layer():
        n = len(cameras)
        out = (
            sensor.render_raw_cuda(cameras, poses)
            if hasattr(sensor, "render_raw_cuda")
            else sensor.render(poses, cameras, rgbd=True)
        )[:n]
        tiles = ((sensor.W + TILE_SZ - 1) // TILE_SZ) * ((sensor.H + TILE_SZ - 1) // TILE_SZ)
        if (
            sensor.T <= MAX_TILE_TRIS
            or sensor.tile_counts.view(-1)[: n * tiles].max().item() <= MAX_TILE_TRIS
        ):
            return out.clone()
        original, count = sensor.tris, sensor.T
        halves = original.reshape(-1, 3).tensor_split(2)
        try:
            sensor.tris, sensor.T = halves[0], len(halves[0])
            first = render_layer()
            sensor.tris, sensor.T = halves[1], len(halves[1])
            second = render_layer()
        finally:
            sensor.tris, sensor.T = original, count
        return torch.where(second[..., 3:] < first[..., 3:], second, first)

    chunk = sensor._scratch_cams
    if len(cameras) > chunk:
        return np.concatenate(
            [
                _render_rgb(sensor, poses[i // views : (i + chunk) // views], cameras[i : i + chunk], views)
                for i in range(0, len(cameras), chunk)
            ]
        )
    lighting = getattr(sensor, "dynamic_lighting", None)
    if lighting is None:
        image = render_layer()
    else:
        original, count = sensor.tris, sensor.T
        try:
            sensor.tris, sensor.T = lighting.opaque, len(lighting.opaque)
            image = render_layer()
        finally:
            sensor.tris, sensor.T = original, count
        image = lighting.apply(sensor, poses, cameras, views, image)
    return image[..., :3].float().mul_(255).round_().clamp_(0, 255).byte().cpu().numpy()


def _opacity(prim):
    values = UsdGeom.Gprim(prim).GetDisplayOpacityAttr().Get()
    if values and len(values) == 1:
        return float(np.clip(values[0], 0, 1))
    return 1.0


def _rigid_surface(prim, vertices, faces):
    """Resolve displayColor interpolation and scalar PreviewSurface material inputs."""
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    shader = mat.ComputeSurfaceSource()[0] if mat else None
    roughness = 0.40
    opacity = _opacity(prim)
    pv = UsdGeom.PrimvarsAPI(prim).FindPrimvarWithInheritance("displayColor")
    if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
        rough = shader.GetInput("roughness")
        alpha = shader.GetInput("opacity")
        if rough and rough.Get() is not None:
            roughness = float(rough.Get())
        if alpha and alpha.Get() is not None:
            opacity = float(np.clip(alpha.Get(), 0, 1))
        diffuse = shader.GetInput("diffuseColor")
        if diffuse:
            bound = diffuse.GetConnectedSource()
            if bound and UsdShade.Shader(bound[0].GetPrim()).GetIdAttr().Get() == "UsdPrimvarReader_float3":
                varname = UsdShade.Shader(bound[0].GetPrim()).GetInput("varname").Get()
                if varname:
                    pv = UsdGeom.PrimvarsAPI(prim).FindPrimvarWithInheritance(varname)
            elif not bound and diffuse.Get() is not None:
                return (
                    vertices,
                    faces,
                    np.broadcast_to(diffuse.Get(), (len(vertices), 3)),
                    roughness,
                    opacity,
                )
    values = pv.ComputeFlattened() if pv else None
    colors = np.asarray(values if values else [(0.55, 0.55, 0.55)], dtype=np.float32)
    if len(colors) == 1:
        colors = np.broadcast_to(colors, (len(vertices), 3))
    elif pv.GetInterpolation() in ("vertex", "varying") and len(colors) == len(vertices):
        pass
    elif prim.IsA(UsdGeom.Mesh) and pv.GetInterpolation() in ("faceVarying", "uniform"):
        counts = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
        if pv.GetInterpolation() == "uniform":
            colors = np.repeat(colors, counts, axis=0)
        corners = [
            [start, start + i, start + i + 1]
            for start, count in zip(np.cumsum(counts) - counts, counts)
            for i in range(1, count - 1)
        ]
        colors = colors[np.asarray(corners).ravel()]
        vertices = vertices[faces.ravel()]
        faces = np.arange(len(vertices)).reshape(-1, 3)
    else:
        raise ValueError(f"Unsupported color interpolation at {prim.GetPath()}: {pv.GetInterpolation()}")
    return vertices, faces, colors, roughness, opacity


class SpatialRTCameras:
    """Upload USD geometry once. Batch axes are independent states and calibrated views."""

    def __init__(self, stage, labels, cameras, batch_size=1, device="cuda:0", capsule=None):
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1) or UsdGeom.GetStageUpAxis(stage) != "Z":
            raise ValueError("SpatialRT expects a Z-up stage in metres")
        # Isaac Sim 6 ships torch in a Kit extension outside the default Python path.
        try:
            import torch
        except ModuleNotFoundError:
            bundle = Path("/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle")
            if not bundle.is_dir():
                raise
            sys.path.append(str(bundle))
            import torch
        from spatialrt import DynamicMeshRegistry, GBufferSplitSpaceSensor
        from spatialrt.ops.splitspace import SplitSpaceCameraCfg, SplitSpaceSensor
        from .spatialrt_material import cloth_texture

        self.torch = torch
        self.device = device
        self.labels = list(map(str, labels))
        self.camera_names = list(cameras)
        self.batch_size = batch_size
        self.fixed = {}
        if capsule:
            with np.load(capsule, allow_pickle=False) as baked:
                if "fixed_paths" in baked:
                    self.fixed = {
                        self.labels.index(path): pose
                        for path, pose in zip(baked["fixed_paths"], baked["fixed_poses"], strict=True)
                    }
        self.static = len(labels)
        by_path = {path: n for n, path in enumerate(self.labels)}
        cache = UsdGeom.XformCache()

        def world(prim):
            return np.array(cache.GetLocalToWorldTransform(prim)).T

        def attachment(prim):
            node = prim
            while node and not node.IsPseudoRoot():
                if str(node.GetPath()) in by_path:
                    return by_path[str(node.GetPath())], np.linalg.inv(world(node))
                node = node.GetParent()
            return self.static, np.eye(4)

        pieces = defaultdict(list)
        opacity_parts = defaultdict(list)
        triangle_opacity = []
        ior_parts = defaultdict(list)
        triangle_ior = []
        particle_prims = []
        self.translucent_geometry = {}
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            geom = UsdGeom.Gprim(prim)
            if (
                not geom
                or geom.ComputeVisibility() == "invisible"
                or geom.ComputePurpose() not in ("default", "render")
            ):
                continue
            if str(prim.GetPath()).startswith("/World/SceneParticles/"):
                particle_prims.append(prim)
                continue
            link, inv = attachment(prim)
            if capsule and (link == self.static or link in self.fixed):
                continue
            verts, faces = _geometry(prim)
            if not len(faces):
                continue
            transform = inv @ world(prim)
            verts = np.asarray(verts) @ transform[:3, :3].T + transform[:3, 3]
            verts, faces, colors, roughness, opacity = _rigid_surface(prim, verts, faces)
            ior = 1.5  # USD PreviewSurface default.
            if 0 < opacity < 1:
                self.translucent_geometry[str(prim.GetPath())] = (link, verts)
                mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                shader = mat.ComputeSurfaceSource()[0] if mat else None
                attr = shader.GetInput("ior") if shader else None
                if attr and attr.Get() is not None:
                    ior = max(1.0, float(attr.Get()))
            ior_parts[link].append(np.full(len(faces), ior, dtype=np.float32))
            opacity_parts[link].append(np.full(len(faces), opacity, dtype=np.float32))
            pieces[link].append((verts, faces, colors, np.full(len(verts), roughness, dtype=np.float32)))
        meshes = DynamicMeshRegistry()
        self.links = list(pieces)
        for link, parts in pieces.items():
            triangle_opacity.extend(opacity_parts[link])
            triangle_ior.extend(ior_parts[link])
            verts, faces, colors, roughness = zip(*parts)
            offsets = np.cumsum([0] + [len(v) for v in verts[:-1]])
            meshes.add_link_mesh(
                np.concatenate(verts),
                np.concatenate([f + i for f, i in zip(faces, offsets)]),
                vertex_colors_rgb=np.concatenate(colors),
                vertex_roughness=np.concatenate(roughness),
            )
        self.particles = []
        vertex_start = sum(len(vertices) for parts in pieces.values() for vertices, _, _, _ in parts)
        for prim in particle_prims:
            point_attr = UsdGeom.PointBased(prim).GetPointsAttr()
            centers = np.asarray(point_attr.Get())
            texture = None
            if prim.IsA(UsdGeom.Points):
                # Octahedral splats preserve solver positions and authored radii.
                radius = np.asarray(UsdGeom.Points(prim).GetWidthsAttr().Get())[:, None, None] / 2
                axes = np.concatenate([np.eye(3), -np.eye(3)])
                offsets = radius * axes
                template = np.array(
                    [[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2], [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]]
                )
                faces = (template + np.arange(len(centers))[:, None, None] * 6).reshape(-1, 3)
                vertices = (centers[:, None, :] + offsets).reshape(-1, 3)
            else:
                vertices, faces = _geometry(prim)
                offsets = None
            colors = np.asarray(UsdGeom.Gprim(prim).GetDisplayColorAttr().Get())
            if len(colors) == 1:
                colors = np.broadcast_to(colors, (len(vertices), 3))
            elif offsets is not None:
                colors = np.repeat(colors, 6, axis=0)
            texture = cloth_texture(prim, faces) if offsets is None else None
            if texture:
                vertices, normals = texture.deform(centers)
                faces = texture.indices
                meshes.add_link_mesh(
                    vertices,
                    faces,
                    vertex_colors_rgb=texture.rgb,
                    vertex_normals_m=normals,
                    vertex_roughness=texture.rough,
                )
            else:
                meshes.add_link_mesh(vertices, faces, vertex_colors_rgb=colors)
            triangle_opacity.append(np.full(len(faces), _opacity(prim), dtype=np.float32))
            triangle_ior.append(np.full(len(faces), 1.5, dtype=np.float32))
            self.links.append(self.static)
            self.particles.append(
                (point_attr, faces, offsets, texture, slice(vertex_start, vertex_start + len(vertices)))
            )
            vertex_start += len(vertices)
        if not self.links and not capsule:
            raise ValueError("No visible USD surfaces")
        self.mounts = []
        self.groups = defaultdict(list)
        self.pixels = {}
        self.intrinsics = {}
        for name, (path, w, h) in cameras.items():
            prim = stage.GetPrimAtPath(path)
            cam = UsdGeom.Camera(prim)
            if cam.GetProjectionAttr().Get() != "perspective":
                raise ValueError(f"Unsupported camera projection: {name}")
            link, inv = attachment(prim)
            self.mounts.append(
                (
                    link,
                    inv @ world(prim.GetParent()),
                    np.array(UsdGeom.Xformable(prim).GetLocalTransformation()).T,
                )
            )
            ha, va = cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get()
            focal = cam.GetFocalLengthAttr().Get()
            fx, fy = w * focal / ha, h * focal / va
            cx = w * (0.5 - cam.GetHorizontalApertureOffsetAttr().Get() / ha)
            cy = h * (0.5 + cam.GetVerticalApertureOffsetAttr().Get() / va)
            # One wide pinhole per resolution; remap to each calibrated optical centre and focal length.
            self.pixels[name] = (fx, fy, cx, cy)
            self.intrinsics[name] = (fx, fy, cx, cy)
            # Keep cameras within one eighth of an octave in linear sampling density.
            # A wide exterior pinhole otherwise discards most wrist pixels before calibration.
            fitted = min(w * 0.5 * fx / max(cx, w - cx), h * 0.5 * fy / max(cy, h - cy))
            self.groups[w, h, round(8 * np.log2(fitted))].append(name)
        self.sensors = {}
        for group, names in self.groups.items():
            w, h, _ = group
            f = min(
                min(w * 0.5 * fx / max(cx, w - cx), h * 0.5 * fy / max(cy, h - cy))
                for fx, fy, cx, cy in (self.pixels[n] for n in names)
            )
            fov = np.degrees(2 * np.arctan(w / (2 * f)))
            if capsule:
                cfg = SplitSpaceCameraCfg(
                    capsule_path=capsule, width=w, height=h, fov_deg=fov, cams_per_world=len(names)
                )
                self.sensors[group] = SplitSpaceSensor(
                    cfg, batch_size * len(names), device=device, dynamic_meshes=meshes
                )
            else:
                self.sensors[group] = GBufferSplitSpaceSensor(
                    meshes,
                    np.zeros((1, h, w, 3), np.uint8),
                    np.full((1, h, w), 1e6, np.float32),
                    batch_size * len(names),
                    fov_deg=np.degrees(2 * np.arctan(w / (2 * f))),
                    cams_per_world=len(names),
                    device=device,
                )
            sensor = self.sensors[group]
            if capsule:
                version = getattr(sensor.lib, "spatialrt_cuda_depth_layer_filter_version", None)
                if version is None or version() != 1:
                    raise RuntimeError("Rebuild the SpatialRT CUDA library with the depth-layer patch in docs/spatialrt.md")
            alpha = np.concatenate(triangle_opacity) if triangle_opacity else np.empty(0)
            if capsule and len(alpha):
                from .spatialrt_lighting import DynamicLighting, distant_lights

                lights = distant_lights(stage)
                if lights or np.any(alpha < 1):
                    sensor.dynamic_lighting = DynamicLighting(sensor, alpha, np.concatenate(triangle_ior), lights)
            for name in names:
                fx, fy, cx, cy = self.pixels[name]
                # Pillow transforms use pixel-corner coordinates, with centres at i + 0.5.
                self.pixels[name] = (f / fx, 0, w / 2 - cx * f / fx, 0, f / fy, h / 2 - cy * f / fy)

    def update_particles(self):
        for attr, faces, offsets, texture, span in self.particles:
            points = np.asarray(attr.Get())
            if not np.isfinite(points).all():
                raise ValueError("Non-finite particle position in SpatialRT observation")
            if texture:
                vertices, normal = texture.deform(points)
            else:
                vertices = points if offsets is None else (points[:, None, :] + offsets).reshape(-1, 3)
                normal = np.zeros_like(vertices)
                face = np.cross(
                    vertices[faces[:, 1]] - vertices[faces[:, 0]],
                    vertices[faces[:, 2]] - vertices[faces[:, 0]],
                )
                for corner in faces.T:
                    np.add.at(normal, corner, face)
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
            positions = self.torch.as_tensor(
                vertices * [100, -100, 100], device=self.device, dtype=self.torch.float32
            )
            normals = self.torch.as_tensor(
                normal * [1, -1, 1], device=self.device, dtype=self.torch.float32
            )
            for sensor in self.sensors.values():
                sensor.v_pos[span].copy_(positions)
                sensor.v_nrm[span].copy_(normals)

    def render(self, poses, overrides=None, *, camera_transforms=None):
        from spatialrt import SplitSpaceSensor

        poses = np.asarray(poses)
        n = len(poses)
        if not 0 < n <= self.batch_size or poses.shape[1:] != (self.static, 7):
            raise ValueError("Expected [worlds, Newton bodies, xyz + xyzw]")
        for index, rest in self.fixed.items():
            track = poses[:, index]
            if not np.allclose(track[:, :3], rest[:3], atol=1e-5, rtol=0) or np.any(
                np.abs(track[:, 3:] @ rest[3:]) < 1 - 1e-6
            ):
                raise ValueError(f"Baked kinematic fixture moved: {self.labels[index]}")
        if self.particles:
            if n != 1:
                raise ValueError("Deforming surfaces require one solver state per multiview batch")
            self.update_particles()
        fixed = np.zeros((n, 1, 7), np.float32)
        fixed[:, :, 6] = 1
        poses = np.concatenate((poses, fixed), axis=1)
        tensor = lambda a: self.torch.as_tensor(a, device=self.device, dtype=self.torch.float32)
        links = SplitSpaceSensor.convert_rh_links_to_cuda(
            tensor(poses[:, self.links][:, :, [0, 1, 2, 6, 3, 4, 5]])
        )
        cams = {}
        for name, (link, mount, local) in zip(self.camera_names, self.mounts):
            body = np.tile(np.eye(4), (n, 1, 1))
            body[:, :3, :3] = Rotation.from_quat(poses[:, link, 3:]).as_matrix()
            body[:, :3, 3] = poses[:, link, :3]
            m = body @ mount @ (overrides or {}).get(name, local)
            if camera_transforms is not None:
                camera_transforms[name] = m
            forward, right, up = -m[:, :3, 2], m[:, :3, 0], m[:, :3, 1]
            angles = np.degrees(
                np.stack(
                    (
                        np.arctan2(forward[:, 2], np.hypot(forward[:, 0], forward[:, 1])),
                        np.arctan2(-forward[:, 1], forward[:, 0]),
                        np.arctan2(-right[:, 2], up[:, 2]),
                    ),
                    axis=1,
                )
            )
            cams[name] = np.column_stack((m[:, :3, 3] * [100, -100, 100], angles))
        results = {}
        for key, names in self.groups.items():
            cam = tensor(np.stack([cams[k] for k in names], axis=1).reshape(-1, 6))
            rgb = _render_rgb(self.sensors[key], links, cam, len(names))
            for i, name in enumerate(names):
                results[name] = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(frame).transform(
                                key[:2],
                                Image.Transform.AFFINE,
                                self.pixels[name],
                                Image.Resampling.BILINEAR,
                            )
                        )
                        for frame in rgb[i : len(cam) : len(names)]
                    ]
                )
        return results
