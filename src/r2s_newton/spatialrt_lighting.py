"""Dynamic shadow rays and ordered translucent surfaces over a SpatialRT RGB-D capsule.

Coordinates in these kernels use SpatialRT's left-handed centimetres. The static
receiver comes from its reprojected depth. Movable occluders come from Newton.
"""
import math
from pathlib import Path
import sys

import numpy as np
from pxr import UsdGeom, UsdLux

try:
    import warp as wp
except ModuleNotFoundError:
    # Standalone Isaac python does not bootstrap the Kit Warp extension.
    extension = next(Path("/isaac-sim/extscache").glob("omni.warp.core-*/warp/__init__.py"), None)
    if extension is None:
        raise
    sys.path.append(str(extension.parents[1]))
    import warp as wp


def distant_lights(stage):
    """Read world directions, angular diameters and relative linear irradiance."""
    lights = []
    ambient = 0.0
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
            continue
        api = UsdLux.LightAPI(prim)
        power = api.GetIntensityAttr().Get() * 2.0 ** api.GetExposureAttr().Get()
        if prim.IsA(UsdLux.DomeLight):
            ambient += power
        elif prim.IsA(UsdLux.DistantLight) and power > 0:
            direction = np.asarray(cache.GetLocalToWorldTransform(prim))[2, :3] * [1, -1, 1]
            direction /= np.linalg.norm(direction)
            angle = UsdLux.DistantLight(prim).GetAngleAttr().Get()
            lights.append((direction, power, math.tan(math.radians(min(angle, 170.0)) / 2)))
    total = sum(power for _, power, _ in lights) + ambient
    return [(direction, power / total, radius) for direction, power, radius in lights]


@wp.kernel
def _transform(local: wp.array(dtype=wp.vec3), link: wp.array(dtype=int),
               poses: wp.array2d(dtype=float), points: wp.array(dtype=wp.vec3),
               local_normals: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    j = link[i]
    q = wp.quat(poses[j, 3], poses[j, 4], poses[j, 5], poses[j, 6])
    normals[i] = wp.quat_rotate(q, local_normals[i])
    points[i] = wp.quat_rotate(q, local[i]) + wp.vec3(poses[j, 0], poses[j, 1], poses[j, 2])


@wp.func
def _shadow(mesh: wp.uint64, start: wp.vec3, direction: wp.vec3, alpha: wp.array(dtype=float)):
    transmit = float(1.0)
    point = start
    for k in range(16):
        hit = wp.mesh_query_ray(mesh, point, direction, 100000.0)
        if not hit.result:
            break
        transmit *= 1.0 - alpha[hit.face]
        if transmit < 0.01:
            break
        point += direction * (hit.t + 0.005)
    return 1.0 - transmit


@wp.func
def _environment(cube: wp.array4d(dtype=wp.uint8), direction: wp.vec3):
    # Same face orientation as upstream dir_to_cubemap_uv().
    x, y, z = direction[0], direction[1], direction[2]
    ax, ay, az = wp.abs(x), wp.abs(y), wp.abs(z)
    face = int(0)
    u, v = float(0.0), float(0.0)
    if ax >= ay and ax >= az:
        face = int(x < 0.0)
        u, v = wp.sign(x)*y/ax, z/ax
    elif ay >= az:
        face = 2 + int(y < 0.0)
        u, v = -wp.sign(y)*x/ay, z/ay
    else:
        face = 4 + int(z < 0.0)
        u, v = y/az, -wp.sign(z)*x/az
    size = cube.shape[1]
    fx = wp.clamp(0.5*float(size)*(1.0+u)-0.5, 0.0, float(size-1))
    fy = wp.clamp(0.5*float(size)*(1.0-v)-0.5, 0.0, float(size-1))
    ix, iy = int(fx), int(fy)
    color = wp.vec3(0.0)
    for j in range(2):
        for i in range(2):
            weight = (1.0-wp.abs(fx-float(ix+i))) * (1.0-wp.abs(fy-float(iy+j)))
            for c in range(3):
                color[c] += weight * float(cube[face,wp.min(iy+j,size-1),wp.min(ix+i,size-1),c])/255.0
    return color


@wp.func
def _diffuse_environment(cube: wp.array4d(dtype=wp.uint8), n: wp.vec3, mesh: wp.uint64,
                         origin: wp.vec3, alpha: wp.array(dtype=float)):
    # Cosine-weighted quadrature over the normal hemisphere, in linear light.
    axis = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(n[2]) > 0.9:
        axis = wp.vec3(0.0, 1.0, 0.0)
    tangent = wp.normalize(wp.cross(n, axis))
    bitangent = wp.cross(n, tangent)
    energy = wp.vec3(0.0)
    for j in range(8):
        r2 = (float(j)+0.5)/8.0
        azimuth = float(j)*2.3999632
        direction = (wp.sqrt(1.0-r2)*n + wp.sqrt(r2)*
                     (wp.cos(azimuth)*tangent + wp.sin(azimuth)*bitangent))
        pixel = _environment(cube, direction)
        visibility = 1.0 - _shadow(mesh, origin, direction, alpha)
        for c in range(3):
            energy[c] += visibility * wp.pow(pixel[c], 2.2)/8.0
    return wp.vec3(wp.pow(energy[0], 1.0/2.2), wp.pow(energy[1], 1.0/2.2), wp.pow(energy[2], 1.0/2.2))


@wp.func
def _rough_transmission(opaque: wp.array3d(dtype=wp.float16), x: float, y: float, radius: float,
                        interface_z: float, fallback: wp.vec3):
    # Integrate a fixed disk in screen space. Reject foreground geometry at each
    # tap separately so an occluding gripper cannot leak into the refracted view.
    total = wp.vec3(0.0)
    norm = float(0.0)
    for j in range(9):
        dx, dy = float(0.0), float(0.0)
        if j > 0:
            angle = float(j)*2.3999632
            r = radius*wp.sqrt((float(j)-0.5)/8.0)
            dx, dy = r*wp.cos(angle), r*wp.sin(angle)
        u, v = x+dx-0.5, y+dy-0.5
        ix, iy = int(wp.floor(u)), int(wp.floor(v))
        for corner in range(4):
            sx, sy = ix+corner%2, iy+corner//2
            if 0 <= sx and sx < opaque.shape[1] and 0 <= sy and sy < opaque.shape[0]:
                if float(opaque[sy,sx,3])*100.0 >= interface_z:
                    w = (1.0-wp.abs(u-float(sx)))*(1.0-wp.abs(v-float(sy)))
                    total += w*wp.vec3(float(opaque[sy,sx,0]),float(opaque[sy,sx,1]),float(opaque[sy,sx,2]))
                    norm += w
    if norm > 0.0001:
        return total / norm
    return fallback


@wp.kernel
def _composite(mesh: wp.uint64, alpha: wp.array(dtype=float), glass_mesh: wp.uint64,
               glass_alpha: wp.array(dtype=float), glass_ior: wp.array(dtype=float), colors: wp.array(dtype=wp.vec4),
               normals: wp.array(dtype=wp.vec3), environment: wp.array4d(dtype=wp.uint8),
               eye: wp.vec3, forward: wp.vec3, right: wp.vec3, up: wp.vec3, focal: float,
               lights: wp.array(dtype=wp.vec3), weights: wp.array(dtype=float), radii: wp.array(dtype=float),
               glass: int, opaque: wp.array3d(dtype=wp.float16), image: wp.array3d(dtype=wp.float16)):
    y, x = wp.tid()
    offset_x = (float(x) + 0.5 - float(image.shape[1]) * 0.5) / focal
    offset_y = (float(image.shape[0]) * 0.5 - float(y) - 0.5) / focal
    ray = wp.normalize(forward + offset_x * right + offset_y * up)
    depth = float(image[y, x, 3]) * 100.0
    far = depth / wp.dot(ray, forward)
    if depth <= 0.0:
        far = 100000.0
    rgb = wp.vec3(float(image[y,x,0]), float(image[y,x,1]), float(image[y,x,2]))
    # Recover the receiver from the same triangle when depth was quantized to FP16.
    # This also prevents the shadow ray from starting inside the visible surface.
    receiver = eye + ray * far
    receiver_normal = wp.vec3(0.0)
    transmission = float(1.0)
    front = wp.vec3(0.0)
    if 0.0 < depth and depth < 49900.0:
        anchor = wp.max(0.0, far - 0.25)
        near = wp.mesh_query_ray(mesh, eye + ray * anchor, ray, far - anchor + 0.15)
        if near.result and alpha[near.face] >= 1.0:
            receiver = eye + ray * (anchor + near.t)
            receiver_normal = wp.normalize(near.normal)
            if wp.dot(receiver_normal, ray) > 0.0:
                receiver_normal = -receiver_normal
    # Use the rasterizer's opaque depth and near plane. A wrist camera can
    # start inside a robot link whose inner triangles the rasterizer clipped.
    travelled = 1.2 / wp.dot(ray, forward)
    for k in range(16):
        if glass == 0 or travelled >= far:
            break
        hit = wp.mesh_query_ray(glass_mesh, eye + ray * travelled, ray, far - travelled)
        if not hit.result:
            break
        travelled += hit.t
        a = glass_alpha[hit.face]
        if a > 0.0:
            # One contribution per actual wall intersection, including the back wall.
            # Evaluate the covered fraction using a refracted opaque-buffer sample.
            i0 = wp.mesh_get_index(glass_mesh, hit.face * 3)
            i1 = wp.mesh_get_index(glass_mesh, hit.face * 3 + 1)
            i2 = wp.mesh_get_index(glass_mesh, hit.face * 3 + 2)
            color = colors[i0]*hit.u + colors[i1]*hit.v + colors[i2]*(1.0-hit.u-hit.v)
            n = wp.normalize(normals[i0]*hit.u + normals[i1]*hit.v + normals[i2]*(1.0-hit.u-hit.v))
            if wp.length_sq(n) < 0.01:
                n = wp.normalize(hit.normal)
            if wp.dot(n, ray) > 0.0:
                n = -n
            cos_i = wp.clamp(-wp.dot(ray, n), 0.0, 1.0)
            ior = glass_ior[hit.face]
            eta = 1.0 / ior
            refracted = eta * ray + (eta * cos_i - wp.sqrt(1.0-eta*eta*(1.0-cos_i*cos_i))) * n
            # Intersect the refracted direction with the opaque receiver's depth plane.
            hit_point = ray * travelled
            sample_point = hit_point + refracted * ((far-travelled) * wp.dot(ray, forward)
                                                   / wp.max(wp.dot(refracted, forward), 0.01))
            z = wp.dot(sample_point, forward)
            sx = float(image.shape[1])*0.5 + focal*wp.dot(sample_point, right)/wp.max(z, 0.01)
            sy = float(image.shape[0])*0.5 - focal*wp.dot(sample_point, up)/wp.max(z, 0.01)
            # Microfacet normal variance broadens transmission with receiver separation.
            # An optically smooth or index-matched interface has zero angular spread.
            spread = color[3]*color[3]*(1.0-eta)
            radius = focal*spread*(far-travelled)/wp.max(z, 0.01)
            back = _rough_transmission(opaque, sx, sy, radius, wp.dot(hit_point, forward), rgb)
            f0 = (ior - 1.0) / (ior + 1.0)
            fresnel = f0*f0 + (1.0-f0*f0)*wp.pow(1.0-cos_i, 5.0)
            if k == 0:
                # The nearest interface establishes the screen-space background ray.
                rgb = (1.0-a)*rgb + a*back
            specular = float(0.0)
            irradiance = float(1.0)
            surface_origin = eye + hit_point + 0.01*n
            for j in range(lights.shape[0]):
                visibility = 1.0 - _shadow(mesh, surface_origin, lights[j], alpha)
                irradiance -= weights[j] * (1.0 - visibility*wp.max(0.0, wp.dot(n, lights[j])))
                half_dir = wp.normalize(lights[j]-ray)
                specular += visibility*weights[j]*wp.pow(wp.max(wp.dot(n, half_dir), 0.0),
                                              wp.max(2.0, 2.0/wp.max(color[3]*color[3],0.001)-2.0))
            tint = wp.vec3(wp.pow(color[0], 1.0/2.2), wp.pow(color[1], 1.0/2.2), wp.pow(color[2], 1.0/2.2))
            reflected = _environment(environment, ray + 2.0*cos_i*n)
            # USD Preview Surface opacity covers the lit diffuse color. Multiplying
            # the background by the tint alone makes a pale surface black on black.
            diffuse = wp.cw_mul(tint, _diffuse_environment(environment, n, mesh, surface_origin, alpha)) * wp.pow(wp.max(0.0, irradiance), 1.0/2.2)
            front += transmission * (a*(1.0-fresnel)*diffuse + fresnel*(reflected + wp.vec3(specular)))
            transmission *= (1.0 - a) * (1.0 - fresnel)
        travelled += 0.005
        if transmission < 0.01:
            break

    blocked = float(0.0)
    if depth > 0.0 and depth < 49900.0:
        for j in range(lights.shape[0]):
            sun = lights[j]
            incidence = float(1.0)
            if wp.length_sq(receiver_normal) > 0.5:
                incidence = wp.max(wp.dot(receiver_normal, sun), 0.0)
            if incidence <= 0.0:
                continue
            side = wp.cross(sun, wp.vec3(1.0, 0.0, 0.0))
            if wp.length_sq(side) < 0.01:
                incidence = float(1.0)
            if wp.length_sq(receiver_normal) > 0.5:
                incidence = wp.max(wp.dot(receiver_normal, sun), 0.0)
            if incidence <= 0.0:
                continue
            side = wp.cross(sun, wp.vec3(0.0, 1.0, 0.0))
            side = wp.normalize(side)
            orthogonal = wp.cross(side, sun)
            # Deterministic disk quadrature avoids frame-dependent shadow noise.
            loss = float(0.0)
            for s in range(4):
                t = float(s) * 1.5707963 + 0.7853982
                direction = wp.normalize(sun + 0.7071*radii[j]*(wp.cos(t)*side + wp.sin(t)*orthogonal))
                loss += _shadow(mesh, receiver + receiver_normal*0.08 - ray * 0.06 + direction * 0.05, direction, alpha)
            blocked += incidence * weights[j] * loss * 0.25
    rgb = front + rgb * (transmission * wp.pow(wp.max(1.0-blocked, 0.02), 1.0/2.2))
    for c in range(3):
        image[y,x,c] = wp.float16(rgb[c])


class DynamicLighting:
    """One refittable triangle BVH per render group, reused across poses and cameras."""

    def __init__(self, sensor, opacity, ior, lights):
        import torch

        self.device = str(sensor.dev)
        self.points = wp.zeros(sensor.V, dtype=wp.vec3, device=self.device)
        self.normals = wp.empty_like(self.points)
        self.indices = wp.from_torch(sensor.tris.reshape(-1), dtype=wp.int32)
        self.mesh = None
        self.alpha = wp.array(opacity, dtype=float, device=self.device)
        translucent = (opacity > 0) & (opacity < 1)
        self.glass_mesh = None
        self.glass = int(translucent.any())
        self.glass_alpha = wp.array(opacity[translucent], dtype=float, device=self.device)
        self.glass_ior = wp.array(ior[translucent], dtype=float, device=self.device)
        if self.glass:
            faces = sensor.tris.reshape(-1, 3)[torch.as_tensor(translucent, device=sensor.dev)]
            self.glass_indices = wp.from_torch(faces.reshape(-1), dtype=wp.int32)
        self.lights = wp.array([d for d, _, _ in lights], dtype=wp.vec3, device=self.device)
        self.weights = wp.array([w for _, w, _ in lights], dtype=float, device=self.device)
        self.radii = wp.array([r for _, _, r in lights], dtype=float, device=self.device)
        self.opaque = sensor.tris.reshape(-1, 3)[torch.as_tensor(opacity == 1, device=sensor.dev)].contiguous()

    def apply(self, sensor, poses, cameras, views, image):
        import torch
        # Both frameworks share the caller's CUDA stream, including BVH refits.
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(sensor.dev))):
            local = wp.from_torch(sensor.v_pos.reshape(-1, 3), dtype=wp.vec3)
            link = wp.from_torch(sensor.v_link.reshape(-1), dtype=wp.int32)
            colors = wp.from_torch(sensor.v_col.reshape(-1, 4), dtype=wp.vec4)
            focal = 0.5 * sensor.W / math.tan(math.radians(sensor.cfg.fov_deg) / 2)
            opaque = image.clone() if self.glass else image
            params = cameras.detach().cpu().numpy()
            nearest = torch.cdist(cameras[:, :3], sensor.probes_pos).argmin(dim=1).tolist()
            local_normals = wp.from_torch(sensor.v_nrm.reshape(-1, 3), dtype=wp.vec3)
            for i, pose in enumerate(poses):
                wp.launch(_transform, sensor.V, [local, link, wp.from_torch(pose.contiguous()), self.points, local_normals, self.normals], device=self.device)
                if self.mesh is None:
                    self.mesh = wp.Mesh(self.points, self.indices)
                    if self.glass:
                        self.glass_mesh = wp.Mesh(self.points, self.glass_indices)
                else:
                    self.mesh.refit()
                    if self.glass:
                        self.glass_mesh.refit()
                for view in range(views):
                    index = i * views + view
                    eye = params[index, :3]
                    pitch, yaw, roll = np.radians(params[index, 3:])
                    sp, sy, sr = np.sin([pitch, yaw, roll])
                    cp, cy, cr = np.cos([pitch, yaw, roll])
                    forward = (cp*cy, cp*sy, sp)
                    right = (sr*sp*cy-cr*sy, sr*sp*sy+cr*cy, -sr*cp)
                    up = (-(cr*sp*cy+sr*sy), cy*sr-cr*sp*sy, cr*cp)
                    wp.launch(_composite, (sensor.H, sensor.W),
                              [self.mesh.id, self.alpha, self.glass_mesh.id if self.glass else self.mesh.id,
                               self.glass_alpha, self.glass_ior, colors, self.normals,
                               wp.from_torch(sensor.probes_rgb[nearest[index]]), wp.vec3(*eye), wp.vec3(*forward),
                               wp.vec3(*right), wp.vec3(*up), focal, self.lights, self.weights, self.radii,
                               self.glass, wp.from_torch(opaque[index]), wp.from_torch(image[index])], device=self.device)
        return image
