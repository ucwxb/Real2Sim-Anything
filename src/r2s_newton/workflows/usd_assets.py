"""Author one portable USD physics asset per model-produced metric description."""
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from .physics_modeling import fluid_grid, kind as physics_kind, validate_asset
from .scene import ident, part_opacity


def set_pose(prim, xyz, angles):
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    q = Rotation.from_euler("XYZ", angles).as_quat()
    xform.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))


def part_path(asset, index, root="/Asset"):
    if physics_kind(asset) == "hinge":
        root += "/Moving" if index in asset["physics"]["moving_parts"] else "/Base"
    return f"{root}/part_{index}"


def set_hinge_world_frame(stage, path, asset):
    model = asset["physics"]
    joint = UsdPhysics.RevoluteJoint.Get(stage, path + "/Hinge")
    rest = Rotation.from_euler("XYZ", asset["rotation_rad"])
    axis = np.array(model["axis"], dtype=float)
    axis /= np.linalg.norm(axis)
    local, _ = Rotation.align_vectors(axis[None, :], [[1., 0., 0.]])
    x, y, z, w = local.as_quat()
    joint.GetLocalRot0Attr().Set(Gf.Quatf(w, x, y, z))
    joint.GetLocalRot1Attr().Set(Gf.Quatf(w, x, y, z))
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(*model["pivot_m"]))
    joint.GetLocalPos1Attr().Set(Gf.Vec3f(*model["pivot_m"]))
    anchor = UsdPhysics.FixedJoint.Get(stage, path + "/Anchor")
    x, y, z, w = rest.as_quat()
    anchor.GetLocalRot0Attr().Set(Gf.Quatf(w, x, y, z))
    anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*asset["position_m"]))


def write_particle_geometry(stage, asset):
    model = asset["physics"]
    if physics_kind(asset) == "deformable":
        surface = UsdGeom.Mesh.Define(stage, "/Asset/RestSurface")
        surface.CreatePointsAttr(model["vertices_m"])
        surface.CreateFaceVertexCountsAttr([3]*len(model["triangles"]))
        surface.CreateFaceVertexIndicesAttr([i for triangle in model["triangles"] for i in triangle])
        surface.CreateSubdivisionSchemeAttr("none")
        surface.CreateDoubleSidedAttr(True)
    else:
        low, high, counts = fluid_grid(model)
        axes = [lo+(np.arange(n)+.5)*(hi-lo)/n for lo, hi, n in zip(low, high, counts)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        seeds = UsdGeom.Points.Define(stage, "/Asset/InitialParticles")
        seeds.CreatePointsAttr(points.tolist())
        diameter = min((high-low)/counts)
        seeds.CreateWidthsAttr([float(diameter)])
        seeds.SetWidthsInterpolation("constant")
        mass = model["parameters"]["initial_volume_ml"]*1e-6*model["parameters"]["density_kg_m3"]/len(points)
        seeds.GetPrim().CreateAttribute("r2s:particleMassKg", Sdf.ValueTypeNames.Double).Set(mass)
    stage.GetDefaultPrim().SetCustomDataByKey("r2s:physicsKind", physics_kind(asset))
    stage.GetRootLayer().Save()


def write_asset(folder, spec, *, collision_parts=None):
    name = ident(spec["id"])
    stage = Usd.Stage.CreateNew(str(Path(folder) / (name + ".usda")))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    if "material_prior" in spec:
        root.CreateAttribute("r2s:materialPrior", Sdf.ValueTypeNames.String).Set(
            json.dumps(spec["material_prior"], ensure_ascii=False, sort_keys=True))

    representation = physics_kind(spec)
    if representation != "rigid":
        validate_asset(spec, representation)
    if representation in ("deformable", "fluid"):
        write_particle_geometry(stage, spec)
        return
    if representation == "hinge":
        UsdPhysics.ArticulationRootAPI.Apply(root)
        base = UsdGeom.Xform.Define(stage, "/Asset/Base").GetPrim()
        moving = UsdGeom.Xform.Define(stage, "/Asset/Moving").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(base)
        UsdPhysics.RigidBodyAPI.Apply(moving)
        anchor = UsdPhysics.FixedJoint.Define(stage, "/Asset/Anchor")
        anchor.CreateBody1Rel().SetTargets([base.GetPath()])
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Hinge")
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([moving.GetPath()])
        joint.CreateAxisAttr("X")
        joint.CreateLowerLimitAttr(spec["physics"]["limits_deg"][0])
        joint.CreateUpperLimitAttr(spec["physics"]["limits_deg"][1])
        joint.CreateCollisionEnabledAttr(True)
        set_hinge_world_frame(stage, "/Asset", spec | {"position_m": [0, 0, 0], "rotation_rad": [0, 0, 0]})
    elif spec["dynamic"]:
        UsdPhysics.RigidBodyAPI.Apply(root)
    for n, part in enumerate(spec["parts"]):
        path = part_path(spec, n)
        shape, size = part["shape"], part["size"]
        scale = None
        if shape == "box":
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(2)
            scale = size
        elif shape in ("ellipsoid", "sphere"):
            geom = UsdGeom.Sphere.Define(stage, path)
            geom.CreateRadiusAttr(1 if shape == "ellipsoid" else size[0])
            if shape == "ellipsoid":
                # Mesh collision preserves all three radii in the Newton importer.
                import trimesh
                mesh = trimesh.creation.icosphere(subdivisions=2)
                stage.RemovePrim(path)
                geom = UsdGeom.Mesh.Define(stage, path)
                geom.CreatePointsAttr((mesh.vertices * np.asarray(size)).tolist())
                geom.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
                geom.CreateFaceVertexIndicesAttr(mesh.faces.ravel().tolist())
                geom.CreateSubdivisionSchemeAttr("none")
                UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
        else:
            schema = {"cylinder": UsdGeom.Cylinder, "capsule": UsdGeom.Capsule}[shape]
            geom = schema.Define(stage, path)
            geom.CreateAxisAttr("Z")
            geom.CreateRadiusAttr(size[0])
            geom.CreateHeightAttr(2 * size[1])
        prim = geom.GetPrim()
        if "material_profile" in part:
            prim.CreateAttribute("r2s:materialProfile", Sdf.ValueTypeNames.Token).Set(part["material_profile"])
        set_pose(prim, part["offset_m"], part["rotation_rad"])
        if scale is not None:
            geom.AddScaleOp().Set(Gf.Vec3f(*scale))
        geom.CreateDisplayColorAttr([Gf.Vec3f(*part["rgb"])])
        physical = collision_parts is None or n in collision_parts
        if physical:
            UsdPhysics.CollisionAPI.Apply(prim)
        if spec["dynamic"] and physical:
            UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(float(part.get("density", 600)))
        mat = UsdShade.Material.Define(stage, f"/Asset/Materials/part_{n}")
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        friction = float(part.get("friction", [.8])[0])
        physics.CreateDynamicFrictionAttr(friction)
        physics.CreateStaticFrictionAttr(friction)
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        if physical:
            binding.Bind(mat, materialPurpose="physics")
        opacity = part_opacity(part)
        if opacity < 1 or "metallic" in part:
            if opacity < 1:
                geom.CreateDisplayOpacityAttr([opacity])
            surface = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
            surface.CreateIdAttr("UsdPreviewSurface")
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*part["rgb"]))
            surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
            if "metallic" in part:
                for key in ("metallic","roughness"):
                    value=float(part[key])
                    if not 0.<=value<=1.:
                        raise ValueError("USD metallic and roughness must lie in [0,1]")
                    surface.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
            surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
            binding.Bind(mat)
    stage.GetRootLayer().Save()


def missing_opacity_bindings(solution, assets):
    """Verify the composed surface that RTX receives for each authored translucent part."""
    missing = []
    stage = None
    for name, asset in assets.items():
        for index, part in enumerate(asset["parts"]):
            opacity = part_opacity(part)
            if opacity == 1:
                continue
            if stage is None:
                stage = Usd.Stage.Open(str((solution/"scene.usda").resolve()))
            from .egodex_wearable import asset_path
            path = part_path(asset, index, asset_path(asset))
            prim = stage.GetPrimAtPath(path)
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0] if prim else None
            shader = material.ComputeSurfaceSource()[0] if material else None
            value = shader.GetInput("opacity").Get() if shader and shader.GetInput("opacity") else None
            if value is None or not np.isclose(value, opacity, rtol=0, atol=1e-6):
                missing.append(path)
    return missing


def lowest_point(kind, extents, up):
    """Return a point of the local convex primitive with minimum world height."""
    size = np.asarray(extents)
    if kind == "box":
        return -np.sign(np.where(np.abs(up) < 1e-10, 0., up)) * size
    if kind == "ellipsoid":
        return -size**2 * up / np.linalg.norm(size * up)
    if kind == "sphere":
        return -size[0] * up
    axial = np.array([0., 0., -np.sign(up[2]) * size[1]])
    if kind == "capsule":
        return axial - size[0] * up
    length = np.linalg.norm(up[:2])
    if kind == "cylinder" and length > 1e-10:
        axial[:2] = -size[0] * up[:2] / length
    return axial


def initial_support_overlaps(assets):
    """Find measured intrusions into the flat tops of fixed supports at frame zero."""
    fixed, moving = [], []
    up = np.array([0., 0., 1.])
    for asset in assets.values():
        if asset.get("wrist_attachment"):
            continue
        root = Rotation.from_euler("XYZ", asset["rotation_rad"])
        for index, part in enumerate(asset["parts"]):
            kind, size = part["shape"], part["size"]
            center = np.asarray(asset["position_m"]) + root.apply(part["offset_m"])
            rotation = root * Rotation.from_euler("XYZ", part["rotation_rad"])
            dynamic = asset["dynamic"] and (physics_kind(asset) != "hinge" or index in asset["physics"]["moving_parts"])
            if dynamic:
                low = center + rotation.apply(lowest_point(kind, size, rotation.inv().apply(up)))
                moving.append((asset["id"], index, center, low))
            elif kind in ("cylinder", "box") and abs(rotation.as_matrix()[2, 2]) >= .99999:
                footprint = size[0] if kind == "cylinder" else min(size[:2])
                if footprint >= .015 and size[-1] <= footprint:
                    fixed.append((asset["id"], index, kind, center, rotation, size))
    deepest = {}
    for name, part, center, low in moving:
        for support, index, kind, origin, orientation, size in fixed:
            depth = origin[2] + size[-1] - low[2]
            # A part wholly below the slab or an object approaching from below is not resting on it.
            if depth <= .0001 or origin[2] >= center[2] or 2 * center[2] - low[2] <= origin[2] - size[-1]:
                continue
            xy = orientation.inv().apply(low - origin)[:2]
            within = np.linalg.norm(xy) <= size[0] if kind == "cylinder" else np.all(np.abs(xy) <= size[:2])
            key = name, support
            if within and depth > deepest.get(key, {}).get("overlap_m", 0.):
                deepest[key] = dict(body=name, part=part, support=support, support_part=index,
                                    bottom_z_m=round(float(low[2]), 5), support_top_z_m=round(float(origin[2]+size[-1]), 5),
                                    overlap_m=round(float(depth), 5))
    return list(deepest.values())


def asset_bounds(asset):
    """Aligned bounds of the same solid primitives used to author the USD asset."""
    axes = np.eye(3)
    world = Rotation.from_euler("XYZ", asset["rotation_rad"])
    lows, highs = [], []
    for part in asset["parts"]:
        rotation = world * Rotation.from_euler("XYZ", part["rotation_rad"])
        center = asset["position_m"] + world.apply(part["offset_m"])
        radius = [-up @ rotation.apply(lowest_point(part["shape"], part["size"], rotation.inv().apply(up)))
                  for up in axes]
        lows.append(center-radius)
        highs.append(center+radius)
    return np.min(lows,axis=0), np.max(highs,axis=0)
