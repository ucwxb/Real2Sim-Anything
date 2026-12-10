"""Register image-generated rigid visuals against calibrated collision proxies."""

import json

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
import trimesh

from .sam_embodiedgen import file_digest
from .physics_modeling import kind
from .usd_assets import asset_bounds


def fitted_vertices(mesh, spec, axis):
    vertices = np.asarray(mesh.vertices)
    centered = vertices - vertices.mean(axis=0)
    _, _, rotation = np.linalg.svd(centered, full_matrices=False)
    low, high = asset_bounds(spec | {"position_m": [0,0,0], "rotation_rad": [0,0,0]})
    if axis == "long":
        aligned = centered @ rotation[[1, 2, 0]].T
    elif axis == "gltf_y":
        aligned = centered[:, [0, 2, 1]] * [1, -1, 1]
    elif axis == "bounds":
        descending = np.argsort(-(high-low), kind="stable")
        aligned = np.empty_like(centered)
        aligned[:, descending] = centered @ rotation.T
        if np.linalg.det(rotation.T[:, np.argsort(descending)]) < 0:
            aligned[:, descending[-1]] *= -1
    else:
        raise ValueError(f"Unknown mesh alignment {axis}")
    extent = np.ptp(aligned, axis=0)
    if np.any(extent <= 1e-6):
        raise ValueError("Degenerate visual mesh")
    if axis == "long" and extent[2] < 4 * max(extent[:2]):
        raise ValueError("Generated pen loses its thin aspect ratio")
    if axis == "long":
        # The pen clip marks the wider cap end, opposite the writing tip.
        end_level = .12 * extent[2]
        upper = aligned[aligned[:, 2] > aligned[:, 2].max()-end_level, :2]
        lower = aligned[aligned[:, 2] < aligned[:, 2].min()+end_level, :2]
        if np.ptp(upper, axis=0).max() < np.ptp(lower, axis=0).max():
            aligned[:, 1:] *= -1
    return (aligned - aligned.min(axis=0)) / extent * (high-low) + low


def cup_opening_height(points, faces):
    """Intersect the centerline with the surface and return its highest hit."""
    tri = points[faces]
    a, b, c = np.moveaxis(tri, 1, 0)
    u, v = b-a, c-a
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    q = center-a
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    usable = np.abs(det) > 1e-12
    u, v, q, a, det = (arr[usable] for arr in (u, v, q, a, det))
    alpha = (q[:, 0]*v[:, 1]-q[:, 1]*v[:, 0])/det
    beta = (u[:, 0]*q[:, 1]-u[:, 1]*q[:, 0])/det
    hit = (alpha >= -1e-6) & (beta >= -1e-6) & (alpha+beta <= 1+1e-6)
    if not np.any(hit):
        return None
    height = a[:, 2]+alpha*u[:, 2]+beta*v[:, 2]
    return float((height[hit].max()-points[:,2].min()) / np.ptp(points[:,2]))


def bind_visual_optics(surface, record):
    """Apply reviewed optical properties to a generated visual, preserving its physical proxy."""
    if "opacity" in record or "roughness" in record:
        stage = surface.GetPrim().GetStage()
        opacity = record.get("opacity", 1.0)
        if not 0 <= opacity <= 1 or not 0 <= record.get("roughness", 0.5) <= 1:
            raise ValueError("Optical material values must lie in [0, 1]")
        surface.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([opacity])
        material = UsdShade.Material.Define(stage, "/Asset/GeneratedVisualMaterial")
        reader = UsdShade.Shader.Define(stage, "/Asset/GeneratedVisualMaterial/Colors")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        shader = UsdShade.Shader.Define(stage, "/Asset/GeneratedVisualMaterial/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        if "roughness" in record:
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(record["roughness"])
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)


def add_visual(layer, spec, path, record):
    if kind(spec) != "rigid":
        raise ValueError(f"Generated visual requires a rigid asset: {spec['id']}")
    if file_digest(path) != record["sha256"]:
        raise ValueError(f"The bound visual mesh changed: {path.name}")
    # Use scene graph transforms, including the GLB orientation.
    mesh = trimesh.load_scene(path, process=False).to_mesh()
    colors = mesh.visual.to_color().vertex_colors if mesh.visual.kind == "texture" else mesh.visual.vertex_colors
    faces = np.asarray(mesh.faces)
    if (not len(faces) or not np.isfinite(mesh.vertices).all() or colors.shape != (len(mesh.vertices),4)
            or not mesh.visual.defined):
        raise ValueError(f"Invalid colored GLB for {spec['id']}")
    vertices = fitted_vertices(mesh, spec, record["axis"])
    if record.get("open_cup"):
        obstruction = cup_opening_height(vertices, faces)
        if obstruction is None or obstruction > .8:
            raise ValueError("Generated cup lacks a verified open mouth and bottom")
    stage = Usd.Stage.Open(str(layer))
    for prim in stage.GetDefaultPrim().GetChildren():
        if prim.GetName().startswith("part_"):
            UsdGeom.Imageable(prim).MakeInvisible()
    surface = UsdGeom.Mesh.Define(stage, "/Asset/GeneratedVisual")
    surface.CreatePointsAttr(vertices.tolist())
    surface.CreateFaceVertexCountsAttr([3]*len(faces))
    surface.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    surface.CreateSubdivisionSchemeAttr("none")
    surface.CreateDoubleSidedAttr(True)
    gain = np.asarray(record.get("rgb_gain", [1, 1, 1]), dtype=float)
    if gain.shape != (3,) or not np.isfinite(gain).all() or np.any((gain < .65) | (gain > 1.45)):
        raise ValueError("Invalid reviewed RGB gain")
    surface.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(np.clip(colors[:, :3]*gain/255, 0, 1).tolist())
    bind_visual_optics(surface, record)
    surface.GetPrim().SetCustomDataByKey("r2s:visualMeshSha256", record["sha256"])
    stage.GetRootLayer().Save()


def bind_source_color(layer, rgb, weight):
    rgb = np.asarray(rgb, dtype=float)
    if rgb.shape != (3,) or not np.isfinite(rgb).all() or not np.all((0 <= rgb) & (rgb <= 1)):
        raise ValueError("Invalid color measured from the source")
    if not 0 <= weight <= 1:
        raise ValueError("Invalid source-color weight")
    stage = Usd.Stage.Open(str(layer))
    for prim in stage.GetDefaultPrim().GetChildren():
        if not prim.GetName().startswith("part_"):
            continue
        geom = UsdGeom.Gprim(prim)
        value = geom.GetDisplayColorAttr().Get()
        if not value:
            continue
        color = Gf.Vec3f(*((1-weight)*np.asarray(value[0])+weight*rgb))
        geom.CreateDisplayColorAttr([color])
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        shader = material.ComputeSurfaceSource()[0] if material else None
        if shader and shader.GetInput("diffuseColor"):
            shader.GetInput("diffuseColor").Set(color)
    stage.GetRootLayer().Save()


def apply_visual_assets(solution, scene_root, assets):
    manifest = scene_root / "visual-assets.json"
    if not manifest.is_file():
        return
    records = json.loads(manifest.read_text())
    asset_root = scene_root.resolve()
    for name, record in records.items():
        layer = solution/"assets"/(name+".usda")
        if record.get("mode") == "source_color":
            bind_source_color(layer, record["rgb"], record["weight"])
            continue
        mesh = (asset_root / record["file"]).resolve()
        if not mesh.is_relative_to(asset_root) or mesh.suffix != ".glb":
            raise ValueError(f"Invalid generated mesh path for {name}")
        add_visual(layer, assets[name], mesh, record)
