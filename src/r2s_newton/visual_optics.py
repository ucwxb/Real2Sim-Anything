"""Read-only appearance experiments on a sealed rigid-body recording."""
from pxr import Sdf, UsdGeom, UsdShade


def apply_reviewed_optics(stage, edits):
    if not isinstance(edits, dict) or not edits:
        raise ValueError("Expected optical values keyed by visible mesh prim path")
    stage.SetEditTarget(stage.GetSessionLayer())
    for path, values in edits.items():
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        if not mesh or not isinstance(values, dict) or not values or values.keys() - {"opacity", "roughness"}:
            raise ValueError(f"Invalid mesh or optical property at {path}")
        material, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
        shader = material.ComputeSurfaceSource()[0] if material else None
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            raise ValueError(f"Expected a USD Preview Surface for {path}")
        # A shared material also belongs to other meshes. Isolate the edited binding.
        local_path = mesh.GetPath().AppendChild("ReviewedOpticalMaterial")
        isolated = UsdShade.Material.Define(stage, local_path)
        isolated.GetPrim().GetSpecializes().AddSpecialize(material.GetPath())
        rel = shader.GetPath().MakeRelativePath(material.GetPath())
        isolated_shader = UsdShade.Shader(stage.GetPrimAtPath(local_path.AppendPath(rel)))
        if not isolated_shader:
            raise ValueError(f"Material does not contain the surface shader at {path}")
        for key, value in values.items():
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {key} at {path}")
            inp = isolated_shader.CreateInput(key, Sdf.ValueTypeNames.Float)
            inp.DisconnectSource()
            inp.Set(value)
            if key == "opacity":
                mesh.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([value])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(isolated)
