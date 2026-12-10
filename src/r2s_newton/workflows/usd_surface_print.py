"""Package a registered photograph of a planar printed face with its USD asset."""
import hashlib
import json
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from r2s_newton.contract import digest, relative_file


def source_record(root, assets):
    path = root / "surface-print.json"
    if not path.is_file():
        return
    record = json.loads(path.read_text())
    if record["source"] != digest(json.loads((root / "input.json").read_text())):
        return
    name = record["asset"]
    if name not in assets:
        return
    parts = assets[name]["parts"]
    if not 0 <= record["part"] < len(parts):
        return
    face = parts[record["part"]]
    if face["shape"] != "box" or face.get("rotation_rad", [0, 0, 0]) != [0, 0, 0]:
        return
    if not np.allclose(face["size"], record["half_extents_m"], rtol=0, atol=1e-7):
        return
    return record


def bound(root, folder, assets):
    """Check that this particular replay includes the registered surface image."""
    record = source_record(root, assets)
    if record is None:
        return True
    receipt = folder / "surface-print.json"
    texture = folder / "assets" / (record["asset"] + "-print.png")
    return (receipt.is_file() and json.loads(receipt.read_text()) == record
            and texture.is_file() and hashlib.sha256(texture.read_bytes()).hexdigest() == record["image_sha256"])


def add_recorded_print(folder, root, assets):
    record = source_record(root, assets)
    if record is None:
        return
    name = record["asset"]
    face = assets[name]["parts"][record["part"]]
    image = relative_file(root, record["image"])
    if hashlib.sha256(image.read_bytes()).hexdigest() != record["image_sha256"]:
        raise ValueError("The recorded surface image differs from its source registration")
    directory = folder / "assets"
    destination = directory / (name + "-print.png")
    shutil.copyfile(image, destination)
    stage = Usd.Stage.Open(str((directory / (name + ".usda")).resolve()))
    mesh = UsdGeom.Mesh.Define(stage, "/Asset/RecordedPrint")
    sx, sy, sz = face["size"]
    ox, oy, oz = face["offset_m"]
    z = oz + sz + record["surface_offset_m"]
    mesh.CreatePointsAttr([(ox-sx, oy-sy, z), (ox+sx, oy-sy, z),
                           (ox+sx, oy+sy, z), (ox-sx, oy+sy, z)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(*uv) for uv in ((0,0), (1,0), (1,1), (0,1))])
    mat = UsdShade.Material.Define(stage, "/Asset/Materials/RecordedPrint")
    def shader(name, shader_id):
        node = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild(name))
        node.CreateIdAttr(shader_id)
        return node
    reader = shader("Coordinates", "UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = shader("Texture", "UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + destination.name))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface = shader("Surface", "UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.65)
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    (folder / "surface-print.json").write_text(json.dumps(record, indent=2) + "\n")
