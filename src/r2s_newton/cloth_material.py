"""Bind portable cloth shading to rest coordinates for a deforming mesh."""
from pathlib import Path

import numpy as np

from .contract import read_json


def bind_terry(stage, mesh, rest_xyz, directory):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    directory = Path(directory).resolve(strict=True)
    config = read_json(directory/"material.json")
    origin,span = np.asarray(config["origin_xy_m"]),np.asarray(config["span_xy_m"])
    if (config["schema"]!="terry_uv_v1" or origin.shape!=(2,) or span.shape!=(2,)
            or not np.isfinite(np.r_[origin,span]).all() or np.any(span<=0.)):
        raise ValueError("Invalid cloth UV material")
    uv = (np.asarray(rest_xyz)[:,:2]-origin)/span
    if np.any(uv<-.005) or np.any(uv>1.005):
        raise ValueError("Cloth material was not baked for this rest geometry")
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
    st.Set([Gf.Vec2f(*sample) for sample in np.clip(uv,0.,1.)])
    mat = UsdShade.Material.Define(stage,mesh.GetPath().AppendChild("TerryMaterial"))

    def shader(name, shader_id):
        node = UsdShade.Shader.Define(stage,mat.GetPath().AppendChild(name))
        node.CreateIdAttr(shader_id)
        return node

    reader = shader("Coordinates","UsdPrimvarReader_float2")
    reader.CreateInput("varname",Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result",Sdf.ValueTypeNames.Float2)
    surface = shader("Surface","UsdPreviewSurface")
    surface.CreateInput("metallic",Sdf.ValueTypeNames.Float).Set(0.)
    surface.CreateInput("ior",Sdf.ValueTypeNames.Float).Set(1.42)
    for name,filename,space,channel,target,value_type in (
            ("Albedo","albedo.png","sRGB","rgb","diffuseColor",Sdf.ValueTypeNames.Color3f),
            ("Normal","normal.png","raw","rgb","normal",Sdf.ValueTypeNames.Normal3f),
            ("Roughness","roughness.png","raw","r","roughness",Sdf.ValueTypeNames.Float)):
        file = directory/filename
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"Missing cloth texture {filename}")
        sampler = shader(name,"UsdUVTexture")
        sampler.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file)))
        sampler.CreateInput("sourceColorSpace",Sdf.ValueTypeNames.Token).Set(space)
        for axis in ("wrapS","wrapT"):
            sampler.CreateInput(axis,Sdf.ValueTypeNames.Token).Set("clamp")
        sampler.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),"result")
        if target=="normal":
            sampler.CreateInput("scale",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
            sampler.CreateInput("bias",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
        sampler.CreateOutput(channel,Sdf.ValueTypeNames.Float3 if channel=="rgb" else Sdf.ValueTypeNames.Float)
        surface.CreateInput(target,value_type).ConnectToSource(sampler.ConnectableAPI(),channel)
    surface.CreateOutput("surface",Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),"surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
