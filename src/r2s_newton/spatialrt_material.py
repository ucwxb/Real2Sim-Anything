"""Sample USD cloth textures in rest UV space and transport normals with deformation."""

import numpy as np
from PIL import Image
from pxr import UsdGeom, UsdShade


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


class ClothTexture:
    def __init__(self, uv, faces, textures, divisions=6):
        self.faces = np.asarray(faces)
        self.uv_tri = uv[self.faces]
        grid = [(i, j) for i in range(divisions + 1) for j in range(divisions + 1 - i)]
        lookup = {ij: k for k, ij in enumerate(grid)}
        self.weights = np.array(
            [(1 - (i + j) / divisions, i / divisions, j / divisions) for i, j in grid], dtype="f"
        )
        pieces = []
        for i, j in grid:
            if i + j < divisions:
                pieces.append([lookup[i, j], lookup[i + 1, j], lookup[i, j + 1]])
            if i + j < divisions - 1:
                pieces.append([lookup[i + 1, j], lookup[i + 1, j + 1], lookup[i, j + 1]])
        self.indices = (np.arange(len(faces))[:, None, None] * len(grid) + pieces).reshape(-1, 3)
        uv = (self.weights @ self.uv_tri).reshape(-1, 2).clip(0, 1)

        def sample(path):
            with Image.open(path) as img:
                # Prefilter to the UV footprint of a render vertex before interpolation.
                edges = (self.uv_tri - np.roll(self.uv_tri, 1, axis=1)) * img.size
                footprint = max(1.0, np.median(np.linalg.norm(edges, axis=2)) / divisions)
                size = tuple(max(1, round(length / footprint)) for length in img.size)
                img = np.asarray(img.convert("RGB").resize(size, Image.Resampling.BOX), dtype="f") / 255.0
            y = (1 - uv[:, 1]) * (img.shape[0] - 1)
            x = uv[:, 0] * (img.shape[1] - 1)
            x0 = x.astype(int)
            y0 = y.astype(int)
            x1 = np.minimum(x0 + 1, img.shape[1] - 1)
            y1 = np.minimum(y0 + 1, img.shape[0] - 1)
            dx = (x - x0)[:, None]
            dy = (y - y0)[:, None]
            return (
                (img[y0, x0] * (1 - dx) + img[y0, x1] * dx) * (1 - dy)
                + (img[y1, x0] * (1 - dx) + img[y1, x1] * dx) * dy
            ).astype("f")

        rgb = sample(textures["diffuseColor"])
        self.rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        self.normal = sample(textures["normal"]) * 2 - 1 if "normal" in textures else None
        self.rough = sample(textures["roughness"])[:, 0] if "roughness" in textures else None

    def deform(self, points):
        tri = points[self.faces]
        vertices = (self.weights @ tri).reshape(-1, 3)
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        n = _unit(np.cross(a, b))
        if self.normal is None:
            return vertices, np.repeat(n, len(self.weights), axis=0)
        u, v = self.uv_tri[:, 1] - self.uv_tri[:, 0], self.uv_tri[:, 2] - self.uv_tri[:, 0]
        det = np.sign(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])[:, None]
        t = _unit((a * v[:, 1, None] - b * u[:, 1, None]) * det)
        basis = np.stack([t, np.cross(n, t) * det, n], axis=1)
        normals = self.normal.reshape(len(tri), -1, 3) @ basis
        return vertices, _unit(normals.reshape(-1, 3))


def cloth_texture(prim, faces):
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not mat:
        return None
    surf, _, _ = mat.ComputeSurfaceSource()
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not surf or not st or st.GetInterpolation() != "vertex":
        return None
    paths = {}
    for channel in ("diffuseColor", "normal", "roughness"):
        inp = surf.GetInput(channel)
        source = inp.GetConnectedSource() if inp else None
        if source:
            tex = UsdShade.Shader(source[0].GetPrim())
            asset = tex.GetInput("file").Get() if tex.GetIdAttr().Get() == "UsdUVTexture" else None
            if asset:
                paths[channel] = asset.resolvedPath or asset.path
    return (
        ClothTexture(np.asarray(st.ComputeFlattened()), faces, paths) if "diffuseColor" in paths else None
    )
