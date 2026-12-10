import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from r2s_newton.spatialrt_material import ClothTexture


class ClothTextureTests(unittest.TestCase):
    def test_deformation_preserves_texture_and_transports_mapped_normal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.fromarray(
                np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], np.uint8)
            ).save(root / "rgb.png")
            Image.new("RGB", (2, 2), (255, 128, 128)).save(root / "normal.png")
            points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
            texture = ClothTexture(
                points[:, :2],
                [[0, 1, 2]],
                dict(diffuseColor=root / "rgb.png", normal=root / "normal.png"),
                divisions=2,
            )
            vertices, normals = texture.deform(points)
            self.assertEqual(len(texture.indices), 4)
            np.testing.assert_allclose(texture.rgb[0], [0, 0, 1])
            self.assertTrue((normals[:, 0] > 0.99).all())
            rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            moved, new_normals = texture.deform(points @ rotation + 3)
            np.testing.assert_allclose(moved, vertices @ rotation + 3)
            np.testing.assert_allclose(new_normals, normals @ rotation, atol=1e-6)


class RigidMaterialTests(unittest.TestCase):
    def test_indexed_vertex_color_and_preview_opacity_survive_binding(self):
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from r2s_newton.spatialrt_camera import _rigid_surface

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Cup")
        prim = mesh.GetPrim()
        pv = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        pv.Set([(0, 1, 0), (1, 0, 0)])
        pv.SetIndices([0, 1, 0])
        material = UsdShade.Material.Define(stage, "/Cup/Material")
        shader = UsdShade.Shader.Define(stage, "/Cup/Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.34)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.2)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        _, _, colors, roughness, opacity = _rigid_surface(prim, np.eye(3), np.array([[0, 1, 2]]))
        np.testing.assert_array_equal(colors, [[0, 1, 0], [1, 0, 0], [0, 1, 0]])
        self.assertAlmostEqual(roughness, 0.2)
        self.assertAlmostEqual(opacity, 0.34)
