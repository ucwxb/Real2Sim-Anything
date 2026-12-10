import unittest

from pxr import Sdf, Usd, UsdGeom, UsdShade
from r2s_newton.visual_optics import apply_reviewed_optics


class OpticsReplayTests(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        mat = UsdShade.Material.Define(self.stage, "/Shared")
        source = UsdShade.Shader.Define(self.stage, "/Shared/Surface")
        source.CreateIdAttr("UsdPreviewSurface")
        source.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        source.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(.25)
        mat.CreateSurfaceOutput().ConnectToSource(source.ConnectableAPI(), "surface")
        for name in ("/Window", "/Lens"):
            mesh = UsdGeom.Mesh.Define(self.stage, name)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    def value(self, path):
        binding = UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(path))
        material = binding.ComputeBoundMaterial()[0]
        return material.ComputeSurfaceSource()[0].GetInput("opacity").Get()

    def test_experiment_isolates_shared_shader_and_preserves_saved_scene(self):
        before = self.stage.GetRootLayer().ExportToString()
        apply_reviewed_optics(self.stage, {"/Window": {"opacity": .75, "roughness": .6}})
        self.assertEqual(self.value("/Window"), .75)
        self.assertEqual(self.value("/Lens"), .25)
        self.assertEqual(before, self.stage.GetRootLayer().ExportToString())

    def test_only_unit_interval_optical_fields_accepted(self):
        for row in ({"opacity": float("nan")}, {"mass": 1}, {"roughness": True}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                apply_reviewed_optics(self.stage, {"/Lens": row})
