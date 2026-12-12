from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from pxr import Usd, UsdPhysics
from r2s_newton.workflows.material_priors import LIQUIDS, SOLIDS, TEXTILES, ranges, seed_asset
from r2s_newton.workflows.usd_assets import write_asset


class MaterialPriors(unittest.TestCase):
    def review(self, profile, **extra):
        return dict(profile=profile, uncertainty="unmeasured", evidence=[], **extra)

    def test_mixed_parts_reach_usd(self):
        cube = dict(shape="box", size=[.1]*3, offset_m=[0]*3, rotation_rad=[0]*3, rgb=[.6]*3)
        asset = dict(id="pot", dynamic=True, position_m=[0]*3, rotation_rad=[0]*3,
                     parts=[dict(cube, material_profile="steel", density_basis="effective_proxy", density=410),
                            dict(cube, material_profile="wood")])
        seed_asset(asset, self.review("mixed", components={"body": "steel", "handle": "wood"}))
        with TemporaryDirectory() as directory:
            write_asset(directory, asset)
            stage = Usd.Stage.Open(str(Path(directory) / "pot.usda"))
            baseline = json.loads(stage.GetDefaultPrim().GetAttribute("r2s:materialPrior").Get())
            self.assertEqual(baseline["components"]["handle"], "wood")
            for index, density in enumerate([410, 650]):
                part = stage.GetPrimAtPath(f"/Asset/part_{index}")
                self.assertEqual(UsdPhysics.MassAPI(part).GetDensityAttr().Get(), density)
            phys = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/Asset/Materials/part_1"))
            self.assertAlmostEqual(phys.GetDynamicFrictionAttr().Get(), .45)

    def test_liquid_preserves_fill_and_unknown_preserves_parameters(self):
        asset = {"physics": {"parameters": {"initial_volume_ml": 125, "viscosity_pa_s": .6}}}
        seed_asset(asset, self.review("unknown"))
        self.assertEqual(asset["physics"]["parameters"]["viscosity_pa_s"], .6)
        seed_asset(asset, self.review("cooking_oil"))
        self.assertEqual(asset["physics"]["parameters"],
                         dict(initial_volume_ml=125, viscosity_pa_s=.08, density_kg_m3=920))

    def test_catalog_intervals(self):
        for profile in (*SOLIDS, *LIQUIDS, *TEXTILES):
            for low, start, high in ranges(profile).values():
                self.assertTrue(0 < low <= start <= high, profile)
