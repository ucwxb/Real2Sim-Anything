import json
from pathlib import Path
import shutil
import tempfile
import unittest

from real2sim import Pipeline
from r2s_newton.render_backend import settings


class RendererTests(unittest.TestCase):
    def test_rtx_is_the_default_and_spatial_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline(tmp)
            self.assertEqual(pipe.renderer, "rtx")
            self.assertIsNone(pipe.spatialrt_dir)
            with self.assertRaises(ValueError):
                settings("spatialrt", Path(tmp) / "missing")
            with self.assertRaises(ValueError):
                settings("unknown")

    def test_usd_edit_checks_the_declared_bounds(self):
        from real2sim.refinement import change, layers
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "solution"
            sample = Path(__file__).resolve().parents[1] / "examples/ball_drop"
            shutil.copytree(sample / "solution", dest)
            schema = json.loads((sample / "refine.json").read_text())["parameters"]
            with self.assertRaises(ValueError):
                change(dest, schema, "initial_center_m", [0, 0, 0.8])
            change(dest, schema, "initial_center_m", [0, 0, 0.35])
            stages, params = layers(dest, schema)
            self.assertEqual(params["initial_center_m"][1], [0, 0, 0.35])
