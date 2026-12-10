import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from pxr import Usd, UsdPhysics
import trimesh

from r2s_newton.workflows.native_gallery import mesh_for
from r2s_newton.workflows.usd_assets import write_asset
from r2s_newton.workflows.usd_surface_print import add_recorded_print
from r2s_newton.compiler import closure
from r2s_newton.contract import digest


class RecordedPrintTest(unittest.TestCase):
    def test_relative_texture_and_uv_survive_usd_and_glb(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            solution = root / "solution"
            directory = solution / "assets"
            directory.mkdir(parents=True)
            pixels = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [50, 50, 50]]], dtype=np.uint8)
            image = root / "print.png"
            Image.fromarray(pixels).save(image)
            (root / "input.json").write_text('{"scene": "package"}')
            half = [.05, .02, .008]
            asset = dict(id="package", dynamic=True, parts=[dict(shape="box", size=half, offset_m=[0, 0, 0],
                         rotation_rad=[0, 0, 0], rgb=[.3, .3, .3])])
            record = dict(asset="package", source=digest({"scene": "package"}), part=0, half_extents_m=half,
                          surface_offset_m=.0002, image=image.name, image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            (root / "surface-print.json").write_text(json.dumps(record))
            write_asset(directory, asset)
            add_recorded_print(solution, root, {"package": asset})
            file = directory / "package.usda"
            self.assertIn("assets/package-print.png", closure(file, solution))
            stage = Usd.Stage.Open(str(file))
            self.assertEqual([str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)],
                             ["/Asset/part_0"])
            mesh = mesh_for(stage.GetPrimAtPath("/Asset/RecordedPrint"))
            glb = trimesh.Scene(mesh).export(file_type="glb")
            scene = trimesh.load(io.BytesIO(glb), file_type="glb", force="scene", process=False)
            rendered = next(iter(scene.geometry.values()))
            np.testing.assert_array_equal(rendered.visual.material.baseColorTexture, pixels)
            np.testing.assert_array_equal(rendered.visual.uv, [[0,0],[1,0],[1,1],[0,1]])
