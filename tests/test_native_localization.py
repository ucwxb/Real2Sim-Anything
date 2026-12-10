import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from r2s_newton.workflows.native_localization import check


class SingleFrameTest(unittest.TestCase):
    def test_blind_read_keeps_original_and_checks_the_second_location(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"source").mkdir()
            (root/"source/surface-print.json").write_text('{"asset":"package"}')
            (root/"physics.json").write_text('{"compiled_key":"scene"}')
            view = "exterior_1_left"
            question = [dict(body="package", frame=1, views=[dict(view=view, pinch_side="right")])]
            original = {"center":[.1,.4], "pinch":[.1,.4]}
            measurements = {"rows":[dict(body="package", frame=1, views={view:original})]}
            source = dict(width=100, height=80)
            visible = dict(pixels=30, bounds_xyxy=[48,50,52,56])
            for name, observed, expected in [
                    ("identified", [.5,.66], [.5,.66]), ("wrong", [.75,.2], None)]:
                folder = root/name
                folder.mkdir()
                with patch("r2s_newton.workflows.native_localization.triangles", return_value=(0,0,0)), \
                        patch("r2s_newton.workflows.native_localization.visible_pixels", return_value=visible), \
                        patch("r2s_newton.workflows.native_localization.cv2.VideoCapture") as camera, \
                        patch("r2s_newton.workflows.native_localization.provider.request", return_value={
                            "center":observed, "pinch":observed}) as request:
                    camera.return_value.read.return_value = True, np.zeros((80,100,3), dtype=np.uint8)
                    reviewed, issues = check(folder, root, question, measurements, source, root, 1)
                    self.assertEqual(reviewed["rows"][0]["views"][view]["center"], expected)
                    self.assertEqual(issues[0]["confirmed"], expected is not None)
                    self.assertEqual(issues[0]["original"]["center"], [.1,.4])
                    check(folder, root, question, measurements, source, root, 1)
                    self.assertEqual(request.call_count, 1)
                    self.assertNotIn(str(visible["bounds_xyxy"]), request.call_args.args[2])
                    self.assertEqual(measurements["rows"][0]["views"][view], original)
                    self.assertIn("1/exterior_1_left", json.loads((folder/"blind-native-locations.json").read_text())["checked"])
