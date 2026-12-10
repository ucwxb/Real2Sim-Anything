import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from r2s_newton.workflows import provider
from r2s_newton.workflows.visual_review import review_rendered


class OpticalMaterialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.candidate = self.root / "round"
        self.candidate.mkdir()
        self.manifest = self.root / "visual-assets.json"
        self.manifest.write_text(json.dumps({"visor": {"mode": "mesh"}, "panel": {"mode": "mesh"},
                                             "base": {"mode": "source_color"}}))
        self.source = {"frames": 21, "videos": {"side": self.root / "source.mp4"}}
        self.proposal = {"rgb_gain": [1, 1, 1], "reason": "etched wall blurs the grid",
                         "roughness": .72, "opacity": .94,
                         "surface_evidence": [{"view": "side", "frame": 4, "wall_cue": "grid diffuses"}]}

    def review(self, assets):
        with patch("r2s_newton.workflows.sources.sheet", return_value="image"), \
                patch.object(provider, "request", return_value={"assets": assets}) as request:
            changed = review_rendered(self.root, self.candidate, self.source, self.root, 1)
        return changed, request.call_count

    def test_initially_opaque_mesh_and_cached_replay(self):
        changed, calls = self.review({"panel": self.proposal})
        self.assertEqual((changed, calls), (True, 1))
        data = json.loads(self.manifest.read_text())
        self.assertEqual(data["panel"]["roughness"], .72)
        self.assertEqual(data["visor"], {"mode": "mesh"})
        self.assertEqual(self.review({})[1], 0)

    def test_uncertain_surface_preserves_material(self):
        self.assertEqual(self.review({}), (False, 1))

    def test_rejects_missing_evidence_wrong_source_frames_and_unbound_surfaces(self):
        for name, updates in (("panel", {"surface_evidence": []}),
                              ("panel", {"surface_evidence": [{"view": "side", "frame": 2, "wall_cue": "blur"}]}),
                              ("visor", {"opacity": 2}), ("base", {})):
            with self.subTest(name=name, updates=updates), self.assertRaises(provider.ReplyValidationError):
                self.review({name: self.proposal | updates})
