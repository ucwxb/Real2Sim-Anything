import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from r2s_newton.contract import digest, file_digest, inventory
from r2s_newton.recorded_render import prepare
from r2s_newton.spatialrt_cache import recording_key, recording_stage
from real2sim import Pipeline


class RecordedCameraTests(unittest.TestCase):
    def test_both_renderers_resolve_the_same_camera_scene_and_particle_states(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            delivery, evidence = root / "delivery", root / "replay"
            delivery.mkdir()
            (evidence / "source").mkdir(parents=True)
            spec = json.dumps({"evidence": {"particle_scene": "fluid.json"}})
            for folder in (delivery, evidence / "source"):
                (folder / "task_spec.json").write_text(spec)
            (delivery / "scene.usda").write_text("#usda 1.0\n")
            (delivery / "fluid.json").write_text("{}")
            (evidence / "render_trajectory.npz").write_bytes(b"body states")
            (evidence / "scene-particle-trajectory.npz").write_bytes(b"water states")
            (evidence / "native_replay.json").write_text(json.dumps(
                {"solver": "newton-steel", "source_digest": digest(inventory(delivery))}))
            work = root / "snapshot"
            key, _ = prepare(delivery, evidence, work)
            self.assertEqual(key, recording_key(work))
            self.assertEqual(recording_stage(work).read_bytes(), (delivery / "scene.usda").read_bytes())
            receipt = json.loads((work / "recording.json").read_text())
            self.assertEqual(receipt["particle_trajectory_sha256"], file_digest(evidence / "scene-particle-trajectory.npz"))
            (delivery / "fluid.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "differs"):
                prepare(delivery, evidence, root / "changed")

    def test_explicit_backend_replaces_sensor_capture_even_with_cpu_physics(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            delivery, checkout = root / "delivery", root / "SpatialRT"
            delivery.mkdir()
            (delivery / "task_spec.json").write_text("{}")
            (checkout / "spatialrt/ops").mkdir(parents=True)
            (checkout / "spatialrt/ops/splitspace.py").touch()
            for backend in ("rtx", "spatialrt"):
                with self.subTest(backend=backend):
                    run = root / backend
                    pipe = Pipeline(run, renderer=backend, spatialrt_dir=checkout)
                    (run / "replay").mkdir()
                    videos = run / "rendered"
                    videos.mkdir()
                    (videos / "front.mp4").write_bytes(backend.encode())
                    (videos / "camera-backend.json").write_text('{"videos":["front.mp4"]}')
                    with patch("r2s_newton.steel_replay.replay", return_value={}) as solve, \
                            patch.object(pipe, "render_recorded", return_value=videos) as render:
                        receipt = pipe.replay_recorded(delivery, device="cpu", gpu=2)
                    self.assertEqual(receipt["renderer"], backend)
                    solve.assert_called_once_with(delivery, run / "replay", "cpu", None, sensor_capture=False)
                    render.assert_called_once_with(delivery, evidence=run / "replay", gpu=2)
                    self.assertEqual((run / "replay/front.mp4").read_bytes(), backend.encode())

    def test_original_compiled_archive_layout(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "solver-metrics.json").write_text('{"compiled_key":"original"}')
            self.assertEqual(recording_key(root), "original")
            self.assertEqual(recording_stage(root), root / "assembly.usda")
