from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from r2s_newton.spatialrt_comparison import compare, video_spec


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class ComparisonTests(unittest.TestCase):
    def test_compares_scaled_views_without_resampling_or_truncation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            evidence, frames = root / "rtx", root / "spatial"
            (evidence / "source").mkdir(parents=True)
            cameras = {"front": ["/Front", 24, 12], "hand": ["/Hand", 16, 16]}
            (evidence / "source/task_spec.json").write_text(json.dumps({"cameras": cameras, "render_fps": 15}))
            (evidence / "solver-metrics.json").write_text('{"compiled_key":"abc"}')
            (evidence / "render_trajectory.npz").write_bytes(b"trajectory")
            (evidence / "visual-replay.json").write_text('{"render_scale":2,"optical_edits":{}}')
            for name, (_, w, h) in cameras.items():
                size = (2*w, 2*h)
                folder = frames / name
                folder.mkdir(parents=True)
                for i in range(3):
                    Image.new("RGB", size, (40*i, 50, 60)).save(folder / f"{i:06}.png")
                subprocess.run(["ffmpeg", "-v", "error", "-framerate", "15", "-i", str(folder / "%06d.png"),
                                "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p",
                                str(evidence / (name+".mp4"))], check=True)
            (frames / "render.json").write_text(json.dumps(dict(
                backend="spatialrt-capsule", compiled_key="abc", frames=3, views=2, render_scale=2,
                trajectory_sha256=hashlib.sha256(b"trajectory").hexdigest())))
            out = root / "video.mp4"
            compare(evidence, frames, out)
            self.assertEqual(video_spec(out), (80, 64, 3, Fraction(15)))
            receipt_path = frames / "render.json"
            receipt = json.loads(receipt_path.read_text())
            receipt_path.write_text(json.dumps(receipt | {"probe_spacing_m": 0.09}))
            with self.assertRaisesRegex(ValueError, "Rebake"):
                compare(evidence, frames, out)
            receipt_path.write_text(json.dumps(receipt | {"probe_spacing_m": 0.025}))
            (frames / "hand/000001.png").unlink()
            with self.assertRaisesRegex(ValueError, "Missing SpatialRT frames"):
                compare(evidence, frames, out)
            self.assertEqual(video_spec(out)[2], 3)
