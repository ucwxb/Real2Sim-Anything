"""End-to-end recorded controls and native camera test in the Steel environment."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


class NativeRecordedReplayTests(unittest.TestCase):
    def test_slider_reaches_target_and_renders_without_mujoco(self):
        try:
            steel_available = version("newton") == "1.9.0"
        except PackageNotFoundError:
            steel_available = False
        if not steel_available or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("Requires the steel extra and FFmpeg")
        root = Path(__file__).resolve().parents[1]
        source = root / "examples/slider"
        script = """import json, runpy, sys
from pathlib import Path
sys.modules.update(mujoco=None, mujoco_warp=None)
from real2sim import Pipeline
source, out = map(Path, sys.argv[1:])
replay = Pipeline(out).replay_recorded(source)
grade = runpy.run_path(str(source / 'verify.py'))['evaluate'](out / 'replay')
print(json.dumps([replay, grade]))
"""
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PXR_WORK_THREAD_LIMIT="1", OPENBLAS_NUM_THREADS="1",
                       CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root / "src"))
            finished = subprocess.run([sys.executable, "-c", script, str(source), tmp],
                                      env=env, capture_output=True, text=True)
            self.assertEqual(finished.returncode, 0, finished.stderr)
            replay, grade = json.loads(finished.stdout.splitlines()[-1])
            self.assertEqual(grade["verdict"], "success")
            self.assertEqual(replay["physics_steps"], 480)
            video = Path(tmp) / "replay/front.mp4"
            count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                             "-show_entries", "stream=nb_frames", "-of", "csv=p=0",
                                             str(video)], text=True)
            self.assertEqual(int(count), 31)
