from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from r2s_newton.workflows import background


class BackgroundPipelineTests(unittest.TestCase):
    def test_retryable_stage_resumes_without_a_new_background_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {"stages": [{
                "name": "review",
                "argv": ["{python}", "-c",
                         "import sys; from pathlib import Path; marker=Path(r'{out}/replay'); "
                         "seen=marker.exists(); marker.write_text('complete replay'); "
                         f"sys.exit(0 if seen else {background.RETRY_EXIT})"],
                "outputs": ["{out}/replay"],
            }]}
            background.save(root / background.PLAN, background.resolve_plan(plan, root))

            def wait(delay):
                state = background.read(root / background.STATUS)
                self.assertEqual(state["status"], "retry_wait")
                self.assertEqual(state["retry_in_seconds"], delay)

            with patch.object(background.time, "sleep", side_effect=wait) as sleep:
                self.assertEqual(background.run(root), 0)
            self.assertEqual(sleep.call_count, 1)
            self.assertEqual(background.read(root / "background-stages/review.json")["attempt"], 2)

    def test_resume_reuses_completed_stages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stages = [
                {"name": "acquire", "argv": ["{python}", "-c",
                 "from pathlib import Path; f=Path(r'{out}/input'); f.write_text(f.read_text()+'a' if f.exists() else 'a')"],
                 "outputs": ["{out}/input"]},
                {"name": "replay", "argv": ["{python}", "-c",
                 "from pathlib import Path; p=Path(r'{out}'); f=p/'attempt'; existed=f.exists(); f.touch(); "
                 "assert existed; (p/'result').write_text('complete')"], "outputs": ["{out}/result"]},
            ]
            background.save(root / background.PLAN, background.resolve_plan({"stages": stages}, root))
            self.assertEqual(background.run(root), 1)
            self.assertEqual(background.read(root / background.STATUS)["stage"], "replay")
            self.assertEqual(background.run(root), 0)
            self.assertEqual((root / "input").read_text(), "a")
            self.assertEqual(background.read(root / "background-stages/replay.json")["attempt"], 2)
            self.assertEqual(background.read(root / background.STATUS)["status"], "complete")

    def test_missing_output_fails_even_when_child_exits_successfully(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {"stages": [{"name": "render", "argv": ["{python}", "-c", "pass"], "outputs": ["{out}/video.mp4"]}]}
            background.save(root / background.PLAN, background.resolve_plan(plan, root))
            self.assertEqual(background.run(root), 1)
            self.assertEqual(background.read(root / background.STATUS)["missing_outputs"], [str(root / "video.mp4")])

    def test_asset_campaign_uses_full_scene_entry_point(self):
        config = {"scenes": [{"scene": "droid_fold", "kind": "deformable"}]}
        root = Path("/tmp/background-cloth")
        value = background.asset_campaign_plan(config, root, Path("/example/gallery"), 2, 10)
        stage, = value["stages"]
        self.assertIn("r2s_newton.workflows.asset_campaign", stage["argv"])
        self.assertIn("/example/gallery", stage["argv"])
        self.assertEqual(stage["outputs"], [str(root / "embodiedgen/droid_fold/asset-comparison.json")])
