import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from r2s_newton.workflows.astra_parallel import run


class ParallelBatchTests(unittest.TestCase):
    def test_resume_preserves_paid_and_partial_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sim = root / "task/environment/sim"
            sim.mkdir(parents=True)
            (sim / "Dockerfile").touch()
            catalog = root / "scenes.json"
            catalog.write_text(json.dumps([dict(id="pick", task="pick_task", compiledKey="key",
                                                directory=str(root / "task"))]))
            opts = argparse.Namespace(scene=["pick"], catalog=catalog, out=root / "batch", gpus=[0],
                                      astra_episodes=2, project_oracle_limits=[], spatialrt=None, slots_per_gpu=1,
                                      max_turns=16, resume=False)

            def collect(args):
                args.out.mkdir()
                if args.out.name.endswith("01"):
                    raise RuntimeError("incomplete episode")
                verifier = args.out / "verifier"
                verifier.mkdir()
                (verifier / "eval_record.json").write_text('{"status":"PASS"}')
                return "PASS"

            with patch("r2s_newton.workflows.astra_parallel.collect", side_effect=collect) as submit:
                self.assertEqual(run(opts), 1)
                self.assertEqual(submit.call_count, 3)
                opts.resume = True
                self.assertEqual(run(opts), 1)
                self.assertEqual(submit.call_count, 3)
                opts.max_turns += 1
                with self.assertRaises(ValueError):
                    run(opts)
