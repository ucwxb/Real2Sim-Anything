import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest

import numpy as np

from real2sim import Pipeline
from r2s_newton.host import ROOT
from r2s_newton.interactive import Session


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/ball_drop"


class InteractiveHarborTests(unittest.TestCase):
    def test_action_chunk_advances_only_once_and_preserves_client_index(self):
        session = Session({"steps": 4, "control_stride": 2, "physics_hz": 240, "cameras": {}})
        session.register({"path": "/World/Robot", "dofs": ["joint"]}, ["/World/J"],
                         np.array([[-1, 1]]))
        applied = []

        def simulate():
            for index in range(3):
                def joints():
                    return np.array(applied[-1] if applied else [0.]), np.array([0.])

                command = session.boundary(index, joints, lambda i: {}, final=index == 2)
                if command is not None:
                    applied.append(command)
            with session.condition:
                session.result = {"control_steps": len(applied)}
                session.condition.notify_all()

        with ThreadPoolExecutor(max_workers=1) as executor:
            worker = executor.submit(simulate)
            try:
                with session.condition:
                    self.assertTrue(session.condition.wait_for(lambda: session.observation is not None, timeout=3))
                request = dict(episode_id=session.episode, expected_step_index=0,
                               request_id="batch-1", actions=[[.5], [.75]])
                with self.assertRaisesRegex(ValueError, "Invalid command"):
                    session.step(request | {"actions": [[2]]})
                result = session.step(request)
                self.assertEqual(result["observation"]["step_index"], 2)
                self.assertIs(session.step(request), result)
                with self.assertRaisesRegex(ValueError, "Stale action"):
                    session.step(request | {"request_id": "batch-2"})
                self.assertTrue(result["observation"]["done"])
                self.assertEqual(session.finish()["step_index"], 2)
                self.assertEqual(applied, [[.5], [.75]])
            finally:
                with session.condition:
                    session.finishing = True
                    session.condition.notify_all()
            worker.result(timeout=3)

    def test_export_isolates_scene_verifier_and_reference_targets(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            source = folder/"scene"
            shutil.copytree(EXAMPLE/"solution", source)
            spec_path = source/"task_spec.json"
            spec = json.loads(spec_path.read_text())
            spec.update(robots=[{"path": "/World/Robot", "dofs": ["joint"], "initial": [0.]}],
                        steps=2, control_stride=1, controls="targets.json")
            spec_path.write_text(json.dumps(spec))
            (source/"targets.json").write_text("[[0.0], [0.1]]")
            out = Pipeline(folder).export(source, EXAMPLE/"verify.py", interactive=True,
                                          instruction=EXAMPLE/"instruction.md")
            config = tomllib.loads((out/"task.toml").read_text())
            self.assertEqual(config["artifacts"], [{"source": "/data/rollout", "service": "sim"}])
            self.assertEqual(config["verifier"]["environment_mode"], "separate")
            root = out/"environment"
            self.assertEqual((root/".dockerignore").read_text(), "sim/\n")
            self.assertNotIn("COPY .", (root/"Dockerfile").read_text())
            self.assertTrue((root/"sim/delivery/scene.usda").is_file())
            self.assertEqual(json.loads((out/"solution/actions.json").read_text()), [[0.0], [0.1]])
            self.assertTrue((out/"tests/verifier/verify.py").is_file())
            self.assertIn("/data/rollout /logs/verifier", (out/"tests/test.sh").read_text())
            grader_dockerfile = (out/"tests/Dockerfile").read_text()
            self.assertIn("COPY test.sh task_spec.json /tests/", grader_dockerfile)
            self.assertIn("COPY verifier /tests/verifier", grader_dockerfile)
            self.assertIn(
                "CMD test -x /isaac-sim/python.sh && test -x /tests/test.sh", grader_dockerfile,
            )
