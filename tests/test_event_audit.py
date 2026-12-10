import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

from r2s_newton.workflows.qualification import audit


class SourceEventAuditTests(unittest.TestCase):
    def test_named_contact_and_frozen_image_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml = """<mujoco><worldbody>
              <camera name="head" pos="0 0 1" fovy="60"/>
              <body name="asset_cup"><geom type="sphere" size=".05"/></body>
              <body name="asset_other" pos=".3 0 0"><geom type="sphere" size=".03"/></body>
              <body name="gripper_l_inner_link5" pos="-.01 0 .25"/>
              <body name="gripper_l_outer_link5" pos=".01 0 .25"/>
            </worldbody></mujoco>"""
            (root / "scene.xml").write_text(xml)
            src = dict(frames=7, fps=10, height=240, width=320, videos={"head": None})
            obs = dict(view="head", center=[0.5, 0.5], pinch_side="left", pinch=[0.5, 0.5])
            row = dict(event_index=0, frame=5, body="cup", hand="left", outcome="settled", observations=[obs])
            poses = np.zeros((7, 2, 7))
            poses[:, :, 3] = 1
            contacts = np.zeros((7, 2, 2), bool)
            contacts[5, 1, 0] = True  # Correct target, wrong side.
            contacts[5, 0, 1] = True  # Correct side, wrong target.
            contacts[0, 0, 0] = True  # Correct pair, wrong time.

            def evaluate():
                np.savez(
                    root / "robot_trajectory.npz",
                    time=np.arange(7) / 10,
                    q=np.zeros((7, 0)),
                    object_names=["cup", "other"],
                    object_poses=poses,
                    named_gripper_contact=contacts,
                )
                return audit(root, src, {"checks": [row]})

            self.assertFalse(evaluate()["passed"])
            contacts[5, 0, 0] = True
            self.assertTrue(evaluate()["passed"])
            obs["center"] = [0.20, 0.20]
            self.assertFalse(evaluate()["passed"])
            obs["center"] = [0.5, 0.5]
            row["outcome"] = "unsupported"
            self.assertFalse(evaluate()["passed"])


if __name__ == "__main__":
    unittest.main()
