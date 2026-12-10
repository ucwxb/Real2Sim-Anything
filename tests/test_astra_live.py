import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from r2s_newton.workflows import astra_live as live


class LivePolicyTests(unittest.TestCase):
    def test_feedback_changes_next_command(self):
        class Client:
            def __init__(self):
                self.index = 0

            def describe(self):
                return dict(episode_id="episode", max_steps=4, control_dt_s=.1,
                            action=dict(kind="joint_position_target", joints=[
                                dict(name="joint", lower=-1., upper=1.)]))

            def observe(self):
                return dict(episode_id="episode", step_index=self.index, done=self.index == 4,
                            joint_positions=[self.index / 10], joint_velocities=[0], rgb={"camera": {}})

            def step_chunk(self, actions, observation, request_id):
                assert observation["step_index"] == self.index
                self.index += len(actions)
                return {"observation": self.observe()}

            def finish(self):
                return self.index

        replies = []
        for seq, target in enumerate([1., -.2], start=1):
            action = json.dumps(dict(target=[target], steps=2))
            replies.append(({"output": [{"type":"message","content":[{"type":"output_text","text":action}]}]},str(seq)))
        with tempfile.TemporaryDirectory() as tmp, patch.object(live, "observation_images", return_value={}), \
                patch.object(live.astra_recording, "submit", side_effect=replies) as submit:
            path = Path(tmp)
            self.assertEqual(live.drive(Client(), path, "Move", 3, {}, "test", "medium"), 4)
            self.assertEqual(submit.call_count, 2)
            # Start the next segment at the newly observed position (.2) after slip.
            self.assertEqual(live.read(path/"action-02.json")["actions"], [[0.], [-.2]])
            self.assertEqual(live.read(path/"decisions.json")[-1]["end_step"], 4)

    def test_invalid_actions(self):
        for action in (dict(target=[float("nan")],steps=1), dict(target=[2.],steps=1),
                       dict(target=[0.],steps=4), dict(target=[],steps=1)):
            with self.subTest(action=action), self.assertRaises(ValueError):
                live.commands(action, {"joint_positions":[0.]}, [dict(name="j",lower=-1,upper=1)], 3)

    def test_reasoning_tokens_without_encrypted_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            row = dict(n=1,status=200,usage={"output_tokens_details":{"reasoning_tokens":42}})
            (path/"index.jsonl").write_text(json.dumps(row))
            (path/"0001.response.json").write_text(json.dumps({"output":[{"type":"reasoning","summary":[]}]}))
            totals = live.usage(path)
            self.assertEqual(totals["reasoning_tokens"],42)
            self.assertEqual(totals["responses_with_encrypted_reasoning"],0)
