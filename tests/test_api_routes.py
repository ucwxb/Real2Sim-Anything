import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from r2s_newton.workflows import api_routes, astra_recording, provider


class APIRouteTests(unittest.TestCase):
    def test_http_rollout_chat_judge_messages(self):
        traffic = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                traffic.append((self.path, self.headers, wire))
                if self.path.endswith("/chat/completions"):
                    reply = {
                        "id": "a",
                        "model": "policy",
                        "choices": [
                            {"message": {"content": '{"target":[0],"steps":1}'}, "finish_reason": "stop"}
                        ],
                        "usage": {
                            "prompt_tokens": 31,
                            "completion_tokens": 9,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                    }
                else:
                    reply = {
                        "id": "j",
                        "model": "judge",
                        "stop_reason": "tool_use",
                        "content": [
                            {"type": "tool_use", "name": "submit_result", "input": {"verdict": "pass"}}
                        ],
                        "usage": {
                            "input_tokens": 13,
                            "output_tokens": 9,
                            "cache_read_input_tokens": 5,
                            "cache_creation_input_tokens": 2,
                        },
                    }
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as endpoint,
            tempfile.TemporaryDirectory() as temp,
        ):
            thread = threading.Thread(target=endpoint.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(temp)
                config = root / "routes.toml"
                base = f"http://127.0.0.1:{endpoint.server_port}/v1"
                config.write_text(f"""[roles]
rollout="policy"
judge="review"
[providers.policy]
protocol="chat"
key_env="POLICY_TEST_KEY"
model="policy"
base_url="{base}"
[providers.review]
protocol="messages"
key_env="JUDGE_TEST_KEY"
model="judge"
base_url="{base}"
""")
                with patch.dict(
                    os.environ,
                    {
                        "POLICY_TEST_KEY": "policy-fixture",
                        "JUDGE_TEST_KEY": "judge-fixture",
                        "R2S_API_CONFIG": str(config),
                    },
                ):
                    proxy = api_routes.profile(config, "rollout")
                    result, _ = astra_recording.submit(
                        root / "policy", root, "Move", {"left": b"image"}, model="policy", proxy=proxy
                    )
                    self.assertEqual(astra_recording.action_json(result)["steps"], 1)
                    self.assertEqual(result["usage"]["input_tokens_details"]["cached_tokens"], 4)
                    self.assertEqual(
                        provider.request(
                            root, "oracle", "judge", {"left": b"image"}, response_schema={"type": "object"}
                        ),
                        {"verdict": "pass"},
                    )
                    item = json.loads(next((root / "usage").glob("*.json")).read_bytes())
                    self.assertEqual(item["usage"]["input_tokens"], 20)
                    self.assertEqual(item["usage"]["input_tokens_details"]["cache_write_tokens"], 2)
                    self.assertEqual(traffic[0][0], "/v1/chat/completions")
                    self.assertEqual(traffic[1][0], "/v1/messages")
                    self.assertEqual(traffic[0][1]["Authorization"], "Bearer policy-fixture")
                    self.assertEqual(traffic[1][1]["x-api-key"], "judge-fixture")
                    self.assertIsNone(traffic[1][1].get("Authorization"))
                    self.assertTrue(
                        traffic[0][2]["messages"][-1]["content"][-1]["image_url"]["url"].startswith(
                            "data:image/jpeg"
                        )
                    )
                    self.assertEqual(
                        traffic[1][2]["messages"][-1]["content"][-1]["source"]["media_type"], "image/jpeg"
                    )
            finally:
                endpoint.shutdown()
                thread.join()

    def test_missing_usage_and_truncation(self):
        row = api_routes.normalize(
            "chat", {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
        )
        self.assertEqual(row["status"], "incomplete")
        self.assertIsNone(row["usage"])
