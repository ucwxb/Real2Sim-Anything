"""Small standard-library client for a live Newton task."""

import argparse
import base64
import json
import os
from pathlib import Path
import urllib.request
from uuid import uuid4


class Client:
    def __init__(self, endpoint=None, timeout=920):
        self.endpoint = (endpoint or os.environ.get("ROBOENV_ENDPOINT", "http://sim:8000")).rstrip("/")
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.timeout = timeout

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        request = urllib.request.Request(self.endpoint + path, data=data,
                                         headers={"Content-Type": "application/json"})
        with self.http.open(request, timeout=self.timeout) as response:
            return json.load(response)

    def describe(self):
        return self.request("/describe")

    def observe(self):
        return self.request("/observe")["observation"]

    def step_chunk(self, actions, *, observation=None, request_id=None):
        obs = observation if observation is not None else self.observe()
        return self.request("/step", {"request_id": request_id or uuid4().hex,
                                      "episode_id": obs["episode_id"], "expected_step_index": obs["step_index"],
                                      "actions": [list(action) for action in actions]})

    def step(self, action, *, repeat=1, observation=None):
        if type(repeat) is not int or repeat < 1:
            raise ValueError("repeat must be positive")
        return self.step_chunk([action] * repeat, observation=observation)

    def finish(self):
        return self.request("/finish", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe")
    observe = commands.add_parser("observe")
    observe.add_argument("--images", type=Path)
    step = commands.add_parser("step")
    step.add_argument("--action", required=True)
    step.add_argument("--repeat", type=int, default=1)
    chunk = commands.add_parser("step-chunk")
    chunk.add_argument("--file", type=Path, required=True)
    commands.add_parser("finish")
    args = parser.parse_args()
    client = Client()
    if args.command == "describe":
        result = client.describe()
    elif args.command == "finish":
        result = client.finish()
    elif args.command == "observe":
        result = client.observe()
        if args.images:
            args.images.mkdir(parents=True, exist_ok=True)
        for name, frame in result.pop("rgb").items():
            # Camera names are validated by the task exporter.
            if args.images:
                (args.images / (name + ".png")).write_bytes(base64.b64decode(frame["png_base64"]))
    else:
        response = (client.step(json.loads(args.action), repeat=args.repeat) if args.command == "step"
                    else client.step_chunk(json.loads(args.file.read_text())))
        result = response["observation"]
        result.pop("rgb")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
