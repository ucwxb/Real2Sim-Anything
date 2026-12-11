"""Serve one reset Newton episode and seal evidence from the actions actually executed."""

import argparse
import base64
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import threading
import traceback
from uuid import uuid4

from .contract import checked_compiled, digest, write_json


def encode_png(image):
    from PIL import Image
    with BytesIO() as encoded:
        Image.fromarray(image).save(encoded, "PNG")
        return encoded.getvalue()


@dataclass
class StepReceipt:
    signature: str
    response: dict | None = None


class Session:
    def __init__(self, spec):
        self.spec = spec
        self.horizon = spec["steps"] // spec["control_stride"]
        self.interval = spec["control_stride"] / spec["physics_hz"]
        self.episode = uuid4().hex
        self.condition = threading.Condition()
        self.joints = []
        self.observation = None
        self.actions = deque()
        self.request = None
        self.responses = {}
        self.finishing = False
        self.result = None
        self.failed = False

    def register(self, robot, paths, limits):
        for name, path, (lower, upper) in zip(robot["dofs"], paths, limits, strict=True):
            low, high = float(lower), float(upper)
            self.joints.append(dict(name=robot["path"] + "/" + name, usd_path=path,
                                    lower=low if math.isfinite(low) else None,
                                    upper=high if math.isfinite(high) else None))

    def capture(self, stage, runtime, cameras, state, camera_tracks, render_stride, refresh_particles=None):
        from pxr import Gf, UsdGeom, UsdPhysics

        from .render import make_capture

        for joint in self.joints:
            prim = stage.GetPrimAtPath(joint.pop("usd_path"))
            joint["unit"] = "m" if prim and prim.IsA(UsdPhysics.PrismaticJoint) else "rad"
        self.observation_backend = "rtx"
        if os.environ.get("R2S_POLICY_CAMERA") == "spatialrt":
            capsule = os.environ.get("R2S_SPATIALRT_CAPSULE")
            if not capsule:
                raise ValueError("SpatialRT policy observations require a baked scene capsule")
            from .spatialrt_camera import SpatialRTCameras
            if refresh_particles:
                refresh_particles()
            camera = SpatialRTCameras(stage, runtime.model.body_label, cameras,capsule=capsule)
            self.observation_backend = "spatialrt-capsule"
            def observe_spatialrt(index):
                if refresh_particles:
                    refresh_particles()
                frame = index * self.spec["control_stride"] // render_stride
                overrides = {name: track[min(frame,len(track)-1)] for name,track in camera_tracks.items()}
                views = camera.render(runtime.state_0.body_q.numpy()[None], overrides)
                return {name: encode_png(batch[0]) for name,batch in views.items()}

            observe_spatialrt.close = lambda: None
            return observe_spatialrt
        transforms = {}
        for name, track in camera_tracks.items():
            xform = UsdGeom.Xformable(stage.GetPrimAtPath(cameras[name][0]))
            xform.ClearXformOpOrder()
            transforms[name] = (xform.AddTransformOp(opSuffix="liveCamera"), track)
        snap, frames = make_capture(stage, runtime, cameras, state)
        frames.update({name: deque(maxlen=1) for name in cameras})

        def observe(index):
            frame = index * self.spec["control_stride"] // render_stride
            for transform, track in transforms.values():
                transform.Set(Gf.Matrix4d(track[min(frame, len(track) - 1)].T.tolist()))
            before = runtime.simulation_step_count
            if refresh_particles is not None:
                refresh_particles()
            snap()
            if runtime.simulation_step_count != before:
                raise RuntimeError("Live observation advanced Newton physics")
            return {name: encode_png(values[-1]) for name, values in frames.items()}

        observe.close = snap.close
        return observe

    def boundary(self, index, read_joints, capture, *, final=False):
        with self.condition:
            if self.actions:
                return self.actions.popleft()
        positions, velocities = read_joints()
        rgb = capture(index)
        with self.condition:
            self.observation = dict(episode_id=self.episode, step_index=index,
                                    simulation_time_s=index * self.interval, done=final,
                                    joint_positions=positions.tolist(), joint_velocities=velocities.tolist(),
                                    rgb={name: {"png_base64": base64.b64encode(image).decode("ascii")}
                                         for name, image in rgb.items()})
            if self.request is not None:
                self.request.response = {"observation": self.observation}
                self.request = None
            self.condition.notify_all()
            self.condition.wait_for(lambda: self.actions or self.finishing)
            return self.actions.popleft() if self.actions else None

    def describe(self):
        return dict(api="real2sim-newton/interactive-1", episode_id=self.episode,
                    max_steps=self.horizon, control_dt_s=self.interval,
                    observation_backend=getattr(self, "observation_backend", "rtx"),
                    cameras=list(self.spec["cameras"]), action=dict(kind="joint_position_target",
                                                                    joints=self.joints))

    def step(self, body):
        if not isinstance(body, dict):
            raise ValueError("Expected a step request object")
        request, actions = body.get("request_id"), body.get("actions")
        if not isinstance(request, str) or not 1 <= len(request) <= 80:
            raise ValueError("A request_id up to 80 characters is required")
        if not isinstance(actions, list) or not 1 <= len(actions) <= 256:
            raise ValueError("Supply one to 256 actions")
        if body.get("episode_id") != self.episode or type(body.get("expected_step_index")) is not int:
            raise ValueError("Required episode_id or expected_step_index is invalid")
        for action in actions:
            if not isinstance(action, list) or len(action) != len(self.joints):
                raise ValueError("Action width differs from the declared joint order")
            for x, joint in zip(action, self.joints, strict=True):
                low, high = joint["lower"], joint["upper"]
                if (type(x) not in (int, float) or abs(x) > 1e6 or not math.isfinite(x)
                        or low is not None and x < low - 1e-6
                        or high is not None and x > high + 1e-6):
                    raise ValueError(f"Invalid command for {joint['name']}")
        signature = digest(body)
        with self.condition:
            receipt = self.responses.get(request)
            if receipt is None:
                if not self.observation or self.request is not None or self.finishing or self.failed:
                    raise ValueError("Episode is busy or closed")
                index = self.observation["step_index"]
                if body["expected_step_index"] != index or index + len(actions) > self.horizon:
                    raise ValueError("Stale action or action chunk exceeds the episode horizon")
                receipt = self.responses[request] = StepReceipt(signature)
                self.request = receipt
                self.actions.extend(actions)
                self.condition.notify_all()
            elif receipt.signature != signature:
                raise ValueError("A request_id can only be retried with the same body")
            if not self.condition.wait_for(lambda: receipt.response is not None or self.failed, timeout=600):
                raise RuntimeError("Timed out waiting for Newton")
            if self.failed:
                raise RuntimeError("Newton episode failed")
            # Keep the latest retry receipt without retaining every camera image in a long episode.
            if len(self.responses) > 2:
                for old in tuple(self.responses)[:-2]:
                    del self.responses[old]
            return receipt.response

    def finish(self):
        with self.condition:
            if self.observation is None or self.request is not None:
                raise ValueError("Wait for the current observation before finishing")
            self.finishing = True
            self.condition.notify_all()
            if not self.condition.wait_for(lambda: self.result is not None, timeout=900):
                raise RuntimeError("Timed out sealing evidence")
            if self.failed:
                raise RuntimeError("Newton episode failed")
            return {"episode_id": self.episode, "step_index": self.result["control_steps"], "finished": True}


def handler(session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if self.path != "/health":
                super().log_message(format, *args)

        def reply(self, status, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            with session.condition:
                if not session.observation or session.failed:
                    status, payload = 503, {"error": "Newton session unavailable"}
                elif self.path == "/health":
                    status, payload = 200, {"ready": True}
                elif self.path == "/describe":
                    status, payload = 200, session.describe()
                elif self.path == "/observe":
                    status, payload = 200, {"observation": session.observation}
                else:
                    status, payload = 404, {"error": "Unknown route"}
            self.reply(status, payload)

        def do_POST(self):
            try:
                if self.path == "/step":
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 1048576:
                        raise ValueError("Invalid request size")
                    result = session.step(json.loads(self.rfile.read(size)))
                elif self.path == "/finish":
                    result = session.finish()
                else:
                    self.reply(404, {"error": "Unknown route"})
                    return
            except ValueError as error:
                self.reply(400, {"error": str(error)})
            except RuntimeError as error:
                self.reply(503, {"error": str(error)})
            else:
                self.reply(200, result)

    return Handler


def serve(compiled, output, port):
    from .replay import replay

    inputs = checked_compiled(compiled)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Interactive evidence requires a fresh directory")
    evidence = output / "evidence"
    evidence.mkdir()
    session = Session(inputs["inputs"]["task"])
    server = ThreadingHTTPServer(("0.0.0.0", port), handler(session))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        replay(compiled, evidence, None, online=session)
        receipt = dict(episode_id=session.episode, control_steps=session.observation["step_index"],
                       compiled_key=inputs["key"], program_digest=digest(inputs["inputs"]["program"]),
                       status="complete" if (evidence / "physics.json").is_file() else "too_short")
    except Exception as error:
        traceback.print_exc()
        receipt = dict(status="infrastructure_failure", error=str(error))
    write_json(output / "result.json", receipt)
    with session.condition:
        session.result = receipt
        session.failed = receipt["status"] == "infrastructure_failure"
        session.condition.notify_all()
    # Keep the sidecar available until Harbor has collected /data/rollout.
    threading.Event().wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    serve(**vars(parser.parse_args()))
