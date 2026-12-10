"""Review sealed multi-camera rollout evidence with the configured visual judge."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess

from . import api_routes, provider
from .astra_recording import reserve_request

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail", "uncertain"]},
        "observations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "observations"],
    "additionalProperties": False,
}


def review(out, route, instruction=None):
    if not route:
        raise ValueError("No judge API profile selected")
    record = out / "verifier/eval_record.json"
    physical = json.loads(record.read_bytes())
    evidence = out / "rollout/evidence"
    spec = json.loads((evidence / "source/task_spec.json").read_bytes())
    task = instruction or json.loads((out / "scene.json").read_bytes()).get("instruction")
    if not task:
        raise ValueError(
            "Archived episode lacks a task instruction; supply its original --instruction-file"
        )

    root = out / "visual-review"
    root.mkdir(exist_ok=True, mode=0o700)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        final = root / "verdict.json"
        identity = api_routes.identity(route)
        if final.exists():
            old = json.loads(final.read_bytes())
            if old.get("judge") != identity or old.get("instruction") != task:
                raise ValueError("Archived verdict belongs to a different judge")
            return old
        images = {}
        for name in spec["cameras"]:
            path = evidence / (name + ".mp4")
            frames = int(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_frames",
                        "-of",
                        "csv=p=0",
                        str(path),
                    ]
                )
            )
            indices = sorted({0, (frames - 1) // 3, 2 * (frames - 1) // 3, frames - 1})
            for i in indices:
                images[f"{name} frame {i + 1}/{frames}"] = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        str(path),
                        "-vf",
                        f"select=eq(n\\,{i}),scale=512:-2",
                        "-frames:v",
                        "1",
                        "-threads",
                        "1",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "mjpeg",
                        "pipe:1",
                    ]
                )
                if not images[f"{name} frame {i + 1}/{frames}"]:
                    raise ValueError("Missing review frame")
        prompt = (
            f"Assess this simulated robot task: {task}. Inspect the start, middle and end across the "
            "labelled views. Report pass only if the requested physical outcome is visible. Report "
            "uncertain if sampling or occlusion prevents determination. Cite camera and frame numbers "
            "for observable evidence. Return JSON with verdict and observations."
        )
        value = provider.request(
            root,
            "oracle",
            prompt,
            images,
            response_schema=SCHEMA,
            api_profile=route,
            before_attempt=lambda: reserve_request(out.parent),
        )
        if (
            value.get("verdict") not in ("pass", "fail", "uncertain")
            or not isinstance(value.get("observations"), list)
            or not all(isinstance(x, str) for x in value["observations"])
        ):
            raise ValueError("Invalid visual judgement")
        result = dict(
            instruction=task,
            judge=identity,
            physical_status=physical["status"],
            frames=list(images),
            **value,
        )
        provider.save(final, result)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("--api-config", type=Path, required=True)
    p.add_argument("--instruction-file", type=Path)
    args = p.parse_args()
    instruction = (
        args.instruction_file.read_text().split("## Simulator interface")[0].strip()
        if args.instruction_file
        else None
    )
    print(review(args.episode, api_routes.profile(args.api_config, "judge"), instruction)["verdict"])
