"""Evaluate the original task verifier and measured Newton evidence."""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

from .contract import Blocked, read_json, solver_substeps, write_json
from .render import ffmpeg_executable


def probe_video(path, ffprobe):
    response = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate,nb_read_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, timeout=120,
    )
    streams = json.loads(response.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path.name}")
    return streams[0]


def decode_video(path):
    response = subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-nostats", "-xerror", "-progress", "pipe:1",
         "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        check=True, capture_output=True, text=True, timeout=120,
    )
    header = response.stderr.partition("Stream mapping:")[0]
    video = re.search(r"^\s*Stream #0:\d+[^\n]*?: Video: ([a-z0-9_]+)[^\n]*?, ([a-z0-9_]+)(?:\([^\n,]*\))?, "
                      r"[^\n]*?, ([0-9]+) fps\b", header, re.MULTILINE)
    frames = re.findall(r"^frame=(\d+)\s*$", response.stdout, re.MULTILINE)
    if video is None or not frames:
        raise ValueError(f"FFmpeg did not report video settings and decoded frames: {path.name}")
    codec, pixel_format, fps = video.groups()
    return dict(codec_name=codec, pix_fmt=pixel_format, r_frame_rate=f"{fps}/1", nb_read_frames=frames[-1])


def video_info(path, fps):
    ffprobe = shutil.which("ffprobe")
    info = probe_video(path, ffprobe) if ffprobe else decode_video(path)
    if (info["codec_name"], info["pix_fmt"], info["r_frame_rate"]) != ("h264", "yuv420p", f"{fps}/1"):
        raise ValueError(f"Unexpected H.264 video settings: {info}")
    if int(info.get("nb_read_frames", 0)) < 2:
        raise ValueError(f"Insufficient decodable frames: {path.name}")
    with path.open("rb") as stream:
        while header := stream.read(8):
            size, tag = struct.unpack(">I4s", header)
            if tag == b"moov":
                return info | {"faststart": True}
            if tag == b"mdat" or size < 8:
                break
            stream.seek(size - 8, os.SEEK_CUR)
    raise ValueError(f"MP4 faststart check failed: {path.name}")


def original_verdict(verifier, evidence):
    if not verifier.is_file() or verifier.is_symlink():
        raise Blocked("Original trusted verify.py is missing")
    module = importlib.util.spec_from_file_location("newton_original_verifier", verifier)
    if module is None or module.loader is None:
        raise Blocked("Cannot load original verify.py")
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    result = implementation.evaluate(evidence)
    if not isinstance(result, dict) or result.get("verdict") not in {"success", "failure", "inconclusive"}:
        raise ValueError("Original verifier did not return a recognized verdict")
    return result


def evaluate(verifier, evidence, spec, record, *, compiled_key=None):
    result = {"status": "BLOCKED", "reward": None}
    try:
        physics = read_json(evidence / "physics.json")
        if compiled_key is not None and physics["compiled_key"] != compiled_key:
            raise ValueError("Replay evidence does not match the compiled key")
        verdict = original_verdict(verifier, evidence)
        result.update(original=verdict, physics=physics)
        videos = {}
        video_errors = []
        expected = {f"{camera}.mp4" for camera in spec["cameras"]}
        if set(physics["videos"]) != expected:
            video_errors.append("Replay did not produce every configured camera")
        for name in sorted(expected):
            try:
                if not re.fullmatch(r"[a-zA-Z0-9_-]+\.mp4", name):
                    raise ValueError("Invalid camera output name")
                path = evidence / name
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Missing video {name}")
                videos[name] = video_info(path, spec["render_fps"])
            except (ValueError, subprocess.CalledProcessError) as error:
                video_errors.append(str(error))
        backend_ok = physics.get("ngx_quality") is True
        if physics.get("renderer") == "spatialrt":
            import hashlib
            receipt = read_json(evidence / "camera-backend.json")
            poses = evidence / "render_trajectory.npz"
            with poses.open("rb") as stream:
                backend_ok = (receipt["backend"] == "spatialrt-capsule"
                              and receipt["compiled_key"] == physics["compiled_key"]
                              and receipt["trajectory_sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
                              and all(int(v["nb_read_frames"]) == receipt["frames"] for v in videos.values()))
        median, p95 = physics["median_ms"], physics["p95_ms"]
        checks = dict(finite=physics["finite"] is True,
                      penetration=0 <= physics["max_penetration_m"] <= spec["max_penetration_m"],
                      slots=0 <= physics["contacts_peak"] < physics["contacts_capacity"],
                      time=math.isfinite(median) and math.isfinite(p95) and 0 < median <= p95,
                      steps=physics["steps"] == spec["steps"] + spec["settle_steps"],
                      solver_samples=physics["solver_samples"] == physics["steps"] * solver_substeps(spec),
                      gpu=physics["solver"]["device"] == "cuda:0" and physics["solver"]["colliders"] > 0,
                      usd=physics["usd_concurrency"] == 1,
                      video=not video_errors and backend_ok
                      and physics["rendering_state_unchanged"] is True)
        success = verdict["verdict"] == "success" and all(checks.values())
        inconclusive = verdict["verdict"] == "inconclusive"
        result.update(status="BLOCKED" if inconclusive else "PASS" if success else "FAILED",
                      reward=None if inconclusive else float(success),
                      checks=checks, ffprobe=videos, video_errors=video_errors)
    except (Blocked, OSError, subprocess.TimeoutExpired, KeyError, ValueError, TypeError) as error:
        result["detail"] = str(error)
    record.parent.mkdir(parents=True, exist_ok=True)
    write_json(record, result)
    return result


def evaluate_compiled(compiled, verifier, evidence, logs):
    from .contract import checked_compiled

    manifest = checked_compiled(compiled)
    reward_file = logs / "reward.json"
    reward_file.unlink(missing_ok=True)
    result = evaluate(verifier, evidence, manifest["inputs"]["task"],
                      logs / "eval_record.json", compiled_key=manifest["key"])
    if result["reward"] is not None:
        write_json(reward_file, {"reward": result["reward"]})
    return 0 if result["status"] == "PASS" else 2 if result["status"] == "BLOCKED" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiled", type=Path)
    parser.add_argument("verifier", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    return evaluate_compiled(args.compiled, args.verifier, args.evidence, args.logs)


if __name__ == "__main__":
    raise SystemExit(main())
