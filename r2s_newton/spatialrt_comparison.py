"""Stack complete matched RTX and SpatialRT recordings at their native camera sizes."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from .render import ffmpeg_executable
from .spatialrt_cache import PROBE_SPACING_M


def video_spec(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,start_time,time_base,nb_frames,avg_frame_rate,sample_aspect_ratio:frame=best_effort_timestamp",
        "-of", "json", str(path)
    ])
    probe = json.loads(data)
    stream = probe["streams"][0]
    if Fraction(stream["start_time"]) != 0 or stream.get("sample_aspect_ratio") not in (None, "1:1", "N/A"):
        raise ValueError(f"Expected a zero start time and square pixels in {path}")
    count = int(stream["nb_frames"])
    rate = Fraction(stream["avg_frame_rate"])
    tick = Fraction(stream["time_base"])
    frames = probe["frames"]
    if len(frames) != count or any(int(f["best_effort_timestamp"]) * tick * rate != i for i, f in enumerate(frames)):
        raise ValueError(f"Frames do not follow the uniform replay clock in {path}")
    return stream["width"], stream["height"], count, rate


def compare(evidence, frames, output):
    run = json.loads((frames / "render.json").read_bytes())
    task = json.loads((evidence / "source/task_spec.json").read_bytes())
    solver = json.loads((evidence / "solver-metrics.json").read_bytes())
    trajectory = hashlib.sha256((evidence / "render_trajectory.npz").read_bytes()).hexdigest()
    if (run["backend"] != "spatialrt-capsule" or run["compiled_key"] != solver["compiled_key"]
            or run["trajectory_sha256"] != trajectory):
        raise ValueError("RTX and capsule replay must share the same scene and trajectory")
    if "probe_spacing_m" in run and not 0 < (run["probe_spacing_m"] or 0) <= PROBE_SPACING_M:
        raise ValueError("Rebake the static capsule with the current probe spacing before publishing")
    receipt = evidence / "visual-replay.json"
    settings = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
    scale = settings.get("render_scale", 1)
    if (type(scale) is not int or scale < 1 or scale != run.get("render_scale", 1)
            or settings.get("optical_edits", {}) != (run.get("optical_edits") or {})):
        raise ValueError("RTX and SpatialRT render settings do not match")
    cameras = {name: (path, w * scale, h * scale) for name, (path, w, h) in task["cameras"].items()}
    n, fps = run["frames"], Fraction(task["render_fps"])
    if not cameras or len(cameras) != run["views"] or n < 2:
        raise ValueError("Incomplete camera recording")
    rtx_inputs, spatial_inputs = [], []
    left = 0
    height = max(row[2] for row in cameras.values())
    positions = []
    for name, (_, w, h) in cameras.items():
        video = evidence / (name + ".mp4")
        if video_spec(video) != (w, h, n, fps):
            raise ValueError(f"RTX clock or camera size mismatch for {name}")
        images = sorted((frames / name).glob("*.png"))
        if len(images) != n:
            raise ValueError(f"Missing SpatialRT frames for {name}")
        for i, image in enumerate(images):
            with Image.open(image) as png:
                if image.stem != f"{i:06}" or png.size != (w, h):
                    raise ValueError(f"Unexpected SpatialRT frame or dimensions at {image}")
        rtx_inputs.extend(["-threads", "2", "-i", str(video)])
        spatial_inputs.extend(["-threads", "2", "-framerate", str(fps), "-i", str(images[0].parent / "%06d.png")])
        positions.append(left)
        left += w
    layout = "|".join(f"{x}_{y}" for y in (0, height) for x in positions)
    streams = "".join(f"[{i}:v]" for i in range(2 * len(cameras)))
    graph = f"{streams}xstack=inputs={2 * len(cameras)}:layout={layout}:fill=black,setsar=1[out]"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        video = Path(tmp) / "comparison.mp4"
        subprocess.run([ffmpeg_executable(), "-v", "error", "-filter_complex_threads", "4", *rtx_inputs,
                        *spatial_inputs, "-filter_complex", graph, "-map", "[out]", "-threads", "4",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart",
                        str(video)], check=True)
        if video_spec(video) != (left, 2 * height, n, fps):
            raise ValueError("Encoded comparison lost frames, resolution, or the original clock")
        video.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    compare(**vars(parser.parse_args()))
