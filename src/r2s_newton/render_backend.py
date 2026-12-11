"""Select a camera backend, bake static RGB-D probes and render sealed solver states."""
import fcntl
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .contract import Blocked, read_json, write_json
from .spatialrt_cache import capsule_issue


def settings(renderer, checkout=None):
    if renderer not in ("rtx", "spatialrt"):
        raise ValueError("renderer must be rtx or spatialrt")
    if renderer == "rtx":
        return None
    raw = checkout or os.environ.get("R2S_SPATIALRT_DIR")
    if not raw or not (Path(raw) / "spatialrt/ops/splitspace.py").is_file():
        raise ValueError("Supply a built SpatialRT checkout with spatialrt_dir or R2S_SPATIALRT_DIR")
    return Path(raw).resolve()


def render(output, cache, spec, key, launch, report="physics.json"):
    """launch(module, args) runs on the same GPU with output and cache mounted."""
    directory = cache / "spatialrt"
    directory.mkdir(parents=True, exist_ok=True)
    capsule = directory / (key + ".npz")
    mounted = "/capsules/" + capsule.name
    with capsule.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if capsule_issue(capsule, key):
            launch("spatialrt_bake", ["/output", mounted])
        if issue := capsule_issue(capsule, key):
            raise Blocked(issue)
    with tempfile.TemporaryDirectory(dir=output, prefix=".spatial-") as tmp:
        work = Path(tmp)
        launch("spatialrt_replay", ["/output", "/output/" + work.name + "/frames", "--capsule", mounted])
        frames = work / "frames"
        receipt = read_json(frames / "render.json")
        if receipt["backend"] != "spatialrt-capsule" or receipt["compiled_key"] != key:
            raise Blocked("SpatialRT receipt does not match the frozen Newton scene")
        names = encode_frames(frames, work, spec, receipt["frames"])
        for name in names:
            (work / name).replace(output / name)
    write_json(output / "camera-backend.json", receipt)
    metrics = read_json(output / ("solver-metrics.json" if report == "physics.json" else "diagnostic.json"))
    write_json(output / report, dict(metrics, renderer="spatialrt", ngx_quality=False,
                                     rendering_state_unchanged=True, videos=names))


def encode_frames(frames, destination, spec, frame_count):
    names = []
    for camera in spec["cameras"]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", camera):
            raise ValueError("Invalid render camera name")
        name = camera + ".mp4"
        if len(list((frames / camera).glob("*.png"))) != frame_count:
            raise Blocked(f"Incomplete SpatialRT frame sequence for {camera}")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-framerate", str(spec["render_fps"]),
                        "-i", str(frames / camera / "%06d.png"), "-an", "-c:v", "libx264", "-threads", "2",
                        "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination / name)],
                       check=True)
        names.append(name)
    return names
