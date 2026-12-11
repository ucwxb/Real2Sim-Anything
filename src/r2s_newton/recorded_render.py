"""Render an existing Steel recording without stepping the solver."""
import fcntl
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .contract import digest, file_digest, inventory, read_json, relative_file, write_json


def prepare(source, evidence, work):
    """Build a portable rendering snapshot from the delivery and its recorded states."""
    native = read_json(evidence / "native_replay.json")
    if native["solver"] != "newton-steel":
        raise ValueError("Expected a Newton Steel recording")
    spec = read_json(source / "task_spec.json")
    if spec != read_json(evidence / "source/task_spec.json"):
        raise ValueError("The delivery and recording use different task specifications")
    shutil.copytree(source, work / "source", symlinks=True)
    files = inventory(work / "source")
    fingerprint = digest(files)
    if native.get("source_digest", fingerprint) != fingerprint:
        raise ValueError("The delivery differs from the one used to record the trajectory")
    trace = evidence / "render_trajectory.npz"
    shutil.copyfile(trace, work / trace.name)
    particle = spec.get("evidence", {}).get("particle_scene")
    if particle:
        shutil.copyfile(relative_file(work / "source", particle), work / "particle-scene.json")
        shutil.copyfile(evidence / "scene-particle-trajectory.npz", work / "scene-particle-trajectory.npz")
    pose_hash = file_digest(work / trace.name)
    key = digest({"source": fingerprint, "trajectory": pose_hash})
    recording = {"scene_key": key, "trajectory_sha256": pose_hash}
    if particle:
        recording["particle_trajectory_sha256"] = file_digest(work / "scene-particle-trajectory.npz")
    write_json(work / "recording.json", recording)
    return key, spec


def render(source, evidence, root, renderer, checkout, gpu):
    import numpy as np
    from . import IMAGE
    from .host import CACHE, DOCKER, PACKAGE, cache_mounts, mount_path
    from .render_backend import encode_frames
    from .spatialrt_cache import capsule_issue
    from .spatialrt_comparison import video_spec

    if not isinstance(gpu, int) or gpu < 0:
        raise ValueError("GPU must be a nonnegative index")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        scratch = Path(temp)
        snapshot = scratch / "input"
        key, spec = prepare(source, evidence, snapshot)
        with np.load(snapshot / "render_trajectory.npz") as trace:
            count = len(trace["positions_rotations_xyzw"])
            fps = float(trace["fps"])
            if fps != int(fps) or fps <= 0 or spec.get("render_fps", fps) != fps:
                raise ValueError("Recorded camera clock differs from the delivery")
            spec["render_fps"] = int(fps)
        recording = read_json(snapshot / "recording.json")
        target_key = digest(recording) if "particle_trajectory_sha256" in recording else key
        target = root / target_key / renderer
        target.parent.mkdir(exist_ok=True)
        cache = CACHE / "spatialrt"
        output = scratch / "video"
        output.mkdir()

        container = [DOCKER, "run", "--rm", "--network", "none", "--gpus", f"device={gpu}", "--shm-size=2g",
                     "-e", "ACCEPT_EULA=Y", "-e", "OMNI_KIT_ACCEPT_EULA=YES", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
                     "-e", "PXR_WORK_THREAD_LIMIT=1", "-e", "OPENBLAS_NUM_THREADS=1",
                     "-e", "R2S_KIT_CACHE=/cache/kit", "-e", "WARP_CACHE_PATH=/cache/warp",
                     *cache_mounts("/cache/"), *mount_path(PACKAGE, "/code/r2s_newton", readonly=True),
                     *mount_path(snapshot, "/evidence", readonly=True), *mount_path(output, "/output", readonly=False)]
        if checkout:
            cache.mkdir(parents=True, exist_ok=True)
            container += mount_path(checkout, "/spatialrt", readonly=True) + mount_path(cache, "/capsules", readonly=False)
        container += ["-e", "PYTHONPATH=/code:/spatialrt"]

        def launch(module, *args):
            # The USD Python bindings are an extension outside Isaac's default search path.
            script = ('usd=(/isaac-sim/extscache/omni.usd.libs-*); '
                      'export PYTHONPATH="${usd[0]}:${PYTHONPATH}"; '
                      'export LD_LIBRARY_PATH="${usd[0]}/bin:${LD_LIBRARY_PATH:-}"; '
                      'exec /isaac-sim/python.sh "$@"')
            cmd = container + ["--entrypoint", "/bin/bash", IMAGE, "-ec", script, "_",
                               "-m", "r2s_newton." + module, *args]
            subprocess.run(cmd, check=True)

        def validate(folder):
            receipt = read_json(folder / "camera-backend.json")
            actual = "spatialrt-capsule" if renderer == "spatialrt" else "rtx"
            # Compiled SpatialRT receipts call the scene fingerprint compiled_key.
            receipt.setdefault("scene_key", receipt.get("compiled_key"))
            if receipt.get("backend") != actual or any(receipt.get(k) != v for k, v in recording.items()):
                raise ValueError("Video receipt belongs to a different renderer or trajectory")
            for name, (_, width, height) in spec["cameras"].items():
                if video_spec(folder / (name + ".mp4")) != (width, height, count, spec["render_fps"]):
                    raise ValueError(f"Invalid replay dimensions or timeline for {name}")

        with (target.parent / (renderer + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.is_dir():
                validate(target)
                return target
            if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in spec["cameras"]):
                raise ValueError("Invalid recorded camera name")
            if renderer == "rtx":
                launch("recorded_rtx", "/evidence", "/output")
            else:
                capsule = cache / (key + ".npz")
                mounted = "/capsules/" + capsule.name
                with capsule.with_suffix(".lock").open("a") as bake_lock:
                    fcntl.flock(bake_lock, fcntl.LOCK_EX)
                    if capsule_issue(capsule, key):
                        launch("spatialrt_bake", "/evidence", mounted)
                    if issue := capsule_issue(capsule, key):
                        raise ValueError(issue)
                launch("spatialrt_replay", "/evidence", "/output/frames", "--capsule", mounted)
                frames = output / "frames"
                receipt = read_json(frames / "render.json")
                if receipt["compiled_key"] != key or receipt["frames"] != count:
                    raise ValueError("SpatialRT did not render the requested recording")
                receipt.update(recording)
                receipt["videos"] = encode_frames(frames, output, spec, count)
                write_json(output / "camera-backend.json", receipt)
                shutil.rmtree(frames)
            validate(output)
            output.rename(target)
        return target
