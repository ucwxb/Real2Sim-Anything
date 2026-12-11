"""Read-only camera sampling and H.264 evidence encoding."""

import os
from pathlib import Path
import shutil
import subprocess

from .contract import Blocked


def final_rt_subframes(override=None):
    return override if override is not None else int(os.environ.get("R2S_RT_SUBFRAMES", "8"))


def make_capture(stage, runtime, cameras, read_state, *, rt_subframes=None):
    import carb
    import numpy as np
    import omni.replicator.core as replicator
    from pxr import UsdGeom

    if rt_subframes is None:
        rt_subframes = int(os.environ.get("R2S_RT_SUBFRAMES","2"))
    if not 1<=rt_subframes<=32:
        raise ValueError("RTX subframes must be between 1 and 32")
    orchestrator = replicator.orchestrator
    orchestrator.set_capture_on_play(False)
    sources = {}
    frames = {name: [] for name in cameras}
    for name, (path, width, height) in cameras.items():
        if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
            raise ValueError(f"Expected a USD camera at {path}")
        product = replicator.create.render_product(path, (width, height))
        annotator = replicator.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([product])
        sources[name] = (product, annotator, (height, width))

    settings = carb.settings.get_settings()
    settings.set_int("/rtx/post/aa/op", 3)
    settings.set_int("/rtx/post/dlss/execMode", 2)

    aa = "/rtx/post/aa/op"
    mode = "/rtx/post/dlss/execMode"
    supported = "/rtx-transient/post/dlss/supported"

    def capture():
        state = read_state()
        if runtime is not None:
            runtime.update_fabric_attrs()
        signals = {}
        for _ in range(20):
            orchestrator.step(delta_time=0.0, rt_subframes=rt_subframes, pause_timeline=False)
            images = {}
            for name, (_, annotator, shape) in sources.items():
                image = np.asarray(annotator.get_data())
                spread = None
                if image.ndim == 3 and image.shape[2] >= 3 and image.shape[:2] == shape:
                    # A solid RGB background can have high variance across channels but no spatial detail.
                    spread = float(np.std(image[..., :3], axis=(0, 1)).max())
                signals[name] = (list(image.shape), spread)
                if spread is not None and spread >= 2:
                    images[name] = image[..., :3]
            if images.keys() == sources.keys():
                quality = (settings.get(supported), settings.get(mode), settings.get(aa))
                if quality == (True, 2, 3):
                    break
                # Render products can restore viewport defaults while the first frame is loading.
                # Require a subsequent qualifying capture before writing any of these pixels.
                settings.set_int(aa, 3)
                settings.set_int(mode, 2)
        else:
            if images.keys() == sources.keys():
                raise RuntimeError(f"NGX DLSS Quality is required. Last capture supported/mode/AA: {quality}")
            raise RuntimeError(f"Missing valid RTX RGB after 20 readbacks: {signals}")
        if not np.array_equal(state, read_state()):
            raise RuntimeError("Frame capture changed the solver state")
        for name, image in images.items():
            frames[name].append(image.copy())

    def close():
        for product, annotator, _ in sources.values():
            annotator.detach([product])
            product.destroy()

    capture.close = close
    return capture, frames


def capture_trajectory(stage, runtime, cameras, read_state, body_labels, poses, *, sinks=None, on_frame=None,
                       rt_subframes=None):
    import numpy as np

    if runtime is None:
        from pxr import Gf, UsdGeom
        # Steel stores world poses. Preserve authored mesh scale and wrist-camera parenting.
        xforms = [UsdGeom.Xformable(stage.GetPrimAtPath(str(label))) for label in body_labels]
        scales = [Gf.Transform(xf.ComputeLocalToWorldTransform(0)).GetScale() for xf in xforms]
        ops = []
        for xf, scale in zip(xforms, scales, strict=True):
            xf.ClearXformOpOrder()
            translate = xf.AddTranslateOp(opSuffix="replay")
            orient = xf.AddOrientOp(opSuffix="replay")
            xf.AddScaleOp(opSuffix="replay").Set(Gf.Vec3f(*scale))
            xf.SetResetXformStack(True)
            ops.append((translate, orient))
        capture, frames = make_capture(stage, None, cameras, read_state,
                                       rt_subframes=final_rt_subframes(rt_subframes))
        if sinks is not None:
            frames.update(sinks)
        try:
            for index, frame in enumerate(poses):
                for (translate, orient), row in zip(ops, frame, strict=True):
                    x, y, z, qx, qy, qz, qw = map(float, row)
                    translate.Set(Gf.Vec3d(x, y, z))
                    orient.Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
                if on_frame:
                    on_frame(index)
                capture()
        finally:
            capture.close()
        return frames

    labels = list(runtime.model.body_label)
    by_label = {label: index for index, label in enumerate(labels)}
    if len(by_label) != len(labels) or set(by_label) != set(body_labels) or len(labels) != len(body_labels):
        raise ValueError("Recorded rigid body labels differ from the rendering model")
    indices = [by_label[label] for label in body_labels]
    body_q = runtime.state_0.body_q
    original = body_q.numpy()
    transforms = original.copy()

    def render_state():
        return np.concatenate((read_state(), body_q.numpy().ravel()))

    step_count = runtime.simulation_step_count
    rt_subframes = final_rt_subframes(rt_subframes)
    capture, frames = make_capture(stage, runtime, cameras, render_state, rt_subframes=rt_subframes)
    if sinks is not None:
        frames.update(sinks)
    try:
        for index, frame in enumerate(poses):
            if on_frame:
                on_frame(index)
            # Fabric reads body_q directly, including passive articulation links.
            transforms[indices] = frame
            body_q.assign(transforms)
            capture()
            if (index + 1) % 120 == 0 or index + 1 == len(poses):
                print(f"RENDER_PROGRESS {index+1}/{len(poses)}", flush=True)
            if runtime.simulation_step_count != step_count:
                raise RuntimeError("Solver advanced while rendering recorded states")
    finally:
        body_q.assign(original)
        runtime.update_fabric_attrs()
        close = getattr(capture, "close", None)
        if close:
            close()
    return frames


def ffmpeg_executable():
    encoder = os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    if encoder:
        return encoder
    try:
        import imageio_ffmpeg
    except ModuleNotFoundError as error:
        if error.name != "imageio_ffmpeg":
            raise
        bundled = sorted(Path("/opt/roboenv/extra/imageio_ffmpeg/binaries").glob("ffmpeg-*"))
        executable = next((path for path in bundled if path.is_file() and os.access(path, os.X_OK)), None)
        if executable is None:
            raise Blocked("The Newton image needs an FFmpeg executable with libx264") from error
        return str(executable)
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_video(output, images, fps):
    import numpy as np

    if len(images) < 2:
        raise ValueError(f"Too few sampled frames for {output.name}")
    height, width = images[0].shape[:2]
    subprocess.run(
        [ffmpeg_executable(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(output)],
        input=np.asarray(images, dtype=np.uint8).tobytes(), check=True,
    )


def write_trajectory_videos(stage, runtime, cameras, read_state, body_labels, poses, camera_tracks, output, fps,
                            *, update_scene=None, rt_subframes=None, crf=None):
    """Encode RGB as it is read from RTX to bound memory for full episodes."""
    from contextlib import ExitStack
    import re
    import numpy as np
    from pxr import Gf, UsdGeom

    if len(poses) < 2:
        raise ValueError("Too few recorded poses for a scene video")
    ops = {}
    for name, matrices in camera_tracks.items():
        if name not in cameras or matrices.shape != (len(poses), 4, 4) or not np.isfinite(matrices).all():
            raise ValueError(f"Invalid camera recording for {name}")
        xform = UsdGeom.Xformable(stage.GetPrimAtPath(cameras[name][0]))
        xform.ClearXformOpOrder()
        ops[name] = xform.AddTransformOp(opSuffix="recordedCamera")

    def set_cameras(i):
        for name, op in ops.items():
            op.Set(Gf.Matrix4d(camera_tracks[name][i].T.tolist()))
        if update_scene is not None:
            update_scene(i)

    class Writer:
        def __init__(self, stream):
            self.stream = stream

        def append(self, image):
            self.stream.write(np.ascontiguousarray(image, dtype=np.uint8).tobytes())

    videos = []
    # The raw render will be encoded again when assembled into a comparison.
    encoding = ["-crf",str(17 if crf is None else crf)]
    with ExitStack() as stack:
        encoders = {}
        for name, (_, width, height) in cameras.items():
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise ValueError(f"Invalid camera name {name!r}")
            filename = name + ".mp4"
            process = stack.enter_context(subprocess.Popen(
                [ffmpeg_executable(), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-threads", "2",
                 *encoding,"-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / filename)], stdin=subprocess.PIPE))
            stack.callback(process.stdin.close)
            encoders[name] = process
            videos.append(filename)
        capture_trajectory(stage, runtime, cameras, read_state, body_labels, poses,
                           sinks={k: Writer(p.stdin) for k,p in encoders.items()}, on_frame=set_cameras,
                           rt_subframes=rt_subframes)
        for name, process in encoders.items():
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"FFmpeg failed for {name}")
    return videos
