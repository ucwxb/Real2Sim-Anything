"""Keep completed Newton evidence across an interrupted RTX capture."""
from pathlib import Path
import shutil

from .contract import inventory, read_json, solver_substeps, write_json


def seal(output, metrics):
    write_json(output / "solver-metrics.json", metrics)
    files = inventory(output)
    record = {"compiled_key": metrics["compiled_key"], "files": files}
    pending = output / ".render-checkpoint.part"
    write_json(pending, record)
    pending.replace(output / "render-checkpoint.json")


def seal_diagnostic(output, manifest):
    """Seal a copy of an existing diagnostic without marking it as a full replay."""
    metrics = read_json(output / "diagnostic.json")
    frames = diagnostic_frames(metrics, manifest)
    record = {"compiled_key":manifest["key"], "diagnostic_frames":frames, "files":inventory(output)}
    pending = output / ".render-checkpoint.part"
    write_json(pending, record)
    pending.replace(output / "render-checkpoint.json")


def diagnostic_frames(metrics, manifest):
    task = manifest["inputs"]["task"]
    fps = task["render_fps"]
    stride = task["physics_hz"] // fps
    frames = metrics.get("diagnostic_frames")
    if type(frames) is not int or frames < 2:
        raise ValueError("Expected a completed short diagnostic")
    steps = (frames - 1) * stride
    if (not task["render_initial"] or steps >= task["steps"] or steps % task["control_stride"]
            or metrics["compiled_key"] != manifest["key"] or metrics["finite"] is not True
            or metrics["render_fps"] != fps or metrics["steps"] != steps + task["settle_steps"]
            or metrics["solver_samples"] != metrics["steps"] * solver_substeps(task)):
        raise ValueError("Diagnostic checkpoint differs from the compiled source or frame clock")
    return frames


def restore(source, output, manifest, *, diagnostic=False):
    source = source.resolve(strict=True)
    record = read_json(source / "render-checkpoint.json")
    if record["compiled_key"] != manifest["key"]:
        raise ValueError("Render checkpoint belongs to a different compiled program")
    if diagnostic != ("diagnostic_frames" in record):
        raise ValueError("Diagnostic and full replay checkpoints must be rendered separately")
    files = record["files"]
    metric_file = "diagnostic.json" if diagnostic else "solver-metrics.json"
    required = {metric_file, "robot_trajectory.npz", "render_trajectory.npz", "assembly.usda", "scene.usda"}
    if not required.issubset(files) or any(name in files for name in ("physics.json", "failure.json", "render-checkpoint.json")):
        raise ValueError("Invalid set of checkpoint evidence files")
    for name in files:
        relative = Path(name)
        path = source / relative
        if relative.is_absolute() or ".." in relative.parts or path.resolve(strict=True) != path:
            raise ValueError("Invalid checkpoint path")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    if inventory(output) != files:
        raise ValueError("Recorded solver evidence changed after checkpoint creation")
    metrics = read_json(output / metric_file)
    if diagnostic:
        if diagnostic_frames(metrics,manifest) != record["diagnostic_frames"]:
            raise ValueError("Diagnostic checkpoint frame count changed")
        write_json(output / "render-checkpoint.json", record)
        return metrics
    task = manifest["inputs"]["task"]
    steps = task["steps"] + task["settle_steps"]
    if (metrics["compiled_key"] != manifest["key"] or metrics["finite"] is not True
            or metrics["steps"] != steps or metrics["solver_samples"] != steps * solver_substeps(task)):
        raise ValueError("Incomplete solver checkpoint")
    write_json(output / "render-checkpoint.json", record)
    return metrics


def find_program(folder, solution, fingerprint):
    """A render retry must use the immutable compiler and poses from the original run."""
    checkpoints = sorted(folder.glob("*/render-checkpoint.json"), key=lambda p:p.stat().st_mtime, reverse=True)
    if not checkpoints:
        return None, None
    program = inventory(solution)
    for p in checkpoints:
        if p.parent.name != "output" and not p.parent.name.startswith(("failed-output-", "incomplete-")):
            continue
        key = read_json(p)["compiled_key"]
        for path in folder.glob("compiled-*/manifest.json"):
            marker = read_json(path)
            if (marker["key"] == key and marker["inputs"]["program"] == program
                    and marker["inputs"]["twin_fingerprint"] == fingerprint):
                return path.parent, p.parent
    return None, None
