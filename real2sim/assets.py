"""Recover editable metric USD assets from synchronized RGB observations."""
from pathlib import Path
import re

import numpy as np

from r2s_newton.workflows import asset_workflow, provider
from r2s_newton.workflows.pipeline import generate_assets, read, sha
from r2s_newton.workflows.sources import sheet, video_info
from r2s_newton.workflows.usd_assets import write_asset
from r2s_newton.workflows.usd_visual_assets import apply_visual_assets


def build(root, videos, instruction, runtime=None, material_hints=None):
    videos = {name: Path(path).resolve(strict=True) for name, path in videos.items()}
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in videos):
        raise ValueError("Use camera names with letters, digits, dashes and underscores")
    if not videos or not instruction.strip():
        raise ValueError("Supply named camera videos and a task instruction")
    clocks = {video_info(path)[:2] for path in videos.values()}
    if len(clocks) != 1:
        raise ValueError("Synchronize frame counts and frame rates before reconstruction")
    n, fps = clocks.pop()
    if n < 2:
        raise ValueError("At least two video frames are required")
    root.mkdir(parents=True, exist_ok=True)
    stamp = {"videos": {k: sha(v) for k, v in videos.items()}, "instruction": instruction,
             "frames": n, "fps": fps, "material_hints": material_hints, "runtime": runtime,
             "profile": provider.review_cache_stamp(), "model": list(provider.model_settings())}
    if (root / "input.json").exists() and read(root / "input.json") != stamp:
        raise ValueError("Choose a fresh output directory for different inputs")
    provider.save(root / "input.json", stamp)
    indices = np.unique(np.linspace(0, n-1, min(n, 12), dtype=int))
    source = {"videos": videos, "frames": n, "instruction": instruction, "fps": fps}
    images = {name: sheet(path, indices) for name, path in videos.items()}

    def ask(stage, prompt, images, **kwargs):
        return provider.request(root, stage, instruction + "\n" + prompt, images, **kwargs)

    plan, specs = generate_assets(root, ask, images, source=source, frames=indices,
                                  material_hints=material_hints)
    if runtime:
        asset_workflow.prepare(root, source, runtime, {})
    delivery = root / "usd"
    layers = delivery / "assets"
    layers.mkdir(parents=True, exist_ok=True)
    for spec in specs.values():
        write_asset(layers, spec)
    if runtime:
        apply_visual_assets(delivery, root, specs)
    return {item["id"]: layers / (item["id"] + ".usda") for item in plan["assets"]}
