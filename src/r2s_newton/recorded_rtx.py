"""RTX rendering for archived Steel states, using the original USD camera rig."""
import argparse
import os
from pathlib import Path

from .contract import read_json, write_json
from .render import final_rt_subframes, write_trajectory_videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "multi_gpu": False, "renderer": "RayTracedLighting",
                         "limit_cpu_threads": 8,
                         "extra_args": ["--portable-root", os.environ.get("R2S_KIT_CACHE", "/tmp/kit")]})
    import numpy as np
    import omni.usd
    from .scene_particles import render_particles
    source = args.evidence / "source"
    spec = read_json(source / "task_spec.json")
    context = omni.usd.get_context()
    if not context.open_stage(str(source / "scene.usda")):
        raise ValueError("Could not open recorded scene")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    with np.load(args.evidence / "render_trajectory.npz") as trace:
        labels = trace["body_paths"].tolist()
        poses = trace["positions_rotations_xyzw"]
        fps = int(trace["fps"])
    update = None
    if (args.evidence / "particle-scene.json").exists():
        update = render_particles(stage, read_json(args.evidence / "particle-scene.json"),
                                  args.evidence / "scene-particle-trajectory.npz", len(poses), material_root=source)
    subframes = final_rt_subframes(spec.get("render_rt_subframes"))
    files = write_trajectory_videos(stage, None, spec["cameras"], lambda: None, labels, poses,
                                    {}, args.output, fps, update_scene=update, rt_subframes=subframes)
    write_json(args.output / "camera-backend.json", dict(read_json(args.evidence / "recording.json"),
               backend="rtx", frames=len(poses), rt_subframes=subframes, videos=files))
    app.close()


if __name__ == "__main__":
    main()
