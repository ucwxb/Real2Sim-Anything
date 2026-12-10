"""Read back an exported batch and check each rollout independently of video generation."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pxr import UsdUtils

from . import provider
from .run_scene import run
from .report import selected_ids


def check(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    spec = json.loads((folder / "task_spec.json").read_text())
    assert spec["scene_id"] == manifest["scene_id"] and (folder / spec["rollout_entrypoint"]).is_file()
    stats = run(folder)
    with np.load(folder / manifest["trajectory"], allow_pickle=False) as data:
        if not all(np.isfinite(data[k]).all() for k in ("q", "qd", "object_poses", "controls")):
            raise ValueError("Nonfinite trajectory")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(folder / manifest["usd"]))
    if not layers or missing:
        raise ValueError(f"Incomplete USD asset closure: {missing}")
    for dep in [l.realPath for l in layers] + list(assets):
        if not Path(dep).resolve().is_relative_to(folder.resolve()):
            raise ValueError("USD references a file outside the delivery")
    for video in manifest["videos"]:
        info = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,nb_frames",
                "-of",
                "json",
                str(folder / video),
            ]
        )
        stream = json.loads(info)["streams"][0]
        if stream["codec_name"] != "h264" or int(stream["nb_frames"]) != stats["frames"]:
            raise ValueError(f"Incomplete H.264 stream: {video}")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(folder / video),
             "-map", "0:v:0", "-f", "null", "-"], check=True
        )
    if stats["max_abs_qpos_difference"] > 1e-6:
        raise ValueError(f"Physics reproduction drifted: {stats}")
    return {
        "scene_id": manifest["scene_id"],
        "verified": True,
        "full_video_decode": True,
        **stats,
        "videos": len(manifest["videos"]),
        "usd_layers": len(layers),
        "oracle_status": manifest["status"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, [out / name / "delivery" for name in selected_ids(out)]))
    provider.save(out / "verification.json", results)
    print(f"{len(results)} scene packages verified")


if __name__ == "__main__":
    main()
