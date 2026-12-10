"""Prepare a fresh, metered USD/Newton campaign from source videos."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import multiprocessing
import os
from pathlib import Path

import numpy as np

from . import droid, dual_franka, provider, qualification
from .pipeline import cached, context, generate_assets, read, sha
from .sources import ROBOT, catalog, load, sheet

INPUTS = Path(os.environ.get("R2S_INPUTS", "data")).expanduser()
REAL = Path(os.environ.get("R2S_ROBOT_DATA", "assets")).expanduser()
MODEL = {"egodex": "dual_franka", "agibot": "AgiBot G1", "droid": "Franka Panda / Robotiq 2F-85"}


def prepare(job, *, required_kind=None, material_hints=None):
    batch, scene, robot = job
    name, family = scene[:2]
    root = batch / name
    root.mkdir(exist_ok=True)
    def status(value, **details):
        provider.save(root / "status.json", dict(status=value, **details))
    try:
        source = (droid.load(INPUTS / "droid", name) if family == "droid" else
                  load(scene, REAL, INPUTS / "egodex", False))
        source["embodiment"] = MODEL[family]
        if family == "egodex":
            source["gripper_mapping"] = "independent left/right native Panda hands"
        fingerprint = {key: hashlib.sha256(value.tobytes()).hexdigest() for key,value in source["motion"].items()}
        model, effort = provider.model_settings()
        stamp = dict(id=name, dataset=family, embodiment=MODEL[family], motion=fingerprint,
                     videos={k: sha(v) for k,v in source["videos"].items()}, fps=source["fps"],
                     frames=source["frames"], instruction=source["instruction"], kinematics=sha(robot),
                     model=model, effort=effort, max_rounds=30)
        if (root/"input.json").exists() and read(root/"input.json") != stamp:
            raise ValueError("Source or embodiment changed in a metered run")
        provider.save(root/"input.json",stamp)
        frames=np.linspace(0,source["frames"]-1,12).astype(int)
        real={"source "+k:sheet(v,frames) for k,v in source["videos"].items()}
        (q,retarget,cameras),info=context(robot,source,frames)
        np.savez_compressed(root/"reference-controls.npz", targets=q, **({"camera":cameras} if cameras is not None else {}))
        provider.save(root/"retarget.json",retarget)
        def ask(bucket,prompt,images,**kw):
            return provider.request(root,bucket,info+"\n"+prompt,images,**kw)
        status("generating_assets")
        plan,assets=generate_assets(root,ask,real,native=True,required_kind=required_kind,
                                    source=source,frames=frames,material_hints=material_hints)
        status("annotating_reference")
        cached(root/"source_checks.json",lambda err:ask("oracle",qualification.annotation_prompt(plan,source,frames,assets=assets)+"\n"+err,real),
               lambda v:qualification.validate(v,plan,source,frames,assets=assets),attempts=4)
        if family=="droid":
            from . import droid_camera_release
            if not (root/"camera_fits.json").is_file():
                observations=droid.calibration_observations(root,source,ask,cached)
                provider.save(root/"camera_fits.json",droid.fit_cameras(robot,source,observations))
            droid_camera_release.prepare(root,INPUTS/"droid")
        status("ready_for_usd_assembly",assets=len(assets))
    except Exception as exc:
        status("preparation_failed",error=f"{type(exc).__name__}: {exc}",retryable=provider.retryable(exc))
        print(name,type(exc).__name__,str(exc),flush=True)
        return False
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--include-agibot", action="store_true",
                        help="Include the AgiBot episodes from the historical campaign")
    args=parser.parse_args()
    batch=args.out.resolve()
    batch.mkdir(parents=True,exist_ok=True)
    with (batch/".preparation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scenes = [scene for scene in catalog() if args.include_agibot or scene[1] != "agibot"]
        scenes += droid.catalog(INPUTS / "droid")
        provider.save(batch/"selected-scenes.json",[s[0] for s in scenes])
        robots={"agibot":REAL/ROBOT,"droid":droid.ROBOT,"egodex":dual_franka.prepare(batch/"kinematics")}
        with ProcessPoolExecutor(max_workers=len(scenes),mp_context=multiprocessing.get_context("spawn")) as pool:
            results=list(pool.map(prepare,[(batch,s,robots[s[1]].resolve()) for s in scenes]))
        return int(not all(results))


if __name__=="__main__":
    raise SystemExit(main())
