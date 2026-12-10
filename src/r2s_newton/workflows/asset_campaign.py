"""Run independent source, tool-asset review, and evaluation jobs in multiple processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import multiprocessing
import os
from pathlib import Path
import re
import shutil

from . import asset_workflow, droid, native_batch, native_run, provider
from .background import RETRY_EXIT
from .physics_candidates import task_particle_assets
from .pipeline import read


@contextmanager
def scene_lock(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/".campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def prepare_scene(batch, scene, required_kind, *, material_hints=None):
    frozen = batch/scene[0]
    status = frozen/"status.json"
    ready = status.is_file() and read(status).get("status")=="ready_for_usd_assembly"
    if not ready and not native_batch.prepare((batch,scene,droid.ROBOT),required_kind=required_kind,
                                             material_hints=material_hints):
        failure = read(status)
        error = provider.ReplyValidationError if failure.get("retryable") else RuntimeError
        raise error(failure["error"])
    return frozen


def mirror_inputs(source, target):
    target.mkdir(parents=True,exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix in (".json",".npz") and path.name not in ("rollout-status.json","status.json"):
            destination = target/path.name
            if not destination.exists():
                shutil.copyfile(path,destination)
            elif path.name=="input.json" and read(path)!=read(destination):
                raise ValueError("Comparison arms must use the same frozen source")
            elif path.name=="source-material-review.json" and read(path)!=read(destination):
                provider.save(destination,read(path))
    shutil.copytree(source/"assets",target/"assets",dirs_exist_ok=True)


def particle_setup(data, assets, selected):
    """Bind task particles to the frozen inventory when a scene has no manual setup."""
    from .usd_assets import asset_bounds

    supports, collisions, motion, cloth = {}, {}, set(), {}
    for name, representation in selected.items():
        asset = assets[name]
        parts = []
        if representation == "fluid":
            container, receiver = (asset["physics"][role] for role in ("container", "receiver"))
            parts += [container, receiver]
            motion.update(key for key in parts if assets[key]["dynamic"])
            if container not in motion:
                raise ValueError(f"{container} needs a dynamic vessel for recorded liquid transfer")
        positions = [assets[key]["position_m"] for key in (parts or [name])]
        candidates = []
        for key, fixture in assets.items():
            if key in (*selected, *parts) or fixture["dynamic"] or not fixture["parts"]:
                continue
            low, high = asset_bounds(fixture)
            if all(low[0]-.03 <= p[0] <= high[0]+.03 and low[1]-.03 <= p[1] <= high[1]+.03
                   and high[2] <= p[2]+.045 for p in positions):
                candidates.append((high[2], key))
        if not candidates:
            raise ValueError(f"No fixed support under {name} in the frozen metric inventory")
        support = max(candidates)[1]
        supports[name] = support
        for key in [support, *parts]:
            collisions[key] = list(range(len(assets[key]["parts"])))
        if representation == "deformable":
            cloth[name] = {"validation": {"max_grasp_adjacent_length_ratio": 1.35,
                                          "min_first_lifted_area_fraction": .10,
                                          "placement": {"max_p95_strain": .20}}}
    defaults = {"physical_assets": list(selected), "particle_supports": supports,
                "collision_parts": collisions, "rigid_motion": sorted(motion),
                "pinch_constraint": bool(cloth)}
    if cloth:
        defaults["cloth_policy"] = {"assets": cloth}
    return defaults | data


def run_scene(job):
    batch,data,runtime,rounds,site = job
    name = data["scene"]
    if not re.fullmatch(r"droid_[a-z0-9_]+",name):
        raise ValueError(f"Unexpected source scene {name}")
    scene = (name,"droid",name,None)
    tool = batch/"embodiedgen"/name
    with scene_lock(tool):
        state = tool/"asset-campaign-status.json"
        camera_stamp = tool / "renderer.json"
        backend = os.environ.get("R2S_RENDERER", "rtx")
        previous_backend = read(camera_stamp)["renderer"] if camera_stamp.is_file() else "rtx"
        if (camera_stamp.exists() or state.exists()) and previous_backend != backend:
            raise ValueError("Select a fresh campaign directory when changing renderer")
        provider.save(camera_stamp, {"renderer": backend})
        if state.is_file() and read(state)["status"] == "complete" and (tool/"asset-comparison.json").is_file():
            return True
        try:
            provider.save(state,{"status":"preparing_source"})
            procedural = prepare_scene(batch/"procedural",scene,data.get("kind"),
                                       material_hints=data.get("material_hints"))
            source = droid.load(native_batch.INPUTS/"droid",name)
            from .material_review import inspect
            inspect(procedural,read(procedural/"plan.json"),source,hints=data.get("material_hints"))
            mirror_inputs(procedural,tool)
            provider.save(state,{"status":"generating_and_reviewing_assets"})
            bindings = asset_workflow.prepare(tool,source,runtime,data.get("visual_hints",{}),
                                              names=data.get("visual_assets"))
            assets = {item["id"]:read(procedural/"assets"/(item["id"]+".json"))
                      for item in read(procedural/"plan.json")["assets"]}
            selected = task_particle_assets(procedural,assets)
            particle = bool(selected) or bool(data.get("particle_supports"))
            if selected and not data.get("particle_supports") and not data.get("asset_diagnostics_only"):
                data = particle_setup(data,assets,selected)
            provider.save(state,{"status":"evaluating","bindings":len(bindings),"particle_diagnostics":particle})
            if particle and data.get("particle_supports"):
                from .particle_refine import refine
                replay_root = batch/"scene-replays/embodiedgen"/name
                progress = replay_root/"rollout-status.json"
                current = read(progress) if progress.is_file() else {}
                index = current.get("round",1)
                summary = refine(batch,data,"embodiedgen",index,rounds,site)
                iteration = read(replay_root/"iteration-status.json")
                if iteration["status"] in ("awaiting_vlm","asset_repair_required","independent_replay_blocked"):
                    provider.save(state,iteration)
                    return RETRY_EXIT if iteration.get("retryable") else False
                if not summary:
                    raise RuntimeError(read(progress).get("error",iteration["status"]))
            elif particle:
                from .particle_asset_comparison import compare
                targets = data.get("physical_assets")
                if targets and not set(targets)<=assets.keys():
                    raise ValueError(f"Missing requested diagnostic assets: {sorted(set(targets)-assets.keys())}")
                summary = compare(procedural,tool,source,assets,targets=targets)
            else:
                arms = ("procedural","embodiedgen") if data.get("compare_procedural", True) else ("embodiedgen",)
                provider.save(tool/"status.json",read(procedural/"status.json"))
                for arm in arms:
                    native_run.run_scene(batch/arm,scene,rounds=rounds,replay_limit=rounds,review_visuals=arm=="embodiedgen")
                    result = read(batch/arm/name/"rollout-status.json")
                    if result["status"] == "blocked":
                        provider.save(state,result)
                        return RETRY_EXIT if result.get("retryable") else False
                summary = {arm:read(batch/arm/name/"rollout-status.json") for arm in arms}
            provider.save(tool/"asset-comparison.json",summary)
            if site and not (particle and data.get("particle_supports")):
                from .asset_comparison_gallery import publish
                publish(site,data,source,procedural,tool,summary)
            provider.save(state,{"status":"complete","particle_diagnostics":summary.get("status")=="particle_diagnostics",
                                 "full_scene_replay":summary.get("status")=="full_particle_replay","published":bool(site)})
            return True
        except Exception as exc:
            retryable = provider.retryable(exc)
            provider.save(state,{"status":"failed","error":f"{type(exc).__name__}: {exc}","retryable":retryable})
            print(name,type(exc).__name__,exc,flush=True)
            return RETRY_EXIT if retryable else False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--site",type=Path)
    parser.add_argument("--scene",action="append",help="Run only the named scenes from the campaign config")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--rounds",type=int,choices=range(2,11),default=10)
    args = parser.parse_args()
    config = read(args.config)
    rows = [row for row in config["scenes"] if not args.scene or row["scene"] in args.scene]
    names = {row["scene"] for row in rows}
    if not rows or len(rows)!=len(names) or args.workers<1 or args.scene and set(args.scene)!=names:
        parser.error("Specify unique scenes and at least one worker")
    batch = args.out.resolve()
    (batch/"procedural").mkdir(parents=True,exist_ok=True)
    jobs = [(batch,row,config["runtime"],args.rounds,args.site) for row in rows]
    with ProcessPoolExecutor(max_workers=min(len(jobs),args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as workers:
        results = list(workers.map(run_scene,jobs))
    return RETRY_EXIT if RETRY_EXIT in results else int(not all(results))


if __name__=="__main__":
    raise SystemExit(main())
