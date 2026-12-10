"""Replay a particle scene against the episode's recorded robot controls from reset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil

import numpy as np

from r2s_newton.contract import digest
from . import droid, native_batch, native_run, provider
from .asset_campaign import mirror_inputs, scene_lock
from .asset_comparison_gallery import publish, verified_video
from .material_review import audit_colors, inspect
from .particle_scene_results import assess
from .physics_modeling import kind
from .pipeline import read
from .sam_embodiedgen import file_digest
from .scene import ident


def finalize(batch, data, source, root, round_index, result, site, *, use_gpt=True):
    for view in source["videos"]:
        verified_video(result/(view+".mp4"),source["frames"],int(source["fps"]))
    audit_colors(root,result,source,data)
    with np.load(result/"scene-particle-trajectory.npz",allow_pickle=False) as trajectory:
        if not trajectory.files or any(len(trajectory[k])!=source["frames"] for k in trajectory.files):
            raise ValueError("Particle trace and source clock disagree")
    assessment = assess(root,result,source,data,use_gpt=False)
    provider_ready = bool(os.environ.get("R2S_API_KEY"))
    if use_gpt:
        assessment["event_review_status"] = "pending" if provider_ready else "not_configured"
    summary = {"status":"full_particle_replay","round":round_index,"frames":source["frames"],"assessment":assessment}
    provider.save(result.parent/"scene-replay-assessment.json",summary)
    if use_gpt and provider_ready:
        summary["assessment"] = assess(root,result,source,data)
        provider.save(result.parent/"scene-replay-assessment.json",summary)
    if site is not None and (not use_gpt or summary["assessment"]["event_review_status"]=="completed"):
        publish(site,data,source,batch/"procedural"/data["scene"],root,summary)
    return summary


def align_cloth_support_visual(asset, indices, support, rest):
    """Keep the calibrated cloth support clear of separately authored appliance trim."""
    from .cloth_validation import overlapping_parts

    if abs(asset["rotation_rad"][0])+abs(asset["rotation_rad"][1])>1.e-8:
        raise ValueError("Align cloth trim on a level appliance only")
    parts=list(asset["parts"])
    top=support["center_m"][2]+support["half_size_m"][2]
    for i in indices:
        part=parts[i]
        if part["shape"]!="box" or any(abs(v)>1.e-8 for v in part["rotation_rad"][:2]):
            raise ValueError("Cloth trim repair requires reviewed level visual boxes")
        size,offset=list(part["size"]),list(part["offset_m"])
        previous_top=asset["position_m"][2]+offset[2]+size[2]
        offset[2]-=max(0.,previous_top-(top-.001))
        parts[i]=part|{"offset_m":offset}
    result=asset|{"parts":parts}
    if hits:=overlapping_parts(result,rest):
        raise ValueError(f"Visible support pieces still intersect the cloth rest surface: {hits}")
    return result


def particle_inputs(root, data):
    setup = {"selected":data["physical_assets"],"supports":data["particle_supports"],
             "collision_parts":data["collision_parts"],"subdivisions":data.get("cloth_subdivisions"),
             "fluid_discretization":data.get("fluid_discretization"),
             "cloth_discretization":data.get("cloth_discretization"),
             "pinch_constraint":data.get("pinch_constraint",False),
             "pinch_radius_scale":data.get("pinch_radius_scale",1.)}
    if data.get("droid_gripper_response") is not None:
        setup["droid_gripper_response"]=data["droid_gripper_response"]
    specs = {entry["id"]:read(root/"assets"/(entry["id"]+".json")) for entry in read(root/"plan.json")["assets"]}
    if data.get("asset_revisions"):
        from .particle_asset_repair import revision
        for name,key in data["asset_revisions"].items():
            updated = revision(root,name,key)
            if name not in specs or kind(updated)!=kind(specs[name]):
                raise ValueError("Asset revision must retain the scene inventory and physics kind")
            specs[name] = updated
    fit_hash = data.get("source_cloth_fit_sha256")
    from .cloth_validation import asset_policies
    policy_path=root/"cloth-repair-policy.json"
    policy_document=read(policy_path) if policy_path.is_file() else data.get("cloth_policy",{})
    deformables=[name for name in setup["selected"] if kind(specs[name])=="deformable"]
    policies=asset_policies(policy_document,deformables[0] if len(deformables)==1 else None)
    if not set(policies)<=set(deformables):
        raise ValueError("Cloth validation policy references an asset without deformable physics")
    if policies:
        setup["cloth_discretization"]=(setup["cloth_discretization"] or {})|{"policies_by_asset":policies}
    if candidate := data.get("cloth_material_candidate"):
        setup["cloth_discretization"] = (setup["cloth_discretization"] or {}) | {
            "appearance_candidate": ident(candidate),
        }
    if candidates := data.get("cloth_material_candidates"):
        if not set(candidates) <= set(deformables):
            raise ValueError("Material candidates must refer to selected deformable assets")
        setup["cloth_discretization"] = (setup["cloth_discretization"] or {}) | {
            "appearance_candidates": {name: ident(path) for name, path in candidates.items()},
        }
    fitted_support = None
    for name,scale in data.get("vessel_axial_scale",{}).items():
        from .scene_particle_setup import scale_upright_vessel
        specs[name] = scale_upright_vessel(specs[name],scale)
    for name,offset in data.get("asset_offsets_m",{}).items():
        spec = specs[name]
        specs[name] = spec|{"position_m":(np.asarray(spec["position_m"])+offset).tolist()}
    for name,scale in data.get("asset_contact_friction_scales",{}).items():
        spec = specs[name]
        if kind(spec)!="rigid" or not spec["dynamic"] or not 1. <= scale <= 1.5:
            raise ValueError(f"Invalid bounded contact-friction scale for {name}")
        parts = []
        for part in spec["parts"]:
            friction = part.get("friction", [.8, .01, .001])
            value = max(friction[0], min(1.5, friction[0]*scale))
            parts.append(part | {"friction": [value, *friction[1:]]})
        specs[name] = spec | {"parts": parts}
    if fit_hash:
        fit_name = data.get("source_cloth_fit_file","fit.json")
        if not isinstance(fit_name,str) or Path(fit_name).name!=fit_name or not fit_name.endswith(".json"):
            raise ValueError("Source cloth fit must be a local JSON file name")
        fit_path = root/"cloth-source-fit"/fit_name
        if file_digest(fit_path)!=fit_hash:
            raise ValueError("Source cloth fit changed since the candidate was sealed")
        fit = read(fit_path)
        name, fitted_support = fit["asset"],fit["support_asset"]
        if (fit["schema"]!="source_outline_v1" or fit["source_twin"]!=digest(read(root/"input.json")) or
            setup["supports"].get(name)!=fitted_support):
            raise ValueError("Source cloth fit belongs to a different episode, asset or support")
        box = fit["support"]
        policy=policies.get(name,{})
        if policy.get("source_fit_sha256",fit_hash)!=fit_hash:
            raise ValueError("Cloth repair checks must be re-reviewed for the new rest mesh")
        support = specs[fitted_support]
        top = support["parts"][setup["collision_parts"][fitted_support][0]]
        if top["shape"]!="box":
            raise ValueError("Source cloth reconstruction needs a box support surface")
        specs[fitted_support] = support|{"position_m":box["center_m"],"rotation_rad":[0.,0.,float(np.deg2rad(box["yaw_deg"]))],
                    "parts":[top|{"size":box["half_size_m"],"offset_m":[0.,0.,0.],"rotation_rad":[0.,0.,0.]}]}
        visual=data.get("source_cloth_support_visual") or policy.get("support_visual")
        if visual:
            appliance=visual["asset"]
            if appliance==fitted_support or setup["collision_parts"].get(appliance):
                raise ValueError("The visual trim repair must leave the calibrated collision box unchanged")
            rest=np.asarray(fit["xyz_m"])+[0,0,specs[name]["physics"]["parameters"]["particle_radius_m"]]
            specs[appliance]=align_cloth_support_visual(specs[appliance],visual["parts"],box,rest)
        setup["collision_parts"] = setup["collision_parts"]|{fitted_support:[0]}
        setup["cloth_discretization"] = (setup["cloth_discretization"] or {}) | {
            "rest_surface":"source_outline","source_fit":fit,"source_fit_sha256":fit_hash}
    for name,parameters in data.get("particle_parameters",{}).items():
        if name not in setup["selected"]:
            raise ValueError("Repair parameters must target a selected particle asset")
        spec = specs[name]
        physics = spec["physics"]
        if not parameters.keys()<=physics["parameters"].keys():
            raise ValueError("Unknown particle material parameter")
        specs[name] = spec|{"physics":physics|{"parameters":physics["parameters"]|parameters}}
    moving = (set(data["rigid_motion"])|set(setup["selected"]))-{fitted_support}
    for asset, spec in specs.items():
        if asset not in moving and kind(spec) in ("rigid","hinge"):
            fixed = spec|{"dynamic":False}
            fixed.pop("physics",None)
            specs[asset] = fixed
    return specs,setup


def execute(job):
    batch, data, variant, round_index, site, limit = job
    name = data["scene"]
    source = droid.load(native_batch.INPUTS/"droid",name)
    root = batch/"scene-replays"/variant/name
    origin = batch/variant/name
    with scene_lock(root):
        state = root/"rollout-status.json"
        use_gpt = not data.get("local_only", False)
        if use_gpt and not os.environ.get("R2S_API_KEY"):
            provider.save(state, {"status":"awaiting_vlm","round":round_index,
                                  "error":"R2S_API_KEY is required for the default cloud VLM pipeline"})
            return False
        if not data.get("staged_inputs", False):
            mirror_inputs(origin,root)
            if (origin/"meshes").is_dir() and not (root/"meshes").exists():
                shutil.copytree(origin/"meshes",root/"meshes")
        if use_gpt:
            provider.save(state, {"status":"source_material_review","round":round_index})
            try:
                inspect(root,read(root/"plan.json"),source,hints=data.get("material_hints"))
            except (OSError,ValueError) as exc:
                provider.save(state, {"status":"awaiting_vlm","round":round_index,
                                      "error":f"Source material review: {type(exc).__name__}: {exc}",
                                      "retryable":provider.retryable(exc)})
                return False
        specs,setup = particle_inputs(root,data)
        candidate = root/f"round-{round_index:02d}"
        deformables={key for key in setup["selected"] if kind(specs[key])=="deformable"}
        reviewed=set((setup.get("cloth_discretization") or {}).get("policies_by_asset",{}))
        if deformables-reviewed and not (candidate/"solution/task_spec.json").is_file():
            error="New deformable full replay requires per-asset validation: "+", ".join(sorted(deformables-reviewed))
            provider.save(state,{"status":"validation_required","round":round_index,"error":error})
            raise ValueError(error)
        provider.save(state,{"status":"replaying","round":round_index})
        try:
            result = native_run.replay(candidate,root,source,specs, data.get("oracle_adjustment",{}),
                                       digest(read(root/"input.json")),replay_limit=limit,particle_setup=setup,
                                       rigid_options=data.get("rigid_options"),
                                       reserve_independent=not (
                                           data.get("use_last_slot_for_adjustment",False) and round_index==limit
                                       ))
            if use_gpt:
                provider.save(state,{"status":"vlm_review","round":round_index})
            summary = finalize(batch,data,source,root,round_index,result,site,use_gpt=use_gpt)
            reviewed = summary["assessment"]["event_review_status"]
            waiting = use_gpt and reviewed!="completed"
            provider.save(state,{"status":"awaiting_vlm" if waiting else "completed_replay","round":round_index,
                                 "frames":source["frames"],"qualified":False,
                                 "published":site is not None and not waiting,
                                 "candidate_passed":summary["assessment"]["passed"],
                                 **({"error":"Cloud event and material review: "+
                                             summary["assessment"].get("event_review_error", reviewed),
                                     "retryable":summary["assessment"].get("event_review_retryable", False)}
                                    if waiting else {})})
            return summary
        except Exception as exc:
            provider.save(state,{"status":"blocked","round":round_index,"error":f"{type(exc).__name__}: {exc}"})
            print(name,type(exc).__name__,exc,flush=True)
            return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--scene",action="append")
    parser.add_argument("--site",type=Path)
    parser.add_argument("--variant",choices=("procedural","embodiedgen"),default="embodiedgen")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--round",type=int,default=1,choices=range(1,10))
    parser.add_argument("--rounds",type=int,default=10,choices=range(2,11))
    parser.add_argument("--refine",action="store_true")
    parser.add_argument("--local-only",action="store_true",help="Run mechanics diagnostics without cloud VLM review")
    args = parser.parse_args()
    jobs = [(args.out.resolve(),data | ({"local_only":True} if args.local_only else {}),
             args.variant,args.round,args.site,args.rounds) for data in read(args.config)["scenes"]
            if not args.scene or data["scene"] in args.scene]
    if not jobs or not args.workers>0 or args.round>=args.rounds:
        parser.error("Select a configured scene, positive worker count, and reserve a round for independent replay")
    with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(execute_refinement if args.refine else execute,jobs))
    status_name = "iteration-status.json" if args.refine else "rollout-status.json"
    statuses = [read(batch/"scene-replays"/variant/data["scene"]/status_name)
                for batch,data,variant,*_ in jobs]
    if any(state.get("retryable") for state in statuses):
        from .background import RETRY_EXIT
        return RETRY_EXIT
    return int(not all(result and state["status"] not in
                       ("awaiting_vlm","asset_repair_required","independent_replay_blocked")
                       for result,state in zip(results,statuses)))


def execute_refinement(job):
    from .particle_refine import refine
    batch,data,variant,start,site,limit = job
    return refine(batch,data,variant,start,limit,site)


if __name__=="__main__":
    raise SystemExit(main())
