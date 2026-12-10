"""Select measured repair candidates and run them without an interactive Codex turn."""
import fcntl
from urllib.error import URLError

import numpy as np

from r2s_newton.contract import digest
from . import droid, native_batch, native_run, provider, repeatability
from .asset_campaign import scene_lock
from .particle_scene_run import execute
from .particle_repairs import propose
from .pipeline import read


class AssetRepairRequired(RuntimeError):
    """The VLM found an asset problem with no configured, bounded replacement."""


def previous(folder):
    if (folder/"scene-replay-assessment.json").is_file():
        return read(folder/"scene-replay-assessment.json")
    progress = folder/"output/scene-particle-progress.json"
    return {"status":"incomplete_replay","last_particle_sample":read(progress) if progress.is_file() else None}


def choose(root, summary, remaining, tuning, *, origin=None):
    assessment = summary.get("assessment", {})
    review = assessment.get("event_review") or {}
    asset_faults = [(name, row) for name, row in review.get("materials", {}).items()
                    if row["action"] in ("appearance", "geometry", "contact", "parameters")]
    fault = min(asset_faults, key=lambda item: (item[1]["frame"], item[1]["action"]), default=None)
    if assessment.get("event_review_status") in ("completed","runtime_failure"):
        if fault and fault[1]["action"] == "geometry":
            remaining = [entry for entry in remaining if entry.get("trigger") == "geometry"]
        if (origin is not None and assessment.get("event_review_status")=="completed" and any(
                (m.get("source_vessel_grasp") or {}).get("mode")=="inside_outside_wall"
                for m in assessment.get("mechanisms",{}).values())):
            from .particle_asset_repair import propose_revision
            structural=propose_revision(root,origin,summary,tuning,None,registered_vessels_only=True)
            if structural:
                return structural
        repair = propose(root, summary, tuning, remaining, fault)
        if repair is None and origin is not None and assessment.get("event_review_status")=="completed":
            from .particle_asset_repair import propose_revision
            repair = propose_revision(root,origin,summary,tuning,fault)
        if repair is None and fault and fault[1]["action"] in ("appearance", "geometry"):
            row = fault[1]
            raise AssetRepairRequired(f'{row["action"]} at frame {row["frame"]} in {row["view"]}: {row["evidence"]}')
        return repair
    if not remaining:
        return None
    trigger = "numeric" if not assessment.get("numeric_contact_gate") else "event"
    for mechanism in assessment.get("mechanisms", {}).values():
        if "terminal_receiver_ml" in mechanism and not mechanism["passed"]:
            trigger = "retention" if mechanism["min_pre_lift_bottle_fraction"] < .95 else "transfer"
        elif "pinch_events" in mechanism and not mechanism["passed"]:
            staged = mechanism.get("staged_cloth_checks", {})
            if mechanism.get("visual_clearance", {}).get("passed") is False:
                raise AssetRepairRequired("Measured visual interpenetration; review geometry before another sweep")
            if staged.get("initial_grasp_passed") is False or staged.get("first_release_passed") is False:
                trigger = "pinch"
            elif staged.get("pinch_deformation_passed") is False or mechanism.get("peak_p95_tensile_strain", 0) > .20:
                trigger = "stretch"
            elif any(window["passed"] is False for window in staged.get("regrasps", [])):
                trigger = "regrasp"
            else:
                trigger = "fold" if mechanism["pinch_events"] else "pinch"
    return next((entry for entry in remaining if entry.get("trigger") == trigger), remaining[0])


def independently_verify(root, data, summary, limit, *, source=None):
    candidate = root/f"round-{summary['round']:02d}"
    if source is None:
        source = droid.load(native_batch.INPUTS/"droid",data["scene"])
    with scene_lock(root):
        comparison = candidate/"independent-particle-check.json"
        if comparison.is_file():
            return read(comparison)
        result = native_run.replay(candidate/"independent",root,source,None,None,digest(read(root/"input.json")),
                                   independent=True,replay_limit=limit)
        original = candidate/"output"
        rigid = repeatability.compare(original/"robot_trajectory.npz",result/"robot_trajectory.npz")
        with np.load(original/"scene-particle-trajectory.npz") as first,np.load(result/"scene-particle-trajectory.npz") as second:
            agreement = (set(first.files)==set(second.files) and
                         all(first[k].shape==second[k].shape and np.allclose(first[k],second[k],atol=1.e-4,rtol=1.e-4)
                             for k in first.files))
        receipt = {"rigid":rigid,"particle_trajectory_agrees":agreement,
                   "passed":rigid["trajectory_agrees"] and agreement}
        provider.save(comparison,receipt)
        return receipt


def refine(batch, data, variant, start, limit, site):
    root = batch/"scene-replays"/variant/data["scene"]
    root.mkdir(parents=True,exist_ok=True)
    with (root/".refinement.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return run(batch,data,variant,start,limit,site,root)


def run(batch, data, variant, start, limit, site, root):
    state = root/"iteration-status.json"
    planned = data.get("refinement_candidates",[])
    used = {read(path)["name"] for path in root.glob("round-*/particle-repair.json")}
    baseline = start
    summary = None
    tuning = data
    for prior in sorted(root.glob("round-*/particle-repair.json")):
        if int(prior.parent.name.split("-")[-1]) < start:
            tuning = tuning | read(prior)["overrides"]
    # Some campaigns explicitly spend the entire cap on adjustment when no
    # candidate has qualified. The default leaves one slot for a fresh reset.
    final_candidate = data.get("use_last_slot_for_adjustment", False)
    stop_reason = "round_limit"
    for index in range(start,limit + int(final_candidate)):
        folder = root/f"round-{index:02d}"
        pick = folder/"particle-repair.json"
        if pick.is_file():
            repair = read(pick)
            used.add(repair["name"])
            tuning = tuning | repair["overrides"]
        elif index!=baseline:
            if len(list((root/"replay-budget").glob("*.json"))) >= limit - int(not final_candidate):
                break
            options = [entry for entry in planned if entry["name"] not in used]
            try:
                repair = choose(root,summary,options,tuning,origin=batch/variant/data["scene"])
            except AssetRepairRequired as exc:
                provider.save(state,{"status":"asset_repair_required","round":summary["round"],"error":str(exc)})
                return summary
            except (URLError, TimeoutError, ValueError) as exc:
                provider.save(state, {"status":"awaiting_vlm","round":summary["round"],
                                      "error":f"Cloud repair proposal: {type(exc).__name__}: {exc}",
                                      "retryable":provider.retryable(exc)})
                return summary
            if repair is None:
                stop_reason = "repair_candidates_exhausted"
                break
            used.add(repair["name"])
            folder.mkdir(exist_ok=True)
            provider.save(pick,repair)
            tuning = tuning | repair["overrides"]
        consumed = len(list((root/"replay-budget").glob("*.json")))
        provider.save(state,{"status":"replaying","round":index,"remaining_budget":max(0,limit-consumed)})
        summary = execute((batch,tuning,variant,index,site,limit))
        rollout = read(root/"rollout-status.json")
        if rollout["status"]=="awaiting_vlm":
            provider.save(state,{"status":"awaiting_vlm","round":index,"error":rollout["error"],
                                 "retryable":rollout.get("retryable",False),
                                 "remaining_budget":max(0,limit-len(list((root/"replay-budget").glob("*.json"))))})
            return summary
        if not summary:
            summary = previous(folder) | {"round":index}
            if "Replay budget reached" in rollout.get("error",""):
                break
            if not data.get("local_only",False) and summary["status"]=="incomplete_replay":
                summary["assessment"] = {"event_review_status":"runtime_failure",
                                         "runtime_error":rollout.get("error","Unknown runtime failure"),
                                         "last_particle_sample":summary["last_particle_sample"]}
            continue
        assessment = summary["assessment"]
        if assessment["passed"] or (data.get("local_only",False) and assessment["mechanics_passed"]):
            try:
                independent = independently_verify(root,tuning,summary,limit)
            except RuntimeError as exc:
                provider.save(state,{"status":"independent_replay_blocked","round":index,"error":str(exc)})
                return summary
            verified = assessment["passed"] and independent["passed"]
            provider.save(state,{"status":"verified" if verified else "qualification_pending","round":index,
                                 "event_review":assessment["event_review_status"],"independent":independent["passed"]})
            if verified or data.get("local_only",False):
                return summary
            summary["assessment"]["independent_replay"] = independent
    provider.save(state,{"status":stop_reason,"last_round":summary["round"] if summary else start})
    return summary if summary and summary["status"]=="full_particle_replay" else None
