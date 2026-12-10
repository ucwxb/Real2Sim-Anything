"""Prepare a changed scene or action candidate from a measured failed Newton trial."""
import json
import re

import numpy as np

from r2s_newton.contract import digest
from . import provider
from .pipeline import SCHEMA, cached, check_review, read
from .sources import sheet


def recorded_controls_locked(root):
    evidence = root / "refinement-evidence.json"
    return evidence.is_file() and read(evidence).get("lock_recorded_controls") is True


def repair_fields(family, root):
    if recorded_controls_locked(root):
        return ("Keep the recorded robot motion, jaw calibration and registration fixed. "
                "Return oracle_adjustment: {} and express proposed changes as complete asset replacements.\n")
    if family == "egodex":
        registration = "registration_offset_m (absolute xyz in metres, each within +/-0.1 m)"
    else:
        registration = "The recorded robot frame is fixed. Omit registration_offset_m."
    return ("Use oracle_adjustment only for jaw_scale (absolute, 0.75 to 1.25). "
            + (f"EgoDex additionally supports {registration}. " if family == "egodex" else registration + " ")
            + "Use {} if keeping the current calibration. Specify changed asset geometry in replacements. "
              "Do not send other calibration fields.\n")


def candidate_edits(result, family, root, round_index):
    """Keep supported edits from a mixed proposal and retain any ignored fields for review."""
    supplied = result.get("oracle_adjustment", {})
    if not isinstance(supplied, dict):
        return result
    allowed = {"jaw_scale", "registration_offset_m"} if family == "egodex" else {"jaw_scale"}
    if recorded_controls_locked(root):
        allowed = set()
    ignored = supplied.keys() - allowed
    if not ignored:
        return result
    folder = root / f"round-{round_index:02d}" / "ignored-oracle-fields"
    folder.mkdir(exist_ok=True)
    evidence = {name: supplied[name] for name in sorted(ignored)}
    provider.save(folder / (digest(evidence) + ".json"), evidence)
    return result | {"oracle_adjustment": {name: supplied[name] for name in supplied.keys() & allowed}}


def merge_adjustment(prior, proposed):
    from .motion import calibration
    offset, scale = calibration(prior | proposed)
    return ({"jaw_scale": scale} if scale != 1 else {}) | ({"registration_offset_m": offset.tolist()} if offset.any() else {})


def runtime_detail(output, log=None):
    """Recover the underlying Kit physics callback error on the same failed replay."""
    path = output / "failure.json"
    if not path.exists():
        return None
    reason = json.loads(path.read_text())["detail"]
    if reason.startswith("Newton did not advance by "):
        if log is None:
            log = max(output.parent.glob("replay*.log"),key=lambda p:p.stat().st_mtime,default=None)
        if log and log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 65536))
                tail = stream.read().decode(errors="replace")
            # Ignore diagnostics from earlier ticks that were followed by successful progress.
            tail = tail.rsplit("PHYSICS_PROGRESS ",1)[-1]
            errors = re.findall(r"Simulation step error: ([^\r\n]+)",tail)
            if errors and reason in tail:
                reason += ". " + errors[-1]
    if re.search(r"Failed to allocate [\d,]+ bytes on device ['\"]cuda:[0-9]+['\"]",reason):
        return "Newton GPU allocation failed. "+reason
    return reason


def scene_failure(output):
    reason = runtime_detail(output)
    if not reason or reason.startswith("Newton GPU allocation failed."):
        return None
    if "Non-finite GPU state at " in reason:
        return reason
    # A working solver/readback with a uniform image can indicate initial occlusion.
    # Empty/uninitialized RGB buffers must be dealt with by runtime recovery.
    if "Missing valid RTX RGB" in reason and (output / "render_trajectory.npz").exists():
        logs=sorted(output.parent.glob("replay*.log"),key=lambda p:p.stat().st_mtime,reverse=True)
        if logs:
            with logs[0].open(errors="replace") as stream:
                if any("Out of GPU memory" in line or "Texture creation failed for the device" in line for line in stream):
                    return None
        import ast
        signals = ast.literal_eval(reason.split("readbacks: ", 1)[1])
        if all(len(shape) == 3 and min(shape[:2]) > 1 for shape, _ in signals.values()):
            return reason
    return None


def finite_prefix(output, solution, source, checks):
    path=output/"partial-trajectory.npz"
    if not path.is_file():
        return None
    from .native_review import tracking_errors
    spec=json.loads((solution/"task_spec.json").read_text())
    with np.load(path,allow_pickle=False) as data:
        frames=data["source_frame"]
        if not len(frames) or not np.array_equal(frames,np.arange(len(frames))):
            raise ValueError("Invalid failed replay frame sequence")
        last=int(frames[-1])
        motion={}
        for j,name in enumerate(data["object_names"].tolist()):
            xyz=data["object_xyz_m"][:,j].astype(float)
            displacement=np.linalg.norm(xyz-xyz[0],axis=1)
            moved=np.flatnonzero(displacement>.05)
            if not moved.size:
                continue
            first=int(moved[0])
            motion[name]=dict(first_frame_over_5cm=first,xyz_m=xyz[first].round(4).tolist(),
                              displacement_m=round(float(displacement[first]),4))
        return dict(last_complete_source_frame=last,last_finite_time_s=float(data["last_finite_time_s"]),
                    object_motion=motion,tracking=tracking_errors(spec,data["joint_position"],data["controls"],source,
                        [row for row in checks if row["frame"]<=last]))


def repair(folder, root, source, plan, assets, adjustment, number, reason):
    output = folder / "output"
    from .usd_assets import initial_support_overlaps
    from .native_review import previous_trial
    measured = {"runtime": reason, "initial_support_overlaps":initial_support_overlaps(assets),
                "previous_trial":previous_trial(root,number,assets)}
    checkpoint=output/"last-finite-state.json"
    if checkpoint.is_file():
        measured["last_finite_state"]=json.loads(checkpoint.read_text())
    metrics_path = output / "solver-metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        dt = metrics["solver"]["solver_dt_s"]
        contacts = {}
        for key in ("first_contact_over_penetration_limit", "worst_contact"):
            if metrics.get(key):
                contact = metrics[key]
                elapsed = contact["substep"] * dt
                contacts[key] = dict(contact, time_s=elapsed,
                                     source_frame=min(source["frames"]-1, int(elapsed*source["fps"])))
        measured["completed_solver"] = dict(steps=metrics["steps"], finite=metrics["finite"],
                                             max_penetration_m=metrics["max_penetration_m"], **contacts)
    trace = output / "robot_trajectory.npz"
    if trace.is_file():
        with np.load(trace, allow_pickle=False) as data:
            xyz = data["object_poses"][:, :, :3]
            if len(xyz) and np.isfinite(xyz).all():
                measured["object_first_final_xyz_m"] = {
                    n: [xyz[0, j].round(3).tolist(), xyz[-1, j].round(3).tolist()]
                    for j, n in enumerate(data["object_names"].tolist())
                }
    prefix=finite_prefix(output,folder/"solution",source,json.loads((root/"source_checks.json").read_text())["checks"])
    if prefix:
        measured["finite_control_prefix"]=prefix
    if source["family"]=="droid":
        from .droid import source_view_obstructions, stereo_landmarks
        measured["source_stereo_landmarks"]=stereo_landmarks(root,source,json.loads((root/"source_checks.json").read_text())["checks"])
        measured["blocked_real_stereo_targets"]=source_view_obstructions(root,assets,measured["source_stereo_landmarks"])
    elif source["family"]=="agibot":
        from .agibot_landmarks import source_landmarks
        measured["source_multiview_geometry"]=source_landmarks(source,json.loads((root/"source_checks.json").read_text())["checks"],output)
    elif source["family"]=="egodex":
        from .egodex_landmarks import contact_landmarks
        fit=output/"source/control-fit.json"
        if not fit.is_file():
            fit=folder/"solution/control-fit.json"
        if not fit.is_file():
            fit=root/"retarget.json"
        if fit.is_file():
            measured["source_pose_collision_geometry"]=json.loads(fit.read_text()).get("pose_collisions")
        measured["observed_human_contact_points"]=contact_landmarks(source,json.loads((root/"source_checks.json").read_text())["checks"],fit)
    if source["family"]=="egodex" and "Missing valid RTX RGB" in reason:
        from .egodex_visibility import failed_view
        visibility=failed_view(folder,source,assets)
        if visibility:
            measured["partial_ego_render"]=visibility
    provider.save(folder / "failed-physics.json", measured)
    next_round = root / f"round-{number+1:02d}"
    if "Non-finite GPU state at " in reason and not (next_round/"solution/task_spec.json").exists():
        from .native_run import refinement_substeps
        current = json.loads((folder/"solution/task_spec.json").read_text()).get("solver_substeps", 1)
        following = refinement_substeps(next_round)
        if following > current:
            provider.save(folder/"numerical-repair.json", {"previous_substeps":current, "next_substeps":following,
                "basis":reason, "scene_and_source_controls_preserved":True})
            return dict(replacements=[], oracle_adjustment=adjustment)
    if source["family"]=="egodex":
        from .dual_trajectory import compatible
        from .egodex_visibility import propose_clearance
        if visibility := measured.get("partial_ego_render"):
            if propose_clearance(folder, source, assets, adjustment, visibility):
                return dict(replacements=[], oracle_adjustment=adjustment)
        if compatible(folder, source, assets, adjustment):
            return dict(replacements=[], oracle_adjustment=adjustment)
    new_collision = (not (root/f"round-{number+1:02d}/solution/task_spec.json").exists()
                     and measured.get("last_finite_state",{}).get("first_contact_over_penetration_limit"))
    if (source["family"]=="egodex" and not (folder/"runtime-repair.json").exists()
            and ((folder/"next-retarget.json").exists() or new_collision)):
        from .dual_posture import propose_after_collision
        if propose_after_collision(folder,source,assets,adjustment):
            return dict(replacements=[],oracle_adjustment=adjustment)
    frames = np.linspace(0, source["frames"] - 1, 12, dtype=int)
    images = {"source " + k: sheet(v, frames) for k, v in source["videos"].items()}
    if measured.get("partial_ego_render", {}).get("encoded_frames", 0):
        last=measured["partial_ego_render"]["encoded_frames"]-1
        paired=np.linspace(0,last,6,dtype=int)
        images["recorded ego before readback failure"]=sheet(source["videos"]["ego"],paired)
        images["rendered ego before readback failure"]=sheet(output/"ego.mp4",paired)
        contacts = measured.get("completed_solver", {})
        for key in ("first_contact_over_penetration_limit", "worst_contact"):
            if key in contacts:
                frame = contacts[key]["source_frame"]
                paired = np.clip([frame-1, frame, frame+1], 0, last if frame <= last else source["frames"]-1)
                images[f"recorded ego {key} frame {frame}"]=sheet(source["videos"]["ego"],paired)
                if frame <= last:
                    images[f"rendered ego {key} frame {frame}"]=sheet(output/"ego.mp4",paired)
    before = digest([assets, merge_adjustment(adjustment, {})])
    def validate(result):
        check_review(result, plan["events"], assets, source["family"], native=True)
        replacements = {a["id"]: a for a in result["replacements"]}
        if any(e["verdict"]=="match" for e in result["events"]):
            raise ValueError("Incomplete Newton replay cannot establish a visual match")
        if digest([assets | replacements, merge_adjustment(adjustment, result.get("oracle_adjustment", {}))]) == before:
            raise ValueError("Propose a changed asset or a changed supported arm offset or jaw scale")
    from .physics_modeling import REPAIR_GUIDANCE
    prompt = ("The Newton rollout failed before a complete decoded simulation. Read the measured failure and "
              "source views. Propose a physical repair for the first divergence (asset pose, size, mass, "
              "overlap, blocked camera or a supported oracle adjustment). Preserve the original demonstration. "
              "Compare the last completed physics evidence and actual asset changes with the current divergence. "
              "Return JSON with diagnosis, predicted_effect, replacements [complete changed assets], "
              "and oracle_adjustment. The failure record already contains the evidence for this run. "
              + repair_fields(source["family"], root) + SCHEMA + "\n" + REPAIR_GUIDANCE + "\n" + json.dumps(dict(measured=measured, assets=assets, prior_adjustment=adjustment,
                                         events=[dict(event_index=i,description=e) for i,e in enumerate(plan["events"])],
                                         instruction=source["instruction"])))
    def propose(err):
        edits = candidate_edits(provider.request(root,"oracle",prompt+"\nValidation feedback: "+err,
                                images,round_index=number), source["family"], root, number)
        return edits | dict(events=[dict(event_index=i,verdict="uncertain",evidence=reason)
                                    for i in range(len(plan["events"]))])
    return cached(folder/"runtime-repair.json",propose,validate)
