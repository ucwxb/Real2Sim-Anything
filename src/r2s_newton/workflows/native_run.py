"""Run up to 30 source-checked USD/Newton revisions per selected scene."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import re
from pathlib import Path
import shutil
import time

import mujoco as mj
import numpy as np

from r2s_newton.contract import read_json as read
from r2s_newton import host
from r2s_newton.contract import Blocked, digest, inventory
from . import dual_franka, egodex_landmarks, native_execution, provider
from .motion import targets
from .native_batch import INPUTS, REAL, ROBOT, catalog, droid, load
from .native_review import assess
from . import native_failure
from .physics_modeling import REPAIR_GUIDANCE
from .usd_scene import assemble


def solver_contacts(root, fingerprint):
    path=root/"contact-calibration.json"
    if not path.is_file():
        return False
    decision=read(path)
    return decision["source_fingerprint"]==fingerprint and decision["selected"]=="solver_native"


def contact_budget(candidate, default):
    peak=0
    for folder in candidate.parent.glob("round-*"):
        if folder.name>=candidate.name:
            continue
        for path in folder.glob("replay*.log"):
            with path.open(errors="replace") as stream:
                for line in stream:
                    if "exceeded MJWarp limit" in line:
                        match=re.search(r"Number of Newton contacts \((\d+)\) exceeded MJWarp limit",line)
                        if match:
                            peak=max(peak,int(match[1]))
        metrics=folder/"output/physics.json"
        if metrics.exists():
            values=read(metrics)
            if values["contacts_peak"]>=values["contacts_capacity"]:
                peak=max(peak,values["contacts_peak"])
    return max(default, 1<<peak.bit_length()) if peak else default


def refinement_substeps(candidate):
    """Refine integration after a measured nonfinite run. Preserve source clocks and grasp compliance."""
    count=1
    for folder in candidate.parent.glob("round-*"):
        if folder.name>=candidate.name:
            continue
        spec_file=folder/"solution/task_spec.json"
        if not spec_file.is_file():
            continue
        spec=read(spec_file)
        current=spec.get("solver_substeps",1)
        count=max(count,current)
        failed=folder/"failed-physics.json"
        if failed.is_file() and "Non-finite GPU state" in read(failed).get("runtime",""):
            count=max(count,min(4,current*2))
    return count


def replay(candidate, scene_root, source, assets, adjustment, fingerprint, *, independent=False, queued_program=None,
           replay_limit=None, particle_setup=None, prepare_only=False, rigid_options=None,
           reserve_independent=True):
    candidate.mkdir(parents=True,exist_ok=True)
    result=candidate/"output"
    if independent:
        original=candidate.parent
        key=read(original/"output/physics.json")["compiled_key"]
        comp=next((path.parent for path in original.glob("compiled-*/manifest.json") if read(path)["key"]==key), None)
        if comp is None:
            raise Blocked("Original compiler fingerprint missing for independent replay")
        code_key=read(comp/"manifest.json")["inputs"]["adapter_hash"][:14]
        if (result/"physics.json").is_file() and read(result/"physics.json")["compiled_key"]!=key:
            result.rename(candidate/("different-program-"+str(time.time_ns())))
    if (result/"physics.json").is_file():
        return result
    if not prepare_only and result.is_dir() and any(result.iterdir()):
        result.rename(candidate/("failed-output-"+str(time.time_ns())))
    render_from=None
    if not independent:
        solution=candidate/"solution"
        from .physics_candidates import stage_particle_assets
        missing_backend = stage_particle_assets(candidate, scene_root, assets, fingerprint) if particle_setup is None else ()
        if missing_backend:
            raise Blocked("The native Newton MuJoCo replay has no coupled solver for " + ", ".join(missing_backend)
                          + ". Staged geometry and source measurements are in physics-candidates.")
        if not (solution/"task_spec.json").is_file():
            import tempfile
            model=None
            if source["family"]=="droid":
                from .motion import calibration
                _,scale=calibration(adjustment)
                q,fit,camera=droid.targets(source,scale,response=(particle_setup or {}).get("droid_gripper_response"))
            else:
                robot={"egodex":scene_root.parent/"kinematics/dual-franka/scene.xml",
                       "agibot":REAL/ROBOT}[source["family"]]
                model=(dual_franka.clearance_model(robot,assets) if source["family"]=="egodex"
                       else mj.MjModel.from_xml_path(str(robot)))
                from . import dual_posture, dual_trajectory
                from .egodex_visibility import clearance_trial, preceding_clearance
                clearance = preceding_clearance(candidate, assets, adjustment) if source["family"]=="egodex" else None
                decision=dual_posture.preceding(candidate) if source["family"]=="egodex" else None
                corrected=dual_trajectory.preceding(candidate,source,assets,adjustment) if source["family"]=="egodex" else None
                if clearance:
                    previous, record = clearance
                    q, fit, camera = clearance_trial(model, source, adjustment, previous, record["recipe"])
                    fit["camera_clearance"] = record
                    fit["pose_collisions"] = dict(reference=record["baseline_collisions"], selected=record["selected_collisions"],
                                                   max_approach_adjustment_degrees=180, fixed_scene_geometry=True)
                elif corrected:
                    q,fit,camera=dual_trajectory.apply(model,source,*corrected)
                elif decision and decision.get("candidate_inputs")==digest([assets,adjustment]):
                    q,fit,camera=dual_posture.apply(model,source,adjustment,decision)
                elif decision:
                    q,fit,camera=targets(model,source,adjustment)
                    revised=dual_posture.apply(model,source,adjustment,decision)
                    if dual_posture.preserves_tracking(fit,revised[1]) and dual_posture.improves(
                            fit["pose_collisions"]["selected"],revised[1]["pose_collisions"]["selected"]):
                        revised[1]["pose_collisions"]["reference"]=fit["pose_collisions"]["selected"]
                        q,fit,camera=revised
                else:
                    q,fit,camera=targets(model,source,adjustment)
            with tempfile.TemporaryDirectory(dir=candidate) as tmp:
                built=Path(tmp)/"solution"
                particle_options = {"particle_setup":particle_setup} if particle_setup is not None else {}
                assemble(built,scene_root,source,assets,q,camera,kinematic_model=model,**particle_options)
                if fit is not None:
                    provider.save(built/"control-fit.json",fit)
                spec=read(built/"task_spec.json")
                if solver_contacts(scene_root,fingerprint):
                    spec["contact_generation"]="solver_native"
                if fit and "passive_initial" in fit:
                    spec["robots"][0]["passive_initial"]=fit["passive_initial"]
                if fit and "linkage" in fit:
                    spec["robots"][0]["passive_initial"]={j:v for hand in fit["linkage"].values()
                                                         for j,v in hand["passive_initial"].items()}
                spec["nconmax"]=contact_budget(candidate,spec["nconmax"])
                substeps=refinement_substeps(candidate)
                if particle_setup is not None:
                    spec["nconmax"] = max(spec["nconmax"],8192)
                    substeps = max(substeps,4)
                if substeps>spec.get("solver_substeps",1):
                    spec["grasp_contact_time_s"]=2/(spec["physics_hz"]*spec.get("solver_substeps",1))
                    spec["solver_substeps"]=substeps
                if rigid_options:
                    if particle_setup is None or not rigid_options.keys() <= {"contact_generation","grasp_contact_time_s"}:
                        raise ValueError("Unexpected particle replay rigid options")
                    spec.update(rigid_options)
                provider.save(built/"task_spec.json",spec)
                built.rename(solution)
        from r2s_newton.render_checkpoint import find_program
        comp,render_from=find_program(candidate,solution,fingerprint)
        if comp is None and queued_program is not None:
            comp = queued_program
        if comp is None:
            code_key=host.adapter_digest()[:14]
            comp=candidate/("compiled-"+code_key)
            host.compile_program(solution,comp,fingerprint,candidate/("compile-"+code_key+".log"),timeout=300)
        else:
            code_key=read(comp/"manifest.json")["inputs"]["adapter_hash"][:14]
    else:
        for receipt in sorted(candidate.glob("failed-output-*/render-checkpoint.json"),reverse=True):
            if read(receipt)["compiled_key"]==key:
                render_from=receipt.parent
                break
    if prepare_only:
        return comp
    if replay_limit is not None and render_from is None:
        receipts = scene_root / "replay-budget"
        receipts.mkdir(exist_ok=True)
        consumed = len(list(receipts.glob("*.json")))
        if consumed >= replay_limit - (reserve_independent and not independent):
            raise Blocked("Replay budget reached" + ("; the final slot is reserved for independent verification"
                                                   if reserve_independent and not independent else ""))
        receipt = {"candidate": str(candidate.relative_to(scene_root)), "independent": independent}
        if not reserve_independent and not independent:
            receipt["purpose"] = "complete progress video without independent verification"
        provider.save(receipts / f"{consumed+1:02d}.json",receipt)
    execution_options = {"max_attempts": 1} if replay_limit is not None else {}
    code=native_execution.execute(comp,result,candidate/("replay-"+code_key+".log"),render_from=render_from,
                                  **execution_options)
    if code or not (result/"physics.json").is_file():
        raise RuntimeError(native_failure.runtime_detail(result,candidate/("replay-"+code_key+".log"))
                           or f"Newton runtime exited {code}")
    return result


def queued_round(root, prior, source, fingerprint, *, blocked=False):
    """Resume a frozen queued round or use the measured output from a blocked round."""
    from .motion import calibration

    index = prior["round"]
    if prior["status"] != ("blocked" if blocked else "replaying") or type(index) is not int or not 1 <= index <= 30:
        raise Blocked("The scene does not have a waiting native round")
    folder = root / f"round-{index:02d}"
    output = folder/"output"
    completed = output/"physics.json"
    checkpoint = output/"render-checkpoint.json"
    if any(output.glob("*")) and not (completed.is_file() or (blocked and (
            checkpoint.is_file() or (output/"failure.json").is_file()))):
        raise Blocked("The waiting round has incomplete output")
    proof = completed if completed.is_file() else checkpoint
    completed_key = read(proof)["compiled_key"] if proof.is_file() else None
    solution = folder/"solution"
    program = inventory(solution)
    candidates = sorted(folder.glob("compiled-*/manifest.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    image = host.image_id()
    compiled = next((p.parent for p in candidates if
                     (inputs := read(p)["inputs"])["program"] == program
                     and inputs["twin_fingerprint"] == fingerprint and inputs["image_id"] == image
                     and (completed_key is None or read(p)["key"] == completed_key)), None)
    if compiled is None:
        raise Blocked("No frozen compiler snapshot matches the waiting round")
    fit = read(solution/"control-fit.json")
    adjustment = {}
    if fit["jaw_scale"] != 1:
        adjustment["jaw_scale"] = fit["jaw_scale"]
    if source["family"] == "egodex":
        _, original = dual_franka.source_registration(source["motion"], np.zeros(3))
        offset = np.round(np.asarray(fit["registration_t_m"])-original, 12)
        if offset.any():
            adjustment["registration_offset_m"] = offset.tolist()
    calibration(adjustment)
    return index, read(solution/"asset-specs.json"), adjustment, compiled


def run_scene(batch, scene, *, resume_queued=False, resume_blocked=False, rounds=30, replay_limit=None,
              review_visuals=None):
    root=batch/scene[0]
    while not (root/"source_checks.json").exists() or read(root/"status.json")["status"]!="ready_for_usd_assembly":
        time.sleep(20)
    with (root/".native-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        state=root/"rollout-status.json"
        prior = {}
        if state.is_file():
            prior=read(state)
            if prior.get("status")=="round_limit":
                return
            if prior.get("status")=="accepted" and (root/"delivery/manifest.json").is_file():
                return
        source=droid.load(INPUTS/"droid",scene[0]) if scene[1]=="droid" else load(scene,REAL,INPUTS/"egodex",False)
        if scene[1]=="egodex":
            source.update(embodiment="dual_franka",gripper_mapping="independent left/right native Panda hands")
        if scene[1]=="agibot":
            source.update(embodiment="AgiBot G1",gripper_mapping="measured encoders, inverse G1 opening driver")
        if source["family"] == "droid":
            # The original supplier layer has millimetric gripper links and no authored link inertia.
            # Retain the failed imported program before rebuilding from the calibrated source robot.
            from pxr import Usd
            first = root / "round-01"
            robot_layer = first / "solution/robots/franka_robotiq.usdc"
            if robot_layer.is_file():
                robot_stage = Usd.Stage.Open(str(robot_layer))
                metric = robot_stage.GetDefaultPrim().GetCustomDataByKey("metricDroidSource")
                if not metric and not (first/"output/physics.json").exists():
                    archived = root / "runtime-archive"
                    archived.mkdir(exist_ok=True)
                    first.rename(archived/("vendor-gripper-"+str(time.time_ns())))
        plan=read(root/"plan.json")
        assets={a["id"]:read(root/"assets"/(a["id"]+".json")) for a in plan["assets"]}
        fingerprint=digest(read(root/"input.json"))
        adjustment={}
        baseline_fit = root/"round-01/solution/control-fit.json"
        if source["family"]=="droid" and baseline_fit.is_file():
            fit = read(baseline_fit)
            if "jaw_scale" in fit:
                adjustment = native_failure.merge_adjustment({},{"jaw_scale":fit["jaw_scale"]})
        first_round, frozen = 1, None
        if resume_queued or resume_blocked:
            first_round, assets, adjustment, frozen = queued_round(root, prior, source, fingerprint, blocked=resume_blocked)
            print(f"{scene[0]} resuming round {first_round} with {frozen.name}", flush=True)
        for index in range(first_round,rounds+1):
            folder=root/f"round-{index:02d}"
            if (replay_limit is not None and len(list((root/"replay-budget").glob("*.json"))) >= replay_limit-1
                    and not (folder/"output/physics.json").is_file()
                    and not (folder/"output/render-checkpoint.json").is_file()):
                break
            candidate_spec=folder/"solution/task_spec.json"
            queued=(not (frozen is not None and index == first_round)
                    and not any((folder/"output").glob("*"))
                    and not any(folder.glob("failed-output-*/render-checkpoint.json")))
            placements={}
            previous=root/f"round-{index-1:02d}"
            fixed_repair=source["family"]=="egodex" and any((previous/name).is_file() for name in
                ("camera-clearance-repair.json", "numerical-repair.json"))
            if index>1 and queued and not fixed_repair:
                previous=root/f"round-{index-1:02d}"
                if source["family"]=="droid":
                    from .droid_opening import isolated_release
                    if isolated_release(root,previous):
                        assets=read(previous/"solution/asset-specs.json")
                        adjustment={"jaw_scale":read(previous/"solution/control-fit.json")["jaw_scale"]}
                    else:
                        placements=droid.register_start_positions(root,previous,source,assets)
                elif source["family"]=="egodex":
                    placements=egodex_landmarks.register_start_positions(root,previous,source,assets,adjustment)
            expected=assets|{name:assets[name]|{"position_m":r["new_xyz_m"]} for name,r in placements.items()}
            if queued and index>1 and source["family"]=="agibot":
                from .agibot_landmarks import held_assembly, register_load
                record=held_assembly(root)
                if record and record["round"]==index:
                    expected=register_load(expected,record)
            if queued and index>1 and source["family"]=="egodex" and not fixed_repair:
                from .egodex_wearable import expected as bind_wearable
                expected=bind_wearable(root,expected)
            if queued and source["family"]=="droid":
                expected=droid.measured_assets(root,expected)
                placements={n:r for n,r in placements.items() if expected[n]["position_m"]==r["new_xyz_m"]}
            if candidate_spec.is_file() and queued:
                spec=read(candidate_spec)
                from .agibot_camera import untested_wrist_mount
                limited=source["family"]=="agibot" and ("passive_initial" not in spec["robots"][0]
                        or not (folder/"solution/control-fit.json").is_file()
                        or read(folder/"solution/control-fit.json").get("gripper_control_source")!="action/effector/position"
                        or not (folder/"solution/camera-mounts.json").is_file()
                        or untested_wrist_mount(read(folder/"solution/camera-mounts.json")))
                droid_fit=folder/"solution/control-fit.json"
                from .droid_camera_release import bound_cameras
                from .droid_opening import bound as opening_bound
                from .usd_surface_print import bound as print_bound
                droid_controller_required=source["family"]=="droid" and (not spec["robots"][0].get("gravity_compensation_dofs")
                    or bound_cameras(root)!=bound_cameras(root,folder/"solution")
                    or not opening_bound(root,folder/"solution")
                    or not print_bound(root,folder/"solution",expected)
                    or not spec["robots"][0].get("joint_mechanics")
                    or not (folder/"solution/wrist-calibration.json").is_file()
                    or not droid_fit.is_file() or read(droid_fit).get("width_mapping")!="inverse collision-face gap"
                    or (source.get("gripper_action") is not None and
                        read(droid_fit).get("gripper_control_source") not in ("action_dict.gripper_position", "action_dict.target_gripper_position")))
                capacity=spec.get("nconmax",2048)
                resize=(contact_budget(folder,capacity)>capacity
                        or refinement_substeps(folder)>spec.get("solver_substeps",1))
                fit_file=folder/"solution/control-fit.json"
                control_fit=read(fit_file) if source["family"]=="egodex" and fit_file.is_file() else {}
                pose_fit=control_fit.get("pose_collisions",{})
                fit_required=source["family"]=="egodex" and (not pose_fit.get("fixed_scene_geometry")
                            or ("max_approach_adjustment_degrees" not in pose_fit and not control_fit.get("trajectory_repair")))
                if source["family"] == "egodex" and index > 1:
                    from .dual_trajectory import preceding
                    incoming = preceding(folder, source, expected, adjustment)
                    if incoming and control_fit.get("trajectory_repair") != incoming[1]["controls_sha256"]:
                        fit_required = True
                registration_changed=False
                if index>1 and source["family"]=="agibot":
                    from .agibot_landmarks import load_bound
                    registration_changed=not load_bound(root,folder/"solution")
                authored=folder/"solution/asset-specs.json"
                if index>1 and source["family"] in ("droid","egodex") and authored.is_file():
                    registration_changed=digest(expected)!=digest(read(authored))
                from .usd_assets import missing_opacity_bindings
                missing_material = authored.is_file() and missing_opacity_bindings(folder/"solution",read(authored))
                generator_changed=solver_contacts(root,fingerprint) and spec.get("contact_generation")!="solver_native"
                from .usd_scene import calibrated_lighting
                lighting=calibrated_lighting(root)
                local_lighting=folder/"solution/lighting-calibration.json"
                lighting_changed=lighting and (not local_lighting.is_file() or read(local_lighting)!=lighting)
                if (limited or resize or fit_required or registration_changed or droid_controller_required or missing_material or generator_changed or lighting_changed) and not any((folder/check).exists() for check in
                        ("runtime-repair.json","failed-physics.json","comparison.json","event-audit.json")):
                    archived=root/"runtime-archive"
                    archived.mkdir(exist_ok=True)
                    folder.rename(archived/(f"queued-controller-round-{index:02d}-"+str(time.time_ns())))
            if candidate_spec.is_file() and (folder/"solution/asset-specs.json").is_file():
                assets=read(folder/"solution/asset-specs.json")
            elif not candidate_spec.is_file():
                assets=expected
                if placements:
                    folder.mkdir(exist_ok=True)
                    record="stereo-placement.json" if source["family"]=="droid" else "ego-placement.json"
                    provider.save(folder/record,placements)
            provider.save(root/"rollout-status.json",dict(status="replaying",round=index))
            try:
                try:
                    failure = native_failure.scene_failure(folder/"output")
                    if failure:
                        raise RuntimeError(failure)
                    result=replay(folder,root,source,assets,adjustment,fingerprint,
                                  queued_program=frozen if index == first_round else None, replay_limit=replay_limit)
                except RuntimeError:
                    failure = native_failure.scene_failure(folder/"output")
                    if not failure:
                        raise
                    if index == rounds:
                        provider.save(folder/"failed-physics.json", {"runtime":failure})
                        break
                    repair = native_failure.repair(folder,root,source,plan,assets,adjustment,index,failure)
                    assets.update({a["id"]:a for a in repair["replacements"]})
                    adjustment = native_failure.merge_adjustment(adjustment, repair.get("oracle_adjustment", {}))
                    continue
                passed,review=assess(folder,result,root,source,plan,assets,index)
                visual_changed = False
                if review_visuals is not False and index == first_round and index < rounds and (root/"visual-assets.json").is_file():
                    from .visual_review import review_rendered
                    visual_changed = review_rendered(root,folder,source,result,index)
                # A revised binding must be replayed before accepting the visual result.
                if passed and visual_changed:
                    continue
                independent_feedback = {}
                if passed:
                    independent=folder/"independent"
                    failure=native_failure.scene_failure(independent/"output")
                    try:
                        if failure:
                            raise RuntimeError(failure)
                        repeat=replay(independent,root,source,assets,adjustment,fingerprint,independent=True,
                                      replay_limit=replay_limit)
                    except RuntimeError:
                        failure=native_failure.scene_failure(independent/"output")
                        if not failure:
                            raise
                    agrees=False
                    repeat_metrics = {}
                    if failure:
                        independent_feedback={"failure": failure}
                    else:
                        from .repeatability import compare
                        repeat_metrics=compare(result/"robot_trajectory.npz",repeat/"robot_trajectory.npz")
                        agrees=repeat_metrics["trajectory_agrees"]
                        passed,independent_review=assess(independent,repeat,root,source,plan,assets,index)
                        repeat_metrics["independent_source_qa_passed"]=bool(passed)
                        if not passed:
                            independent_feedback=read(independent/"event-audit.json")
                            review=independent_review
                        if not agrees:
                            independent_feedback["independent_trace_comparison"]=repeat_metrics
                    provider.save(folder/"repeat-check.json", repeat_metrics | dict(trajectory_agrees=agrees, accepted=bool(agrees and passed)))
                    if agrees and passed:
                        export_accepted(root,folder,result,index,source)
                        provider.save(root/"rollout-status.json",dict(status="accepted",round=index))
                        return
                if index == rounds:
                    break
                previous=digest([assets,native_failure.merge_adjustment(adjustment,{})])
                assets.update({a["id"]:a for a in review["replacements"]})
                adjustment=native_failure.merge_adjustment(adjustment,review.get("oracle_adjustment",{}))
                if digest([assets,adjustment])==previous and not visual_changed:
                    if source["family"]=="droid" and not (folder/"next-candidate.json").exists():
                        from .usd_surface_print import bound as print_bound
                        if (not (root/f"round-{index+1:02d}"/"solution/task_spec.json").exists()
                                and (droid.measured_assets(root,assets)!=assets or
                                     not print_bound(root,folder/"solution",assets))):
                            continue
                    if source["family"]=="egodex" and not (folder/"next-candidate.json").is_file():
                        from . import dual_posture
                        from .dual_trajectory import compatible
                        from .egodex_wearable import expected as bind_wearable
                        if compatible(folder, source, assets, adjustment):
                            continue
                        if (not (root/f"round-{index+1:02d}"/"solution/task_spec.json").exists()
                                and bind_wearable(root,assets)!=assets):
                            continue
                        if dual_posture.propose_after_collision(folder,source,assets,adjustment):
                            continue
                    # An identical candidate needs a new repair proposal before using the GPU again.
                    from .pipeline import cached, check_review, SCHEMA
                    from .sources import sheet
                    frames=np.linspace(0,source["frames"]-1,12).astype(int)
                    images={k:sheet(v,frames) for k,v in source["videos"].items()}
                    images.update({"Newton "+k:sheet(result/(k+".mp4"),frames) for k in source["videos"]})
                    def valid(r):
                        check_review(r,plan["events"],assets,source["family"])
                        revised=assets|{a["id"]:a for a in r["replacements"]}
                        if digest([revised,native_failure.merge_adjustment(adjustment,r.get("oracle_adjustment",{}))])==previous:
                            raise ValueError("A changed, source-supported candidate is required")
                    def propose_edit(err):
                        evidence = root/"refinement-evidence.json"
                        proposal=provider.request(root,"oracle",
                            "Repair the failed USD scene against the paired video tiles. Return {replacements: "
                            "[complete changed assets], oracle_adjustment: {}, diagnosis, predicted_effect}. "
                            "The completed event verdicts are supplied as evidence. Address the earliest measured failure using the real source. "
                            "For a failed measured mechanism check, target the mechanism or its contacting geometry. "
                            "Report unrelated appearance differences without spending the next replay on them alone. "
                            +native_failure.repair_fields(source["family"], root)
                            +SCHEMA+"\n"+REPAIR_GUIDANCE+"\n"+json.dumps(dict(previous=review,assets=assets,current_oracle_adjustment=adjustment,
                            audit=read(folder/"event-audit.json"),independent=independent_feedback,
                            source_asset_measurements=read(evidence) if evidence.is_file() else {}))
                            +"\nValidation feedback: "+err,
                            images,round_index=index)
                        # Event verdicts belong to the measured replay. Only the following candidate changes here.
                        return native_failure.candidate_edits(proposal, source["family"], root, index) | {"events":review["events"]}
                    next_candidate = folder/"next-candidate.json"
                    repair_path = provider.review_cache_path(next_candidate)
                    repair=cached(repair_path,propose_edit,valid)
                    if repair_path != next_candidate:
                        provider.save(next_candidate,repair)
                    assets.update({a["id"]:a for a in repair["replacements"]})
                    adjustment=native_failure.merge_adjustment(adjustment,repair.get("oracle_adjustment",{}))
            except Exception as exc:
                provider.save(root/"rollout-status.json",dict(status="blocked",round=index,
                              error=f"{type(exc).__name__}: {exc}",retryable=provider.retryable(exc)))
                print(scene[0],type(exc).__name__,str(exc),flush=True)
                return
        attempted = max((int(p.name.split("-")[1]) for p in root.glob("round-[0-9][0-9]")), default=0)
        provider.save(root/"rollout-status.json",dict(status="round_limit",round=min(rounds, attempted)))


def export_accepted(root,folder,output,index,source):
    import tempfile
    with tempfile.TemporaryDirectory(dir=root) as temp:
        package=Path(temp)/"task"
        workspace=package/"environment/sim/workspace/output"
        shutil.copytree(output,workspace)
        # The root layer owns USD stage units and up axis. Publish the actual simulated assembly.
        shutil.copyfile(workspace / "assembly.usda", workspace / "scene.usda")
        shutil.copytree(folder/"solution",package/"solution")
        tests=package/"tests"
        tests.mkdir()
        for key in ("event-audit.json","comparison.json","sim-observations.json"):
            shutil.copyfile(folder/key,tests/key)
            shutil.copyfile(folder/"independent"/key,tests/("independent-"+key))
        shutil.copyfile(root/"source_checks.json",tests/"source_checks.json")
        (package/"task.toml").write_text('version = "1.0"\n[metadata]\nscene_id = '+json.dumps(source["id"])+'\n')
        (package/"instruction.md").write_text(source["instruction"]+"\n")
        provider.save(package/"manifest.json",dict(scene_id=source["id"],backend="newton",renderer="Isaac Sim RTX",
            status="accepted",rounds=index,independent_replay=True,scene="environment/sim/workspace/output/scene.usda"))
        if not (root/"delivery").exists():package.rename(root/"delivery")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scene",action="append")
    p.add_argument("--rounds", type=int, choices=range(1,31), default=30, metavar="1..30")
    p.add_argument("--max-full-replays", type=int, choices=range(2,61), metavar="2..60",
                   help="Record a hard limit on full physics launches, reserving a slot for independent verification.")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--resume-queued", action="store_true", help="Resume the current waiting round using its compiled USD")
    mode.add_argument("--resume-blocked", action="store_true", help="Re-evaluate the current blocked round using its frozen evidence")
    args=p.parse_args()
    scenes=[s for s in catalog()+droid.catalog(INPUTS/"droid") if not args.scene or s[0] in args.scene]
    if args.scene:
        known = {scene[0] for scene in scenes}
        for name in dict.fromkeys(args.scene):
            if name in known:
                continue
            if not re.fullmatch(r"droid_raw_[a-z0-9_]+",name) or not (INPUTS/"droid"/name/"source.json").is_file():
                p.error(f"No prepared source for {name}")
            scenes.append((name,"droid",name,None))
    with ThreadPoolExecutor(max_workers=len(scenes)) as pool:
        list(pool.map(lambda s:run_scene(args.out.resolve(),s,resume_queued=args.resume_queued,
                                       resume_blocked=args.resume_blocked, rounds=args.rounds,
                                       replay_limit=args.max_full_replays),scenes))
    statuses = [read(args.out/scene[0]/"rollout-status.json") for scene in scenes]
    if any(status.get("retryable") for status in statuses):
        from .background import RETRY_EXIT
        return RETRY_EXIT
    return int(any(status["status"]=="blocked" for status in statuses))


if __name__=="__main__":
    raise SystemExit(main())
