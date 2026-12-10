"""Run one demonstration-conditioned Astra joint trajectory with up to three position repairs."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from pxr import Usd, UsdPhysics

from r2s_newton.contract import read_json as read
from r2s_newton import host
from r2s_newton.contract import digest, inventory
from . import astra_recording, native_execution, native_failure, provider
from .native_batch import INPUTS, REAL, catalog, droid, load
from .native_review import assess
from .sources import sheet


def joint_limits(solution, spec):
    stage = Usd.Stage.Open(str((solution / "scene.usda").resolve()))
    columns = []
    for robot in spec["robots"]:
        root = stage.GetPrimAtPath(robot["path"])
        by_name = {p.GetName():p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}
        for name in robot["dofs"]:
            prim = by_name[name]
            limits = np.array([prim.GetAttribute("physics:"+attr).Get() for attr in ("lowerLimit","upperLimit")])
            if prim.IsA(UsdPhysics.RevoluteJoint):
                limits = np.deg2rad(limits)
            if limits.shape!=(2,) or not np.isfinite(limits).all() or limits[1] <= limits[0]:
                raise ValueError(f"No usable limits for {name}")
            columns.append(dict(joint=robot["path"].split("/")[-1]+"/"+name,limits=limits.tolist()))
    return columns


def interpolate(action, count, columns, initial):
    """Targets at each waypoint accumulate, with linear joint-space interpolation between them."""
    indices = {col["joint"]:i for i,col in enumerate(columns)}
    points = [np.asarray(initial,dtype=float)]
    frames = [0]
    for index, row in enumerate(action["waypoints"]):
        frame, targets = row["frame"],row["targets"]
        at_start = index == 0 and frame == 0
        if type(frame) is not int or not (at_start or frames[-1] < frame < count) or not isinstance(targets,dict) or not targets:
            raise ValueError("Use increasing integer source frames and named joint targets")
        values = points[-1].copy()
        for name, value in targets.items():
            column=indices[name]
            lo,hi=columns[column]["limits"]
            if type(value) not in (int,float) or not np.isfinite(value) or not lo-1e-5 <= value <= hi+1e-5:
                raise ValueError(f"Joint {name} exceeds its USD limit")
            values[column]=np.clip(value,lo,hi)
        if at_start:
            # The first desired setpoint can precede the first servo tick. The measured initial state stays fixed.
            points[0] = values
        else:
            frames.append(frame)
            points.append(values)
    if not 2<=len(action["waypoints"])<=96 or np.max(np.ptp(points,axis=0))<1e-4:
        raise ValueError("A manipulation needs multiple distinct waypoints")
    array=np.array(points)
    return np.column_stack([np.interp(np.arange(1,count),frames,col) for col in array.T])


def current_controller(root, solution):
    from .usd_assets import missing_opacity_bindings
    from .usd_scene import calibrated_lighting
    from .native_run import solver_contacts
    assets = solution/"asset-specs.json"
    if assets.is_file() and missing_opacity_bindings(solution,read(assets)):
        return False
    lighting=calibrated_lighting(root)
    if lighting and (not (solution/"lighting-calibration.json").is_file() or
                     read(solution/"lighting-calibration.json")!=lighting):
        return False
    if (root/"contact-calibration.json").is_file() and solver_contacts(root,digest(read(root/"input.json"))):
        if read(solution/"task_spec.json").get("contact_generation")!="solver_native":
            return False
    if root.name.startswith("agibot_"):
        from .agibot_camera import untested_wrist_mount
        from .agibot_landmarks import load_bound
        if not load_bound(root,solution):
            return False
        fit = solution/"control-fit.json"
        return ((solution/"camera-mounts.json").is_file() and fit.is_file()
                and not untested_wrist_mount(read(solution/"camera-mounts.json"))
                and read(fit).get("gripper_control_source")=="action/effector/position")
    if root.name.startswith("egodex_"):
        from .egodex_wearable import bound
        if not bound(root,solution):
            return False
        fit = solution/"control-fit.json"
        return fit.is_file() and bool(read(fit).get("pose_collisions",{}).get("fixed_scene_geometry"))
    if root.name.startswith("droid_"):
        from .droid_camera_release import bound_cameras
        from .droid_opening import bound as opening_bound
        if not opening_bound(root,solution):
            return False
        if (root/"hardware-cameras.json").is_file() and bound_cameras(root)!=bound_cameras(root,solution):
            return False
        if assets.is_file():
            authored=read(assets)
            if droid.measured_assets(root,authored)!=authored:
                return False
        spec = solution/"task_spec.json"
        fit = solution/"control-fit.json"
        robot=read(spec)["robots"][0] if spec.is_file() else {}
        return (bool(robot.get("gravity_compensation_dofs")) and bool(robot.get("joint_mechanics"))
                and (solution/"wrist-calibration.json").is_file()
                and fit.is_file() and read(fit).get("width_mapping")=="inverse collision-face gap"
                and read(fit).get("gripper_control_source") in ("action_dict.gripper_position","action_dict.target_gripper_position","observation.gripper_position"))
    return True


def scene_binding(root, pair):
    solution, baseline = pair
    return dict(scene=root.name, solution=str(solution.relative_to(root)),
                baseline=str(baseline.relative_to(root)) if baseline else None,
                program_sha256=digest(inventory(solution)),qualified_at_selection=solution.parent.name=="delivery")


def select_binding(root):
    while not (pair := choose_scene(root)):
        time.sleep(30)
    return scene_binding(root,pair)


def choose_scene(root):
    """Prefer a qualified delivery; an evaluated native revision is also runnable as an experiment."""
    package=root/"delivery"
    if (package/"manifest.json").exists() and read(package/"manifest.json").get("status")=="accepted":
        return package/"solution",package/"environment/sim/workspace/output"
    rounds=sorted(root.glob("round-*"),reverse=True)
    for folder in rounds:
        if not current_controller(root,folder/"solution"):
            continue
        if (folder/"event-audit.json").exists() and (folder/"output/physics.json").exists():
            return folder/"solution",folder/"output"
    # One Astra rollout is required for every selected scene, including terminal reconstruction failures.
    # The last USD is usable as an experiment even when no baseline video was decodable.
    phase=root / "rollout-status.json"
    if phase.exists() and read(phase).get("status")=="round_limit":
        for folder in rounds:
            if (folder/"solution/task_spec.json").is_file():
                return folder/"solution",None
    return None


def compile_and_run(solution, trial, fingerprint):
    from r2s_newton.render_checkpoint import find_program
    output=trial/"output"
    if (output/"physics.json").exists():
        return output
    if output.exists() and any(output.iterdir()):
        output.rename(trial/("incomplete-"+str(time.time_ns())))
    compiled,render_from=find_program(trial,solution,fingerprint)
    if compiled is None:
        key=host.adapter_digest()[:14]
        compiled=trial/("compiled-"+key)
        host.compile_program(solution,compiled,fingerprint,trial/"compile.log",timeout=300)
    code=native_execution.execute(compiled,output,trial/"replay.log",render_from=render_from)
    if code or not (output/"physics.json").exists():
        detail=native_failure.runtime_detail(output,trial/"replay.log") or f"exit {code}"
        raise RuntimeError(f"Newton execution: {detail}")
    return output


def final_replay_needed(root):
    phase=root/"astra/status.json"
    package=root/"delivery"
    binding=root/"astra/binding.json"
    if not phase.is_file() or not binding.is_file() or not (package/"manifest.json").is_file():
        return False
    if read(phase).get("status") not in ("passed","attempt_limit"):
        return False
    attempt=read(phase).get("attempt",1)
    trial_binding=root/"astra"/f"attempt-{attempt:02d}"/"scene-binding.json"
    actual=read(trial_binding if trial_binding.is_file() else binding)
    return (read(package/"manifest.json").get("status")=="accepted"
            and actual["program_sha256"]!=digest(inventory(package/"solution")))


def demonstration_frames(q, columns, fps, events):
    """Keep source event poses and the approach/closure changes between sparse video tiles."""
    last=len(q)-1
    selected={0,last,*(int(e["frame"]) for e in events)}
    selected.update(np.linspace(0,last,6,dtype=int).tolist())
    jaws=[i for i,col in enumerate(columns) if "finger_joint" in col["joint"] or "gripper" in col["joint"]]
    if jaws:
        # Each action changes a rotary or linear hand joint. Normalize by its recorded excursion.
        widths=q[:,jaws]
        travel=np.ptp(widths,axis=0)
        change=np.max(np.abs(np.diff(widths,axis=0))/np.maximum(travel,1.e-6),axis=1)
        radius=max(1,round(fps*.15))
        transitions=[]
        for tick in np.argsort(-change,kind="stable"):
            if change[tick]<.035 or len(transitions)>=6:
                break
            frame=int(tick)+1
            if any(abs(frame-other)<=radius for other in transitions):
                continue
            transitions.append(frame)
            selected.update((max(0,frame-radius),frame,min(last,frame+radius)))
    return sorted(selected)


def trajectory_context(root,source,plan,solution,frames):
    assets={a["id"]:read(root/"assets"/(a["id"]+".json")) for a in plan["assets"]}
    if (solution/"asset-specs.json").is_file():
        assets=read(solution/"asset-specs.json")
    spec=read(solution/"task_spec.json")
    columns=joint_limits(solution,spec)
    initial=sum((r["initial"] for r in spec["robots"]),[])
    with np.load(solution/spec["controls"],allow_pickle=False) as demo:
        q=np.vstack([initial,demo["controls"]])
    # Provide sparse demonstration postures as observations. The executed controls are generated anew.
    checks=read(root/"source_checks.json")["checks"]
    events=[{k:row[k] for k in ("event_index","frame","body","hand","outcome")} for row in checks]
    postures=[dict(frame=int(i),q=q[i].round(4).tolist())
              for i in demonstration_frames(q,columns,source["fps"],events)]
    prompt=("Produce a physically executable joint trajectory for the supplied USD robot and task. "
            "Use the source demonstration and sparse joint postures to plan approach, grasp, move and release. "
            "Return one JSON object with waypoints:[{frame:integer,targets:{qualified_joint_name:number}}]. "
            "Use increasing integer frames 1 through frames-1, at least two waypoints. Choose your own target positions including hand closure. Use radians for rotary joints and metres for slides. "
            "The simulator interpolates linearly from the measured initial pose, unspecified joints keep their previous "
            "waypoint's target, after your last waypoint targets hold. Include the relevant events within the source clock. "
            "On retry adjust approach, grasp or place waypoint positions using previous measured contacts and video.")
    gripper={"agibot":"Each G1 outer_joint1 uses radians. Zero closes the hand; 1 radian opens it.",
             "egodex":"Each Panda uses two native fingers. Both finger joint values are zero closed or 0.04 m fully open.",
             "droid":"The Robotiq rotary driver opens at zero and closes with increasing angle."}
    if source["family"]=="droid" and (solution/"control-fit.json").is_file():
        fit=read(solution/"control-fit.json")
        if "zero_gap_driver_rad" in fit:
            gripper["droid"]+=f" Opposing collision pads meet at {fit['zero_gap_driver_rad']:.4f} rad. Fully open width is {fit['model_open_gap_m']:.4f} m."
    prompt+="\n"+json.dumps(dict(gripper=gripper[source["family"]],instruction=source["instruction"],events=plan["events"],columns=columns,
                   initial=initial,demonstration_samples=postures,source_event_frames=events,
                   montage_frames=[int(i) for i in frames],frames=source["frames"],fps=source["fps"]))
    return assets,spec,columns,initial,prompt


def run(batch,name,*,delivery_only=False):
    scene=next(s for s in catalog()+droid.catalog(INPUTS/"droid") if s[0]==name)
    root=batch/name
    original=root/"astra"
    if delivery_only and not final_replay_needed(root):
        return
    work=root/("astra-delivery" if delivery_only else "astra")
    work.mkdir(exist_ok=True)
    with (work/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=work/"status.json"
        if status.exists():
            old = read(status)
            if old["status"] == "passed" or (old["status"] == "attempt_limit" and old.get("frame_zero_setpoint")):
                return
        bind=work/"binding.json"
        if bind.exists():
            meta=read(bind)
            solution=root/meta["solution"]
            baseline=root/meta["baseline"] if meta["baseline"] else None
            if digest(inventory(solution))!=meta["program_sha256"]:raise ValueError("Astra USD binding changed")
        else:
            meta=select_binding(root)
            provider.save(bind,meta)
        source=droid.load(INPUTS/"droid",name) if scene[1]=="droid" else load(scene,REAL,INPUTS/"egodex",False)
        plan=read(root/"plan.json")
        frames=np.linspace(0,source["frames"]-1,12,dtype=int)
        real={"demonstration "+k:sheet(v,frames) for k,v in source["videos"].items()}
        solution=root/meta["solution"]
        baseline=root/meta["baseline"] if meta["baseline"] else None
        assets,spec,columns,initial,prompt=trajectory_context(root,source,plan,solution,frames)
        previous=None
        feedback="" if baseline else "No complete prior simulation is available. Generate from the source views and observed postures."
        current_video=baseline
        for i in range(4):
            trial=work/f"attempt-{i+1:02d}"
            trial.mkdir(exist_ok=True)
            # One billable generation and at most three corrections per scene across all USD revisions.
            # The final replay reuses each sampled response and writes its own execution and review evidence.
            sample=original/trial.name
            sample.mkdir(exist_ok=True)
            archive=sample/"astra_trajectory"
            decision=sample/"action.json"
            trial_binding=trial/"scene-binding.json"
            chosen=meta
            source_revision_changed=False
            if trial_binding.is_file():
                chosen=read(trial_binding)
            elif (i and not delivery_only and not decision.exists() and not (trial/"solution").exists()
                  and not any(archive.glob("*.request.json"))):
                # Preserve paid actions, but let a fresh retry use a newer evaluated geometry or delivery.
                latest=choose_scene(root)
                if latest and latest[0] != solution:
                    chosen=scene_binding(root,latest)
                elif not current_controller(root,solution):
                    provider.save(status,dict(status="waiting_for_corrected_scene",attempt=i+1))
                    chosen=select_binding(root)
            if chosen["program_sha256"]!=meta["program_sha256"]:
                source_revision_changed=True
                solution=root/chosen["solution"]
                if digest(inventory(solution))!=chosen["program_sha256"]:
                    raise ValueError("Astra correction scene binding changed")
                assets,spec,columns,initial,prompt=trajectory_context(root,source,plan,solution,frames)
                current_video=root/chosen["baseline"] if chosen["baseline"] else None
                meta=chosen
            if not trial_binding.is_file():
                provider.save(trial_binding,chosen)
            images=real.copy()
            if current_video is not None:
                images.update({"prior Newton "+k:sheet(current_video/(k+".mp4"),frames) for k in source["videos"]})
            if not decision.exists():
                provider.save(status,dict(status="sampling",attempt=i+1))
                # Recover a paid completed response after interruption before issuing a new request.
                existing=sorted(archive.glob("*.response.json"),reverse=True)
                result=next((read(p) for p in existing if read(p).get("status")=="completed"),None)
                if result is None:
                    revision_note=("The USD servo/hand calibration changed after the previous attempt. The prior "
                                   "feedback describes that attempt. Newton baseline views and initial joints below "
                                   "are from the corrected scene. " if source_revision_changed else "")
                    result,stem=astra_recording.submit(archive,batch,revision_note+prompt+"\n"+feedback,images,previous)
                else:
                    stem=next(p.name.split(".")[0] for p in existing if read(p).get("id")==result.get("id"))
                provider.save(decision,dict(response=stem))
            if delivery_only:
                provider.save(trial/"response-binding.json",dict(response=read(decision)["response"],
                    sample=str(sample.relative_to(root))))
            result=read(archive/(read(decision)["response"]+".response.json"))
            previous=result
            try:
                action=astra_recording.action_json(result)
                controls=interpolate(action,source["frames"],columns,initial)
            except (ValueError,TypeError,KeyError) as e:
                feedback=f"Previous generated actions could not execute: {e}"
                provider.save(trial/"result.json",dict(passed=False,execution=False,error=feedback))
                continue
            old_result = trial / "result.json"
            if old_result.exists() and read(old_result).get("execution") is False:
                if not (trial / "prior-decoder-result.json").exists():
                    shutil.copyfile(old_result,trial / "prior-decoder-result.json")
            program=trial/"solution"
            if not program.exists():
                with tempfile.TemporaryDirectory(dir=trial) as tmp:
                    local=Path(tmp)/"solution"
                    shutil.copytree(solution,local)
                    np.savez_compressed(local/spec["controls"],controls=controls)
                    local.rename(program)
            if old_result.is_file():
                prior_result=read(old_result)
                if (prior_result.get("execution") and prior_result.get("full_decode")
                        and prior_result.get("program_sha256")==digest(inventory(program))
                        and (trial/"output/physics.json").is_file()):
                    if prior_result.get("passed"):
                        provider.save(status,dict(status="passed",attempt=i+1))
                        return
                    feedback=json.dumps(prior_result["feedback"])
                    current_video=trial/"output"
                    continue
            provider.save(status,dict(status="replaying",attempt=i+1))
            try:
                reason = native_failure.scene_failure(trial/"output")
                if reason:
                    raise RuntimeError(reason)
                output=compile_and_run(program,trial,meta["program_sha256"])
            except RuntimeError:
                reason = native_failure.scene_failure(trial/"output")
                if not reason:
                    raise
                diagnostic={"reason": reason}
                last=trial/"output/last-finite-state.json"
                if last.is_file():
                    diagnostic["last_finite_state"]=read(last)
                prefix=native_failure.finite_prefix(trial/"output",program,source,read(root/"source_checks.json")["checks"])
                if prefix:
                    diagnostic["finite_control_prefix"]=prefix
                feedback = "Physical rollout failed before a full decoded trajectory. Adjust the relevant joint positions. " + json.dumps(diagnostic)
                provider.save(trial/"result.json",dict(passed=False,execution=True,full_decode=False,error=reason,
                                                      failure_evidence=diagnostic))
                continue
            passed,review=assess(trial,output,root,source,plan,assets,i+1,usage_root=trial,action_review=True)
            feedback=json.dumps(dict(measured=read(trial/"event-audit.json"),events=review["events"],
                                     diagnosis=review.get("diagnosis")))
            provider.save(trial/"result.json",dict(passed=passed,execution=True,full_decode=True,
                          program_sha256=digest(inventory(program)),feedback=json.loads(feedback)))
            if passed:
                provider.save(status,dict(status="passed",attempt=i+1))
                return
            current_video=output
        provider.save(status,dict(status="attempt_limit",attempt=4,frame_zero_setpoint=True))


def main():
    from concurrent.futures import ThreadPoolExecutor
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--scene",action="append")
    parser.add_argument("--watch-delivery",action="store_true",help="Wait for terminal native and first-pass Astra evidence before checking the delivered scene")
    parser.add_argument("--delivery-only",action="store_true",help="Replay the sampled actions on the independently accepted USD")
    args=parser.parse_args()
    batch=args.out.resolve()
    def worker(name):
        from .native_recover import recoverable
        root=batch/name
        final_only=args.delivery_only or args.watch_delivery
        if args.watch_delivery:
            while True:
                native=root/"rollout-status.json"
                if native.is_file() and read(native).get("status")=="round_limit":
                    return
                first=root/"astra/status.json"
                if (native.is_file() and read(native).get("status")=="accepted"
                        and first.is_file() and read(first).get("status") in ("passed","attempt_limit")):
                    break
                time.sleep(30)
        state=root/("astra-delivery" if final_only else "astra")/"status.json"
        for attempt in range(4):
            try:
                run(batch,name,delivery_only=final_only)
                return
            except BlockingIOError:
                return
            except Exception as exc:
                detail=f"{type(exc).__name__}: {exc}"
                prior=read(state) if state.is_file() else {}
                provider.save(state,prior|dict(status="blocked",error=detail))
                print(name,detail,flush=True)
                if not args.watch_delivery or not recoverable(detail) or attempt==3:
                    return
                time.sleep(60*2**attempt)
    names=args.scene or read(batch/"selected-scenes.json")
    with ThreadPoolExecutor(len(names)) as pool:list(pool.map(worker,names))


if __name__=="__main__":
    main()
