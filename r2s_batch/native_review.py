"""Qualify a rendered Newton trajectory against the fixed source event labels."""
import json

import numpy as np

from r2s_newton.contract import digest
from r2s_newton.verify import decode_video
from . import native_failure, provider, qualification
from .physics_modeling import REPAIR_GUIDANCE
from .pipeline import cached, check_review, SCHEMA
from .sources import sheet, video_info


def release_evidence(row, force, sense_paths, grip_paths, roles, hz, stride):
    """Locate the first sustained end of this grasp from its pre-acquisition prefix."""
    release = row["release"]
    path = roles["objects"].get(row["body"])
    fingers = roles["fingers"].get(release["hand"])
    if path not in sense_paths or not fingers:
        return dict(error="missing named contact sensors for the source release")
    indices = [grip_paths.index(p) for p in fingers]
    contact = np.linalg.norm(force[:, sense_paths.index(path), indices], axis=-1).max(axis=1) >= .01
    start = release["search_from_frame"]*stride
    # A brief sensor dropout is common during sliding contact. Require sustained acquisition and release.
    hold = max(1, round(.05*hz))
    active = np.r_[False, contact[start:], False].astype(int)
    transitions = np.flatnonzero(np.diff(active))
    for onset, end in transitions.reshape(-1, 2):
        if end-onset < hold:
            continue
        following = contact[start+end:start+end+hold]
        if len(following) == hold and not following.any():
            found = (start+end)/stride
            first, last = release["window"]
            error = None if first <= found <= last else "measured end of grasp contact outside source window"
            return dict(actual_frame=found, source_window_frames=[first,last], error=error)
    return dict(error="no sustained measured release in the continuous trace")


def hinge_repair_evidence(name, checks, measured, dims, force, spec, roles, travel=None):
    """Separate the moving link's reset projection from travel and measured contact."""
    reset = {}
    contact_frames = []
    finger_indices = set()
    evidence = spec["evidence"]
    sensors, filters = evidence["contact_sensors"], evidence["contact_filters"]
    path = roles["objects"].get(name)
    for row, seen in zip(checks, measured, strict=True):
        if row["body"] != name:
            continue
        if row["frame"] == 0:
            for obs in row["observations"]:
                view = obs["view"]
                actual = seen["views"][view]["center"]
                if obs["center"] is None:
                    continue
                residual = None if actual is None else float(
                    np.linalg.norm(dims*(np.asarray(actual)-obs["center"]))/np.linalg.norm(dims))
                reset[view] = {"center_error_diagonals": residual,
                               "agrees": residual is not None and residual <= qualification.MAX_DIAGONAL_ERROR}
        sides = ("left", "right") if row["hand"] == "both" else (row["hand"],)
        fingers = [finger for side in sides for finger in roles["fingers"].get(side, []) if finger in filters]
        if path in sensors and fingers:
            finger_indices.update(filters.index(p) for p in fingers)
            t = row["frame"]*spec["control_stride"]
            radius = round(.1*spec["physics_hz"])
            window = force[max(0,t-radius):t+radius+1,sensors.index(path)][:,[filters.index(p) for p in fingers]]
            contact_frames.append({"frame":row["frame"],"peak_hand_force_n":float(
                np.linalg.norm(window,axis=-1).max(initial=0.))})
    missing = bool(contact_frames) and all(row["peak_hand_force_n"] < .01 for row in contact_frames)
    intervals = []
    if finger_indices:
        stride = spec["control_stride"]
        loads = np.linalg.norm(force[:, sensors.index(path)][:, sorted(finger_indices)], axis=-1)
        active = loads.max(axis=1) >= .01
        transitions = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)))
        intervals = [{"first_frame": start/stride, "last_frame": (stop-1)/stride}
                     for start, stop in transitions.reshape(-1, 2)
                     if stop-start >= max(1, round(.05*spec["physics_hz"]))]
    if sum(not view["agrees"] for view in reset.values()) >= 2:
        priority = "register_initial_link_against_source"
    elif missing or any(row["peak_hand_force_n"] < .01 for row in contact_frames):
        priority = "restore_contact_at_source_event"
    elif any(not row["passed"] for row in travel or []):
        priority = "inspect_hinge_travel_and_pad_clearance"
    else:
        priority = None
    return {"angle_reference":"relative_to_candidate_rest_pose", "frame_zero_projection":reset,
            "sustained_pad_contact_intervals":intervals, "contact_at_source_events":contact_frames,"repair_priority":priority}


def hinge_shape_contacts(output, path, fps, first, last):
    """Summarize measured near-contact pairs on the moving link over the push and coast."""
    file = output/"hinge-shape-contacts.npz"
    if not file.is_file() or path is None:
        return None
    with np.load(file,allow_pickle=False) as track:
        labels = track["labels"].tolist()
        hz = int(track["substeps_per_second"])
        frame = track["substep"]*float(fps)/hz
        indices = np.flatnonzero((frame>=first)&(frame<=last))
        pairs = track["geom"][indices]
        gaps = track["min_signed_distance_m"][indices]
        frames = frame[indices]
        result = []
        for a,b in np.unique(pairs,axis=0):
            if not any(labels[i].startswith(path+"/") for i in (a,b)):
                continue
            mask = (pairs[:,0]==a)&(pairs[:,1]==b)
            result.append({"shapes":[labels[a], labels[b]],"first_frame":float(frames[mask].min()),
                           "last_frame":float(frames[mask].max()),"observed_substeps":int(mask.sum()),
                           "min_gap_m":float(gaps[mask].min())})
    return {"near_threshold_m":.001,"pairs":result}


def tracking_errors(spec, observed, commands, source, rows):
    """Compare encoder readback to this rollout's requested positions on the video clock."""
    joints = [(robot["path"]+"/"+name, initial) for robot in spec["robots"]
              for name,initial in zip(robot["dofs"],robot["initial"],strict=True)]
    desired = np.vstack(([initial for _,initial in joints], commands))
    if observed.shape != desired.shape or not np.isfinite(observed).all():
        raise ValueError("Invalid joint tracking evidence on the source video clock")
    errors = np.abs(observed-desired)
    percentile = np.percentile(errors,95,axis=0)
    report = dict(p95_absolute_joint_error={name:round(float(e),5) for (name,_),e in zip(joints,percentile)},
                  units="metres for prismatic fingers/body lift; radians for rotary joints")
    if source["family"] == "droid":
        import mujoco as mj
        from . import droid
        # Forward kinematics only. Both measured and desired joints use the same calibrated TCP.
        model = mj.MjModel.from_xml_path(str(droid.ROBOT))
        data = mj.MjData(model)
        addresses = [model.joint(name).qposadr[0] for name in droid.JOINTS]
        def tcp(record):
            points = []
            for row in record:
                data.qpos[addresses] = row
                mj.mj_kinematics(model,data)
                points.append(data.site("tcp").xpos.copy())
            return np.asarray(points)
        delta = tcp(observed)-tcp(desired)
        distance = np.linalg.norm(delta,axis=1)
        report.update(tcp_p50_m=round(float(np.median(distance)),5),
                      tcp_p95_m=round(float(np.percentile(distance,95)),5),
                      tcp_error_at_required_contact=[dict(frame=f, actual_minus_command_xyz_m=delta[f].round(4).tolist())
                                for f in sorted({row["frame"] for row in rows if row["hand"]!="none"})])
    return report


def previous_trial(root, number, assets):
    """Summarize the last measured repair and the asset edits that reached this trial."""
    if number < 2:
        return None
    prior = root / f"round-{number-1:02d}"
    asset_file = prior / "output/source/asset-specs.json"
    if not asset_file.is_file():
        asset_file = prior / "solution/asset-specs.json"
    if not asset_file.is_file():
        return None
    before = json.loads(asset_file.read_text())
    result = dict(round=number-1, changed_assets=sorted(
        key for key in before.keys() | assets.keys() if before.get(key) != assets.get(key)))
    if (prior/"event-audit.json").is_file():
        audit = json.loads((prior/"event-audit.json").read_text())
        result.update(peak_penetration_m=audit["max_penetration_m"], worst_contact=audit.get("worst_contact"),
                      first_over_limit=audit.get("first_contact_over_penetration_limit"),
                      rows_with_discrepancies=sum(bool(r["issues"]) for r in audit["checks"]),
                      rows_checked=len(audit["checks"]))
        if audit.get("mechanisms"):
            result["mechanisms"] = audit["mechanisms"]
        if audit.get("first_divergence"):
            result["first_divergence"] = audit["first_divergence"]
        review_file = prior/"comparison.json"
    elif (prior/"failed-physics.json").is_file():
        audit = json.loads((prior/"failed-physics.json").read_text())
        result.update(runtime=audit["runtime"], last_complete_source_frame=(
            audit.get("finite_control_prefix", {}).get("last_complete_source_frame")))
        review_file = prior/"runtime-repair.json"
    else:
        return None
    if review_file.is_file():
        review = json.loads(review_file.read_text())
        result.update(predicted_effect=review.get("predicted_effect"), proposed_oracle=review.get("oracle_adjustment"))
        measurements = prior / "measured-support.json"
        physics = prior / "output/physics.json"
        if measurements.is_file() and physics.is_file():
            snapshot = json.loads(measurements.read_text())
            if snapshot["compiled_key"] == json.loads(physics.read_text())["compiled_key"]:
                unresolved = {e.get("event_index",i) for i,e in enumerate(review.get("events",[]))
                              if e.get("verdict")!="match"}
                checks = json.loads((root/"source_checks.json").read_text())["checks"]
                frames = {r["frame"] for r in checks if r["event_index"] in unresolved}
                result["unresolved_support_geometry"] = [r for r in snapshot["measurements"] if r["frame"] in frames]
    return result


def assess(folder, output, root, source, plan, assets, round_index, *, usage_root=None, action_review=False):
    usage_root = root if usage_root is None else usage_root
    frames=np.linspace(0,source["frames"]-1,12).astype(int)
    checks=json.loads((root/"source_checks.json").read_text())
    physics=json.loads((output/"physics.json").read_text())
    spec=json.loads((output/"source/task_spec.json").read_text())
    roles=json.loads((output/"source/contact_roles.json").read_text())
    issues=[]
    if (not physics["finite"] or not physics["rendering_state_unchanged"]
            or physics["solver"]["device"]!="cuda:0" or physics["contacts_peak"]>=physics["contacts_capacity"]
            or physics["max_penetration_m"]>spec.get("max_penetration_m",.01)):
        issues.append("Newton finite-state, contact-capacity or penetration gate failed")
    coords={}
    reference={}
    for view,real in source["videos"].items():
        video=output/(view+".mp4")
        if video_info(video)[:2]!=(source["frames"],source["fps"]):
            raise ValueError(f"Incomplete or shifted Newton video clock: {view}")
        decoded = decode_video(video)
        if int(decoded["nb_read_frames"]) != source["frames"]:
            raise ValueError(f"Decoded frame count differs from the demonstration: {view}")
        coords[view]=sheet(video,frames)
        reference["real "+view]=sheet(real,frames)
    questions=[{k:r[k] for k in ("frame","body","event_index")} for r in checks["checks"]]
    for item,row in zip(questions,checks["checks"]):
        item["views"]=[{"view":o["view"],"pinch_side":o["pinch_side"]} for o in row["observations"]]
    def validate(measurements):
        rows=measurements["rows"]
        if len(rows)!=len(questions):
            raise ValueError("One row per frozen target is required")
        for row,q in zip(rows,questions):
            if (row["frame"],row["body"])!=(q["frame"],q["body"]):raise ValueError("Frame or body changed")
            for view in q["views"]:
                obs=row["views"][view["view"]]
                for field in ("center","pinch"):
                    if obs[field] is None:continue
                    pt=np.asarray(obs[field],dtype=float)
                    if pt.shape!=(2,) or not np.isfinite(pt).all() or np.min(pt)<0 or np.max(pt)>1:
                        raise ValueError("Use normalized 2D points or null")
    measured=cached(folder/"sim-observations.json",lambda err:provider.request(usage_root,"oracle",
        "Measure the specified body silhouette centroid and specified hand pinch center in each simulated tile. "
        "If hidden, out of view, or unidentifiable return null. Use normalized tile coordinates with top-left origin. "
        "Return {rows:[{frame,body,views:{view_name:{center:[u,v]|null,pinch:[u,v]|null}}}]} in order. "
        +json.dumps(dict(questions=questions,frame_indices=frames.tolist(),objects=plan["assets"]))+"\n"+err,
        coords,round_index=round_index),validate)
    from .native_localization import check as check_localization
    measured, remeasured = check_localization(folder, output, questions, measured, source, usage_root, round_index)
    dims=np.array([source["width"],source["height"]])
    need_contact=False
    views=set()
    pinch_count=0
    numerical=[]
    with np.load(output/"robot_trajectory.npz",allow_pickle=False) as trace:
        hz=spec["physics_hz"]
        stride=spec["control_stride"]
        times=trace["time"]
        force=trace["contact_forces"]
        poses=trace["object_poses"]
        labels=trace["object_names"].tolist()
        if len(times)!=spec["steps"]+1 or not np.isfinite(trace["q"]).all() or not np.isfinite(force).all():
            raise ValueError("Incomplete or nonfinite Newton trajectory")
        if len(poses) != spec["steps"] or not np.isfinite(poses).all():
            raise ValueError("Incomplete or nonfinite object poses")
        from .physics_candidates import hinge_review
        mechanisms, mechanism_issues = hinge_review(output, assets, spec, checks, trace)
        for name, report in mechanisms.items():
            report["repair_evidence"] = hinge_repair_evidence(
                name, checks["checks"], measured["rows"], dims, force, spec, roles, report["checks"])
            starts = report["repair_evidence"]["contact_at_source_events"]
            if starts:
                path = roles["objects"].get(name)
                mapping = json.loads((output/"path_map.json").read_text())["original_to_newton"]
                shapes = hinge_shape_contacts(output,mapping.get(path,path),source["fps"],
                                              max(0,starts[0]["frame"]-source["fps"]),source["frames"]-1)
                if shapes is not None:
                    report["repair_evidence"]["moving_link_shape_contacts"] = shapes
        issues.extend(mechanism_issues)
        from .native_support import event_evidence
        support_evidence, dynamic_contacts = event_evidence(output,assets,checks["checks"],spec,trace)
        if source["family"]=="agibot":
            from .agibot_gripper import compare_encoders
            jaws=[spec["robots"][0]["dofs"].index(f"idx{index}_gripper_{side}_outer_joint1")
                  for index,side in ((41,"l"),(81,"r"))]
            gripper_encoders=compare_encoders(source,trace["q"][::stride,jaws],checks["checks"])
        excursions = {}
        for i, name in enumerate(labels):
            positions = poses[:, i, :3]
            drop = float(positions[0, 2] - positions[:, 2].min())
            excursions[name] = dict(first_xyz_m=positions[0].round(3).tolist(),
                                     final_xyz_m=positions[-1].round(3).tolist(), max_drop_m=round(drop, 3))
        tracking=tracking_errors(spec,trace["joint_position"],trace["controls"],source,checks["checks"])
        if len(trace["controls"])!=source["frames"]-1:
            raise ValueError("Incomplete source controls")
        grip_paths=spec["evidence"]["contact_filters"]
        sense_paths=spec["evidence"]["contact_sensors"]
        for row,seen in zip(checks["checks"],measured["rows"]):
            errors=[]
            release = None
            frame,body=row["frame"],row["body"]
            t=frame*stride
            if row["outcome"]=="unsupported" or not row["observations"]:
                errors.append("unobserved or unsupported source outcome")
            for side in (("left","right") if row["hand"]=="both" else (row["hand"],) if row["hand"]!="none" else ()):
                need_contact=True
                path=roles["objects"].get(body)
                if path not in sense_paths or side not in roles["fingers"]:
                    errors.append("missing named dynamic-target or hand sensor")
                    continue
                hand=[grip_paths.index(p) for p in roles["fingers"][side]]
                near=force[max(0,t-round(hz*.1)):t+round(hz*.1)+1,sense_paths.index(path)]
                if np.linalg.norm(near[:,hand],axis=-1).max(initial=0)<.01:
                    errors.append(f"missing {side} hand contact within 0.1 s")
            if "release" in row:
                release = release_evidence(row, force, sense_paths, grip_paths, roles, hz, stride)
                if release["error"]:
                    errors.append(release["error"])
            if row["outcome"]=="settled":
                count=round(qualification.HOLD_SECONDS*hz)
                if t<count or body not in labels:errors.append("missing measured dynamic hold")
                else:
                    xyz=poses[t-count:t,labels.index(body),:3]
                    drift=float(np.linalg.norm(xyz-xyz.mean(axis=0),axis=1).max())
                    if drift>qualification.MAX_HOLD_DRIFT_M:errors.append(f"hold drift {drift:.3f} m")
            for o in row["observations"]:
                v=o["view"];views.add(v)
                for field in ("center","pinch"):
                    if o[field] is None:continue
                    pt=seen["views"][v][field]
                    if pt is None:errors.append(f"{v} {field} invisible");continue
                    err=np.linalg.norm(dims*(np.array(pt)-o[field]))/np.linalg.norm(dims)
                    if field=="pinch":pinch_count+=1
                    if err>qualification.MAX_DIAGONAL_ERROR:errors.append(f"{v} {field} {err:.3f} image diagonals")
            numerical.append(dict(frame=frame,body=body,issues=errors))
            if release is not None:
                numerical[-1]["release"] = release
    if not need_contact or not pinch_count or views!=set(coords):issues.append("incomplete manipulation, pinch or view coverage")
    if source["family"]=="agibot":
        from .agibot_camera import untested_wrist_mount
        mounts = output/"source/camera-mounts.json"
        if not mounts.is_file() or untested_wrist_mount(json.loads(mounts.read_text())):
            issues.append("Recorded wrist lens has not been checked against the native camera bracket")
    if source["family"]=="droid":
        from .droid_camera_release import bound_cameras
        from .droid_opening import bound as opening_bound
        if not opening_bound(root,output/"source"):
            issues.append("Replay predates the held-out hardware release response")
        optical_record=bound_cameras(root,output/"source")
        if any(f["status"]!="fit" for f in optical_record["cameras"].values()):
            issues.append("external camera has no passing held-out calibration")
        if optical_record!=bound_cameras(root):
            issues.append("Replay predates the verified recording-specific camera calibration")
    audit=dict(global_issues=issues,checks=numerical,max_penetration_m=physics["max_penetration_m"],
               object_motion=excursions, worst_contact=physics.get("worst_contact"), contacts_peak=physics["contacts_peak"], contacts_capacity=physics["contacts_capacity"])
    if mechanisms:
        audit["mechanisms"] = mechanisms
    mismatches = [r for r in numerical if r["issues"]] + [
        dict(frame=r["frame"], body=name, issues=[r["metric"]+" outside source tolerance"])
        for name, report in mechanisms.items() for r in report["checks"] if not r["passed"]
    ]
    if mismatches:
        audit["first_divergence"] = min(mismatches, key=lambda row: row["frame"])
    if remeasured:
        audit["independent_single_frame_locations"] = remeasured
    from .usd_assets import initial_support_overlaps, missing_opacity_bindings
    missing = missing_opacity_bindings(output/"source", assets)
    if missing:
        issues.append("Authored transparency missing from the composed USD surface: " + ", ".join(missing))
    audit["first_contact_over_penetration_limit"]=physics.get("first_contact_over_penetration_limit")
    audit["measured_command_tracking"]=tracking
    audit["initial_support_overlaps"]=initial_support_overlaps(assets)
    audit["object_support_at_source_frames"] = support_evidence
    if dynamic_contacts:
        audit["dynamic_asset_contacts_at_source_frames"] = dynamic_contacts
    from .asset_sightlines import blocked_part_centers
    audit["missing_target_part_center_rays"]=blocked_part_centers(output,spec,assets,numerical)
    if source["family"]=="droid":
        from .droid import frame_zero_stereo, source_view_obstructions, stereo_landmarks
        from .droid_gripper import native_widths
        from .droid import measured_assets
        if measured_assets(root,assets)!=assets:
            issues.append("Native scene predates the recorded asset geometry or grasp placement")
        audit["native_gripper_opening"]=native_widths(source,output/"render_trajectory.npz",checks["checks"])
        wrist_fit=output/"source/wrist-calibration.json"
        if wrist_fit.is_file():
            audit["wrist_camera_registration"]=json.loads(wrist_fit.read_text())
        fits=optical_record["cameras"]
        audit["source_stereo_landmarks"]=stereo_landmarks(root,source,checks["checks"],fits)
        from .droid import recorded_support
        support = recorded_support(root)
        if support:
            audit["recorded_support_measurements"] = support["measurements"]
        audit["blocked_real_stereo_targets"]=source_view_obstructions(root,assets,audit["source_stereo_landmarks"],fits)
        audit["paired_initial_stereo"]=frame_zero_stereo(root,folder,source,sim_solution=output/"source")
        from .droid_color import pepper_evidence
        colors=pepper_evidence(root,source,output,checks["checks"],measured["rows"],bound_cameras(root)["cameras"],
                               optical_record["cameras"])
        if colors:
            audit["red_silhouette_area"]=colors
        from .native_silhouette import wrapper_frame_zero
        footprint = wrapper_frame_zero(root, output, source, checks["checks"], measured["rows"])
        if footprint:
            audit["initial_visible_surface"] = footprint
        from .droid_pen import terminal_evidence
        terminals = terminal_evidence(root, source, output, assets)
        if terminals:
            audit["recorded_pen_terminals"] = terminals
    elif source["family"]=="agibot":
        from .agibot_landmarks import source_landmarks
        audit["source_gripper_encoders"]=gripper_encoders
        audit["source_multiview_geometry"]=source_landmarks(source,checks["checks"],output)
    elif source["family"]=="egodex":
        from .egodex_wearable import bound
        if not bound(root,output/"source"):
            audit["global_issues"].append("Native scene predates the verified right-wrist accessory binding")
        from .egodex_landmarks import compare_to_native, contact_landmarks, native_pinch_tracking
        fit=output/"source/control-fit.json"
        if not fit.is_file():
            fit=folder/"solution/control-fit.json"
        if not fit.is_file():
            fit=root/"retarget.json"
        if fit.is_file():
            audit["source_pose_collision_geometry"]=json.loads(fit.read_text()).get("pose_collisions")
        audit["observed_human_contact_points"]=compare_to_native(
            contact_landmarks(source,checks["checks"],fit),assets,labels,poses,stride)
        audit["native_vs_source_pinch"]=native_pinch_tracking(
            source,fit,output/"render_trajectory.npz",audit["observed_human_contact_points"])
    if not action_review:
        audit["previous_trial"] = previous_trial(root,round_index,assets)
    provider.save(folder/"event-audit.json",audit)
    images=reference|{"Isaac Sim "+k:v for k,v in coords.items()}
    indexed = [dict(event_index=i,description=event) for i,event in enumerate(plan["events"])]
    if action_review:
        instruction=("Evaluate each frozen event against the source views, rendered views and recorded contacts. "
            "The USD scene is fixed for this rollout. Diagnose the first mismatch by frame and body. Give concise "
            "actionable adjustments to the next joint waypoints (approach, grip, transport or release) in diagnosis. "
            "Return each supplied integer event_index exactly once in order. "
            "Use JSON {events:[{event_index,verdict:match|mismatch|uncertain,evidence}],diagnosis,predicted_effect,"
            "replacements:[],oracle_adjustment:{}}. Reserve match for observed evidence. "
            +json.dumps(dict(events=indexed,audit=audit)))
    else:
        instruction=("Compare the same numbered real and Isaac Sim frames, judge each frozen event in order. "
            "Return each supplied integer event_index exactly once in order. "
            "JSON {events:[{event_index,verdict:match|mismatch|uncertain,evidence}], diagnosis,predicted_effect,"
            "replacements:[complete asset JSON objects],oracle_adjustment:{}}. Diagnose first divergence. "
            "When a measured mechanism check fails, prioritize that mechanism and the geometry it contacts. "
            "Report unrelated appearance differences separately from the repair for the measured failure. "
            "Compare previous_trial with this trial. If a named collision or missing contact persisted, "
            "explain which actual edit was tested and address the remaining failure using source evidence. "
            "For a hinge, angle_deg measures travel relative to the candidate's authored rest pose. A zero "
            "value at frame 0 gives no evidence of source orientation. Follow the mechanism repair_priority. "
            "For register_initial_link_against_source, use static housing, hinge-side and free-edge landmarks "
            "in matched views to diagnose the initial door pose, pivot, or an occlusion before changing motion. "
            "If this fit is unresolved, request source hinge/free-edge observations and report their uncertainty. "
            "For restore_contact_at_source_event, check the passive link collision surface and pad clearance "
            "along the recorded approach before changing angular limits, joint resistance or gripper control. "
            "For inspect_hinge_travel_and_pad_clearance, prioritize the moving edge and measured pad trajectory over cosmetic edits. Compare the last sustained pad contact to source withdrawal; do not assume the hand pushes until the final pose. "
            "Use source_stereo_landmarks, when present, as metric estimates of visible silhouette centers at their frames. "
            "For placements, compare object_support_at_source_frames against the video. The lowest-point gap is "
            "in metres from native object geometry to a horizontally covered flat support face. A solver_pair_at_frame_m "
            "is the signed distance for an active solver contact pair at that exact time; null means no active pair "
            "at that time. A missing solver field means that pair evidence was unavailable. Neither quantity measures force. "
            "For two moving objects, use dynamic_asset_contacts_at_source_frames for the same solver-pair evidence. "
            "Use pose and visible stability as additional evidence when judging seating or support. "
            "Relate these to object shape and support geometry before changing the asset origin. "
            "Use red_silhouette_area if available to compare pre-grasp object size across both recorded exterior views. "
            "When initial_visible_surface is available, compare each exterior view with the measured native visible "
            "surface. Account for occlusion and report pixel residuals before using the stereo silhouette estimate "
            "to change a rigid body's position. "
            "For missing targets, first_static_box_hits counts rays to modelled part centers intercepted by a named "
            "static box in that native view. Check the obstructing asset against the real view before editing it. "
            "blocked_real_stereo_targets identifies specific box parts crossing the camera ray to a triangulated "
            "real target. Use its entry point and the real surfaces to check each suspected obstruction. "
            "Make source-supported changes to initial assets, geometry, friction and mass. "
            +native_failure.repair_fields(source["family"], root)
            +SCHEMA+"\n"+qualification.repair_guidance()+"\n"+REPAIR_GUIDANCE+"\n"+
            json.dumps(dict(events=indexed,assets=assets,audit=audit)))
    asset_evidence = root/"refinement-evidence.json"
    if not action_review and asset_evidence.is_file():
        instruction += (
            "\nSource-backed asset measurements: "+asset_evidence.read_text()+
            "\nResolve the earliest validated asset mismatch before tuning dynamics. Match material and color separately "
            "from initial pose and functional geometry. Where two asset parts must meet, keep the visual and collision "
            "surfaces aligned and edit the assembly together. Keep the recorded controls and acceptance checks fixed. "
            "If a measurement is ambiguous, identify the missing evidence instead of assigning a metric change."
        )
    def propose(err):
        result=provider.request(usage_root,"oracle",instruction+"\nValidation feedback: "+err,images,round_index=round_index)
        return native_failure.candidate_edits(result,source["family"],root,round_index) if not action_review else result
    comparison = folder/"comparison.json"
    review_path = provider.review_cache_path(folder/f"comparison-{digest([instruction, physics['compiled_key']])[:16]}.json")
    review=cached(review_path,propose,lambda v:check_review(v,plan["events"],assets,source["family"],native=True))
    if review_path != comparison:
        provider.save(comparison,review)
    passed=not issues and not any(r["issues"] for r in numerical) and all(e["verdict"]=="match" for e in review["events"])
    return passed,review
