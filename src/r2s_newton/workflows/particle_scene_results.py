"""Score complete DROID particle trajectories and the paired source events."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from urllib.error import URLError

from r2s_newton.contract import digest

from . import provider
from .pipeline import cached, read
from .sources import sheet

VLM_REVIEW = "particle-vlm-review.json"


def cloth_area(vertices, faces):
    spacing = .002
    shifted = np.round((vertices-vertices.min(axis=0))/spacing).astype(np.int32)[:,:2]
    if np.any(shifted.max(axis=0)>750):
        return 0.
    width,height = shifted.max(axis=0)+1
    mask = np.zeros((height,width),dtype=np.uint8)
    for face in faces:
        cv2.fillConvexPoly(mask,shifted[face],1)
    return float(mask.sum()*spacing**2)


def folded_half_overlap(points, faces, rest, axis_xy, *, spacing_m=.002):
    """Compare where the two original material halves land in the support plane."""
    xy=np.asarray(points,dtype=float)[:,:2]
    faces=np.asarray(faces,dtype=int)
    rest=np.asarray(rest,dtype=float)
    axis=np.asarray(axis_xy,dtype=float)
    if axis.shape!=(2,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1.e-9 or not 0.<spacing_m:
        raise ValueError("Expected an annotated in-plane fold direction")
    u=rest[:,:2]@axis
    mid=.5*(u.min()+u.max())
    sides=u[faces].mean(1)>mid
    if not sides.any() or sides.all():
        raise ValueError("Fold direction must separate material on both sides")
    uv=np.rint((xy-xy.min(0))/spacing_m).astype(np.int32)
    w,h=uv.max(0)+1
    if w>2000 or h>2000:
        raise ValueError("Fold footprint exceeds measurement bounds")
    masks=[]
    for group in (sides,~sides):
        mask=np.zeros((h,w),dtype=np.uint8)
        for face in faces[group]:
            cv2.fillConvexPoly(mask,uv[face],1)
        masks.append(mask)
    a,b=masks
    return {"half_overlap_iou":float((a&b).sum()/max(1,(a|b).sum())),
            "half_areas_m2":[float(mask.sum()*spacing_m**2) for mask in masks]}


def lifted_cloth_area_fraction(points, record, clearance_m=.03, *, before_grasp=None):
    """Measure how much actual cloth clears the support; ignore tall lone vertices."""
    faces = np.asarray(record["faces"])
    rest = np.asarray(record.get("rest_xyz",record["initial_xyz"]))[faces]
    areas = np.linalg.norm(np.cross(rest[:,1]-rest[:,0],rest[:,2]-rest[:,0]),axis=1)
    support_z = record["support_bounds"][1][2]
    altitude=points[:,:,2][:,faces]
    airborne = (altitude>support_z+clearance_m).all(axis=2)
    if before_grasp is not None:
        reference=before_grasp[faces,2]
        airborne &= (altitude-reference).mean(2)>.25*clearance_m
    return np.sum(airborne*areas,axis=1)/areas.sum()


def cloth_mesh_sampling(record, events):
    """Report material-space sampling at reset and around the first captured patch."""
    rest = np.asarray(record.get("rest_xyz",record["initial_xyz"]))
    faces = np.asarray(record["faces"])
    edges = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    lengths = np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    result = {"vertices":len(rest), "triangles":len(faces),
              "rest_edge_p50_p90_m":np.percentile(lengths,[50,90]).tolist()}
    geometry=record.get("geometry_review",{})
    hem=geometry.get("hem_collision",{})
    if (record.get("separate_rest_shape") and hem.get("boundary_segments")
            and hem.get("rest_mesh_sha256")==digest([record["rest_xyz"],record["faces"]])):
        local=lengths[np.isin(edges,np.unique(hem["boundary_segments"])).any(axis=1)]
        if local.size:
            result["registered_hem"]={"rest_mesh_sha256":hem["rest_mesh_sha256"],
                "p90_m":float(np.percentile(local,90)),"width_m":hem["width_m"],
                "already_refined":bool(geometry.get("local_hem_refinement"))}
    pinch = next((e for e in events if e.get("action")=="pinch" and e.get("vertices")),None)
    if pinch:
        local = lengths[np.isin(edges,pinch["vertices"]).any(axis=1)]
        if local.size:
            result["first_patch_edge_p50_p90_m"] = np.percentile(local,[50,90]).tolist()
        if pinch.get("shared_pad_footprint_m"):
            result["shared_pad_footprint_m"] = pinch["shared_pad_footprint_m"]
    return result


def first_pinch_support(record, events):
    """Describe what the solver actually constrained at the first pinch."""
    first = next((event for event in events if event["action"]=="pinch"),None)
    if first is None or not first.get("vertices"):
        return None
    held = set(first["vertices"])
    faces = np.asarray(record["faces"])
    xyz = np.asarray(record.get("rest_xyz", record["initial_xyz"]))
    one_hop = faces[np.isin(faces,list(held)).sum(axis=1)>=2]
    pending = held.copy()
    components = 0
    while pending:
        components += 1
        frontier = {pending.pop()}
        while frontier:
            adjacent = (set(one_hop[np.isin(one_hop,list(frontier)).any(axis=1)].ravel()) & pending)
            pending -= adjacent
            frontier = adjacent
    held_faces = xyz[faces[np.isin(faces,list(held)).all(axis=1)]]
    area = np.linalg.norm(np.cross(held_faces[:,1]-held_faces[:,0],held_faces[:,2]-held_faces[:,0]),axis=1).sum()*.5
    return {"vertex_count":len(held),"rest_mesh_components":components,"fully_constrained_face_area_m2":float(area)}


def first_grasp_target_result(points, record, events, steps_per_frame):
    """Score the first grasp against the source-authored material edge, not any pinch."""
    target = record.get("first_grasp_target")
    if target is None:
        return None
    first = next((event for event in events if event["action"]=="pinch" and event.get("vertices")),None)
    if first is None:
        return {"passed":False,"reason":"no_first_pinch"}
    frame = int(round(first["step"]/steps_per_frame))
    if not 0<=frame<len(points):
        return {"passed":False,"reason":"first_pinch_outside_trace","frame":frame}
    held = np.asarray(first["vertices"])
    rest = np.asarray(record.get("rest_xyz", record["initial_xyz"]))
    a,b = rest[np.asarray(target["boundary_segments"]),:2].transpose(1,0,2)
    d = b-a
    rel = rest[held,None,:2]-a
    t = np.clip(np.sum(rel*d,axis=-1)/np.maximum(np.sum(d*d,axis=-1),1.e-15),0.,1.)
    boundary = np.linalg.norm(rel-t[:,:,None]*d,axis=-1).min(1)
    center = np.asarray(first.get("centroid_world_m",points[frame,held].mean(0)))
    offset = center-np.asarray(target["target_xyz_m"])
    center_error = float(np.linalg.norm(offset))
    vertical_error = float(offset[2])
    geometry = first_pinch_support(record,[first])
    timing = target["frame_window"][0]<=frame<=target["frame_window"][1]
    on_edge = bool(boundary.max()<=target["max_rest_distance_m"])
    location = center_error<=target["max_world_distance_m"]
    vertical_tolerance=target.get("max_vertical_error_m")
    if vertical_tolerance is not None and not (np.isfinite(vertical_tolerance) and vertical_tolerance>0.):
        raise ValueError("Source grasp height tolerance must be finite and positive")
    height_ok=None if vertical_tolerance is None else bool(abs(vertical_error)<=vertical_tolerance)
    connected = geometry["vertex_count"]>=2 and geometry["rest_mesh_components"]==1
    return {"frame":frame,"timing_passed":timing,"on_target_hem":on_edge,"world_location_passed":location,
            "height_passed":height_ok,"vertical_error_m":vertical_error,
            "connected_patch":connected,"passed":bool(timing and on_edge and location and connected and height_ok is not False),
            "max_rest_hem_distance_m":float(boundary.max()),"center_error_m":center_error,"support":geometry}


def cloth_support_crossings(points, record):
    """Track vertices that start on the top side and remain over the finite support."""
    if "support_bounds" not in record:
        return None
    low,high = np.asarray(record["support_bounds"])
    box = record.get("support_box") or {}
    center = np.array(box.get("center_m",(low+high)/2))
    half = np.array(box.get("half_size_m",(high-low)/2))
    angle = np.radians(box.get("yaw_deg",0.))
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    radii = np.asarray(record.get("particle_radii_m",record["parameters"]["particle_radius_m"]))
    top = center[2]+half[2]
    eligible = points[0,:,2] >= top-.0001
    first = None
    peak = 0.
    for frame, xyz in enumerate(points):
        eligible &= (np.abs((xyz[:,:2]-center[:2])@rotation) < half[:2]-radii.reshape(-1,1)).all(axis=1)
        depth = top-xyz[:,2]
        excursion = eligible & (depth > radii)
        if excursion.any():
            if first is None:
                first = frame
            peak = max(peak,float(depth[excursion].max()))
    return {"passed":first is None, "first_crossing_frame":first, "max_depth_below_top_m":peak}


def source_pinch_result(rows, name, events, stride, calibration, source):
    """Independently locate the first annotated pinch with the frozen source cameras."""
    from .agibot_landmarks import triangulate
    from .droid import contact_camera_matrices

    first = min((r for r in rows if r["body"] == name and r["hand"] in ("right","left")),
                key=lambda r:r["frame"], default=None)
    if first is None:
        return None
    cams = contact_camera_matrices(calibration, source, first["frame"])
    marks = {o["view"]: o["pinch"] for o in first["observations"] if o.get("pinch") is not None
             and o.get("pinch_side") == first["hand"] and o["view"] in cams}
    dims = np.array([source["width"], source["height"]])
    fit = triangulate(cams, marks, dims)
    if fit is None:
        return None
    xyz = np.array(fit["silhouette_xyz_m"])
    # Propagate annotation uncertainty by displacing each mark in each image axis.
    shifts = []
    for view, mark in marks.items():
        for shift in ((3,0),(-3,0),(0,3),(0,-3)):
            perturbed = triangulate(cams, marks | {view: np.asarray(mark)+shift/dims}, dims)
            if perturbed is None:
                return None
            shifts.append(np.linalg.norm(np.asarray(perturbed["silhouette_xyz_m"])-xyz))
    tolerance = max(.015, 2*max(shifts))
    report = dict(source_frame=first["frame"], source_xyz_m=xyz.tolist(), views=list(marks),
                  max_annotation_shift_m=float(max(shifts)), tolerance_m=float(tolerance))
    pinch = next((e for e in events if e["action"] == "pinch" and e.get("vertices")),None)
    if pinch is None or pinch.get("centroid_world_m") is None:
        return report | {"passed":False, "reason":"missing_measured_pinch"}
    error = float(np.linalg.norm(xyz-np.asarray(pinch["centroid_world_m"])))
    return report | {"actual_frame":pinch["step"]/stride, "error_m":error, "passed":error <= tolerance}


def receiver_registration(vessel, pose, rows, cameras, source):
    """Fit a static receiving vessel on the support plane and cross-check later external views."""
    from scipy.optimize import least_squares

    name = vessel["path"].rsplit("/",1)[-1]
    dims = np.array([source["width"],source["height"]])
    marks = {(row["frame"], obs["view"]): dims*obs["center"]
             for row in rows if row["body"] == name and row["hand"] == "none"
             for obs in row["observations"] if obs.get("center") is not None
             and obs["view"].startswith("exterior_") and obs["view"] in cameras}
    fit_views = [view for frame,view in marks if frame == 0]
    if len(fit_views) < 2:
        return None
    held = [(frame,view) for frame,view in marks if frame > 0 and view in fit_views]
    if {view for _,view in held} != set(fit_views):
        return None
    # Reject recordings where the target moves or the stationary annotations are inconsistent.
    if any(np.linalg.norm(marks[frame,view]-marks[0,view]) > 4 for frame,view in held):
        return None
    world = Rotation.from_quat(pose[3:]).apply(vessel["points"])+pose[:3]
    def residual(xy, keys):
        errors = []
        for frame,view in keys:
            k,cam = cameras[view]
            pixel = (world+np.r_[xy,0.]-cam[:3,3]) @ cam[:3,:3] @ k.T
            if np.any(pixel[:,2] <= 0):
                return np.full(len(keys)*2, 1.e4)
            uv = pixel[:,:2]/pixel[:,2,None]
            errors.extend((uv.min(0)+uv.max(0))/2-marks[frame,view])
        return np.asarray(errors)
    fit = least_squares(residual,[0.,0.],args=([(0,v) for v in fit_views],),bounds=(-.025,.025))
    before = residual([0.,0.],held).reshape(-1,2)
    after = residual(fit.x,held).reshape(-1,2)
    reduced = np.linalg.norm(before,axis=1)-np.linalg.norm(after,axis=1)
    # Use each fixed camera independently over validation frames. Subpixel changes
    # at one frame are within annotation precision.
    by_view = [reduced[[v == view for _,v in held]].mean() for view in fit_views]
    if np.any(fit.active_mask) or not fit.success or min(by_view) < 1. or reduced.min() < -1.:
        return None
    return {"body":name,"xy_delta_m":fit.x.tolist(),"fixed_exterior_views":fit_views,
            "validation_frames":sorted({frame for frame,_ in held}),
            "holdout_envelope_center_rms_px":[float(np.sqrt(np.mean(np.sum(d*d,axis=1)))) for d in (before,after)]}


def vessel_reset_projections(record, poses, rows, calibration, source):
    """Project actual vessel envelopes into each marked source view, with no occlusion assumption."""
    from .droid import contact_camera_matrices

    cameras = contact_camera_matrices(calibration,source,0)
    dims = np.array([source["width"],source["height"]])
    result = {}
    for vessel, pose in zip(record["vessels"], poses, strict=True):
        name = vessel["path"].rsplit("/",1)[-1]
        row = next((r for r in rows if r["body"] == name and r["frame"] == 0), None)
        if row is None:
            continue
        world = Rotation.from_quat(pose[3:]).apply(vessel["points"])+pose[:3]
        observations = {}
        for obs in row["observations"]:
            view = obs["view"]
            if obs.get("center") is None or view not in cameras:
                continue
            intrinsic, cam = cameras[view]
            pixel = (world-cam[:3,3]) @ cam[:3,:3] @ intrinsic.T
            if np.any(pixel[:,2] <= 0):
                continue
            uv = pixel[:,:2]/pixel[:,2,None]
            center = (uv.min(0)+uv.max(0))/2
            observations[view] = {"envelope_minus_source_center_px":(center-dims*obs["center"]).tolist(),
                                  "envelope_size_px":np.ptp(uv,axis=0).tolist()}
        if observations:
            result[name] = observations
    return result


def grasp_targets_passed(assessment):
    return all(m.get(key,{}).get("passed",True) for m in assessment["mechanisms"].values()
               for key in ("first_grasp_target","source_pinch_location"))


def pinch_neighborhood_strain(points, record, events, frames, radius_m=.045):
    """Read localized tensile strain at matched frames, around the first held patch."""
    first = next((event for event in events if event["action"]=="pinch"),None)
    if first is None or not first.get("vertices"):
        return None
    initial = np.asarray(record["initial_xyz"])
    rest = np.asarray(record["rest_xyz"]) if record.get("separate_rest_shape") else initial
    faces = np.asarray(record["faces"])
    edges = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    length = np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    held = np.asarray(first["vertices"])
    midpoint = (initial[edges[:,0]]+initial[edges[:,1]])*.5
    nearby = (np.linalg.norm(midpoint[:,None]-initial[held],axis=2).min(1)<=radius_m)&(length>0)
    attached = np.isin(edges[nearby],held).any(1)
    if not nearby.any():
        return None
    result = {}
    a,b = edges[nearby].T
    for frame in frames:
        strain = np.maximum(0.,np.linalg.norm(points[frame,a]-points[frame,b],axis=1)/length[nearby]-1)
        result[str(frame)] = {"p95_tensile_strain":float(np.quantile(strain,.95)),
                              "max_edge_length_ratio":float(strain.max()+1),
                              "worst_edge_touches_grasp":bool(attached[strain.argmax()])}
        if attached.any():
            result[str(frame)]["grasp_adjacent_p90_length_ratio"] = float(np.quantile(strain[attached],.90)+1)
    return {"radius_m":radius_m,"edge_count":int(nearby.sum()),"frames":result}


def first_pinch_deformation(points, record, events, steps_per_frame):
    """Expose local stretching and the amount of fabric lifted while the first grip is closed."""
    grip = next((i for i,event in enumerate(events)
                 if event["action"]=="pinch" and event.get("vertices")),None)
    if grip is None:
        return None
    start = max(0,(events[grip]["step"]+steps_per_frame-1)//steps_per_frame)
    release = next((event for event in events[grip+1:] if event["action"]=="release"),None)
    stop = min(len(points),(release["step"]+steps_per_frame-1)//steps_per_frame) if release else len(points)
    if start>=stop:
        return None
    frames = range(start,stop)
    local = pinch_neighborhood_strain(points,record,[events[grip]],frames)
    if not local:
        return None
    rows = local["frames"]
    peak_frame = max(frames,key=lambda frame:rows[str(frame)]["max_edge_length_ratio"])
    peak = rows[str(peak_frame)]
    return {"peak_local_edge_length_ratio":peak["max_edge_length_ratio"],
            "peak_grasp_adjacent_p90_length_ratio":max(row.get("grasp_adjacent_p90_length_ratio",1.)
                                                         for row in rows.values()),
            "peak_local_strain_frame":peak_frame,
            "peak_lifted_cloth_area_fraction":float(lifted_cloth_area_fraction(
                points[start:stop],record,before_grasp=points[max(0,start-1)]).max())}


def staged_cloth_checks(record, events, deformation, steps_per_frame, frames, *, points=None):
    """Separate a successful grasp, material response and ordered regrasp coverage."""
    policy=record.get("cloth_validation")
    if not policy:
        return None
    if not policy.get("grasp_required",True):
        return {"initial_grasp_passed":None,"first_release_passed":None,"pinch_deformation_passed":None,
                "regrasps":[],"passed":True}
    steps=events or []
    first=next((event for event in steps if event["action"]=="pinch"),None)
    first_frame=None if first is None else first["step"]/steps_per_frame
    grasp_window=policy.get("first_grasp_window")
    initial=bool(first is not None and
                 (not grasp_window or grasp_window[0]<=first_frame<=grasp_window[1]))
    if first is None and grasp_window and frames-1<grasp_window[1]:
        initial=None
    release_window=policy.get("first_release_window")
    release=next((event for event in steps if first and event["action"]=="release"
                  and event["step"]>first["step"]),None)
    release_frame=None if release is None else release["step"]/steps_per_frame
    first_release_ok=None
    if release_window:
        first_release_ok=(release_window[0]<=release_frame<=release_window[1] and release.get("reason") in (None,"jaws_opened")
                          if release is not None else (None if frames-1<release_window[1] else False))
    later=[]
    closed=None
    released=False
    for event in steps:
        if first is None or event["step"]<=first["step"]:
            continue
        if event["action"]=="release":
            if closed is not None:
                later.append((closed,event["step"]/steps_per_frame,event.get("reason")))
                closed=None
            released=True
        elif event["action"]=="pinch" and released:
            closed=event["step"]/steps_per_frame
            released=False
    if closed is not None:
        later.append((closed,frames-1,None))
    response=bool(deformation and
                  deformation["peak_grasp_adjacent_p90_length_ratio"]<=policy["max_grasp_adjacent_length_ratio"]
                  and deformation["peak_lifted_cloth_area_fraction"]>=policy["min_first_lifted_area_fraction"])
    if initial is None or (release_window and first_release_ok is None):
        response=None
    windows=[]
    minimum=policy.get("min_regrasp_lift_area_fraction")
    lifted=lifted_cloth_area_fraction(points,record) if minimum is not None and points is not None else None
    for start,end in policy.get("regrasp_windows",[]):
        candidates=[]
        for frame,until,reason in later:
            if (not start<=frame<=end or until-frame<policy.get("min_regrasp_hold_frames",0)
                    or reason not in (None,"jaws_opened")):
                continue
            if minimum is not None and (lifted is None or
                    lifted[int(np.floor(frame)):int(np.floor(until))+1].max()<minimum):
                continue
            candidates.append(frame)
        windows.append({"window":[start,end],"matched_frame":min(candidates) if candidates else None,
                        "passed": True if candidates else (None if frames-1<end else False)})
    return {"initial_grasp_passed":initial,"first_grasp_frame":first_frame,"first_grasp_window":grasp_window,
            "first_release_passed":first_release_ok,
            "pinch_deformation_passed":response,"regrasps":windows,
            "passed":initial is True and response is True and (not release_window or first_release_ok is True)
                     and all(window["passed"] is True for window in windows)}


def source_cloth_grasp_window(rows, name):
    """Bracket first contact with the source observations before and after acquisition."""
    observations = sorted((row for row in rows if row["body"] == name), key=lambda row: row["frame"])
    first = next((i for i,row in enumerate(observations) if row["hand"] in ("left","right","both")), None)
    if first is not None and 0 < first < len(observations)-1:
        before, current, following = observations[first-1:first+2]
        if before["hand"] == "none" and following["hand"] == current["hand"] and before["frame"] < following["frame"]:
            return [before["frame"], following["frame"]]
    return None


def cloth_visual_clearance(points, record):
    if not record.get("static_visual_geometry"):
        return None
    from .cloth_validation import overlap_masks

    samples=np.unique(np.r_[np.arange(0,len(points),4),len(points)-1])
    sampled=points[samples]
    overlaps=np.zeros(sampled.shape[:2],dtype=bool)
    for geometry in record["static_visual_geometry"].values():
        for mask in overlap_masks(geometry,sampled.reshape(-1,3),margin=.001).values():
            overlaps |= mask.reshape(overlaps.shape)
    frac=overlaps.mean(1)
    i=int(frac.argmax())
    limit=record["cloth_validation"]["max_visual_overlap_fraction"]
    return {"passed":bool(frac[i]<=limit),"frame":int(samples[i]),"max_fraction":float(frac[i]),"limit":limit}


def cloth_result(points, record, source, milestone):
    faces = np.asarray(record["faces"])
    samples = [0,*milestone.get("folded_frames",[]),len(points)-1]
    areas = np.asarray([cloth_area(points[i],faces) for i in samples])
    ratios = areas/max(areas[0],1.e-9)
    initial = points[0]
    low,high = map(np.asarray,record["support_bounds"])
    terminal = points[-max(2,round(source["fps"]*.30)):]
    if "support_box" in record:
        from .cloth_reconstruction import in_support
        supported = in_support(terminal.reshape(-1,3),record["support_box"],.015)
    else:
        supported = ((terminal[:,:,:2]>=low[:2]-.015)&(terminal[:,:,:2]<=high[:2]+.015)).all(axis=2)
    final_support_fraction = float(supported.mean())
    terminal_height_p90 = float(np.quantile(terminal[:,:,2],.9)-high[2])
    terminal_speed_p90 = float(np.quantile(np.linalg.norm(np.diff(terminal,axis=0),axis=2),.9)
                               * source["fps"]) if len(terminal)>1 else None
    edge_height = np.quantile(points[:,:,2],.98,axis=1)
    edge_lift = float(edge_height.max()-edge_height[0])
    edges = np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    material_rest = np.asarray(record["rest_xyz"]) if record.get("separate_rest_shape") else initial
    initial_edges = np.linalg.norm(material_rest[edges[:,0]]-material_rest[edges[:,1]],axis=1)
    edge_lengths = np.linalg.norm(points[:,edges[:,0]]-points[:,edges[:,1]],axis=2)
    peak_strain = float(np.quantile(edge_lengths/initial_edges-1,.95,axis=1).max())
    validation=record.get("cloth_validation")
    rules=validation.get("placement",{}) if validation is not None else {
        "intermediate_max_footprint":.72,"terminal_max_footprint":.42,"min_final_supported":.92,
        "min_edge_lift_m":.06,"max_p95_strain":.20}
    passed=(ratios[-1]<rules.get("terminal_max_footprint",float("inf"))
            and all(r<rules.get("intermediate_max_footprint",float("inf")) for r in ratios[1:-1])
            and final_support_fraction>=rules.get("min_final_supported",0.)
            and edge_lift>=rules.get("min_edge_lift_m",0.)
            and peak_strain<=rules.get("max_p95_strain",float("inf"))
            and terminal_height_p90<=rules.get("terminal_max_p90_height_m",float("inf"))
            and ("terminal_max_p90_speed_m_s" not in rules or (
                 terminal_speed_p90 is not None and terminal_speed_p90<=rules["terminal_max_p90_speed_m_s"])))
    return {"sampled_frame_indices":samples,"footprint_area_fraction":ratios.tolist(),
            "final_supported_fraction":final_support_fraction,
            "max_edge_lift_p98_m":edge_lift,
            "peak_p95_tensile_strain":peak_strain,
            "max_vertical_excursion_m":float(points[:,:,2].max()-initial[:,2].max()),
            "terminal_height_p90_m":terminal_height_p90,"terminal_speed_p90_m_s":terminal_speed_p90,
            "passed":bool(passed)}


def measured_cloth_manipulation(output, points, record, *, full):
    """Check source-aligned motion, settling and silhouette when configured."""
    policy=record.get("cloth_validation") or {}
    stages=policy.get("manipulation_review",[])
    retreats=policy.get("pad_retreat_review",[])
    shape_policy={key:policy[key] for key in ("fold_settling_review","outline_review","source_surface_review",
                                             "material_transport_review")
                  if policy.get(key)}
    if not (stages or retreats or shape_policy):
        return None
    from .cloth_full_capture import stage_contact, stage_geometry
    from .cloth_solver_compare import read_prefix

    report={}
    if stages or retreats:
        if (output/"cloth-contact-boundary.json").is_file():
            meta,_,poses,stride=read_prefix(output,full=full)
            report.update(stage_contact(points,record,meta,poses,stride,
                                        {"manipulation_review":stages,"pad_retreat_review":retreats}))
        else:
            for key,windows in (("manipulation_checks",stages),("pad_retreat_checks",retreats)):
                if windows:
                    report[key]=[s | {"passed":False,"reasons":["missing_recorded_pad_boundary"]} for s in windows]
    geometry_checks=("fold_settling","source_outline","source_surface","material_transport")
    if shape_policy:
        geometry=stage_geometry(points,np.asarray(record["faces"]),record,shape_policy)
        report.update({key:geometry[key] for key in geometry_checks if key in geometry})
    checks=(check for key in ("manipulation_checks","pad_retreat_checks",*geometry_checks)
            for check in report.get(key,[]) if "passed" in check)
    report["cloth_stage_checks_passed"]=all(check["passed"] is True or
                                           (not full and check["passed"] is None) for check in checks)
    return report


def receiver_plane_crossings(receiver_local, rim_z, radius, in_source):
    """First downward passage per released particle at the receiver's moving aperture plane."""
    z=receiver_local[:,:,2]-rim_z
    crosses=(z[:-1]>0)&(z[1:]<=0)&~in_source[1:]
    particles=np.flatnonzero(crosses.any(axis=0))
    if not len(particles):
        return {"particles":0,"inside_aperture":0}
    before=crosses[:,particles].argmax(axis=0)
    start=receiver_local[before,particles]
    end=receiver_local[before+1,particles]
    weight=(rim_z-start[:,2])/(end[:,2]-start[:,2])
    xy=start[:,:2]+weight[:,None]*(end[:,:2]-start[:,:2])
    distance=np.linalg.norm(xy,axis=1)
    return {"particles":len(particles),"inside_aperture":int((distance<radius).sum()),
            "first_crossing_frame":int(before.min()+1),"receiver_radius_m":float(radius),
            "median_radial_distance_m":float(np.median(distance)),
            "median_offset_in_receiver_xy_m":np.median(xy,axis=0).tolist()}


def liquid_particle_spacing(points, spacing, frames):
    """Measure persistent particle overlap independently of rendered marker size."""
    from scipy.spatial import cKDTree
    samples=[]
    for j in sorted(set(frames)):
        distances=cKDTree(points[j]).query(points[j],k=2)[0][:,1]
        samples.append({"frame":int(j),"median_m":float(np.median(distances)),
                        "fraction_below_tenth_spacing":float(np.mean(distances<.1*spacing))})
    return {"seed_spacing_m":spacing,"samples":samples,
            "passed":sum(r["fraction_below_tenth_spacing"]>.5 for r in samples)<2}


def static_lip_capacity(vessel,pitch_deg):
    """Volume below the lowest lip of a circular vessel in static equilibrium."""
    from scipy.integrate import trapezoid
    z=np.linspace(0.,vessel["z_m"][-1],201)
    radii=np.interp(z,vessel["z_m"],vessel["r_m"])
    angle=np.deg2rad(np.clip(pitch_deg,0.,180.))[:,None]
    cut=(z[-1]-z)*np.cos(angle)/np.maximum(np.sin(angle),1.e-9)-radii[-1]
    a=np.clip(cut/np.maximum(radii,1.e-12),-1.,1.)
    fraction=(np.arccos(-a)+a*np.sqrt(1.-a*a))/np.pi
    fraction=np.where(angle<=1.e-8,1.,np.where(angle>=np.pi-1.e-8,0.,fraction))
    return trapezoid(np.pi*radii*radii*fraction,z,axis=1)*1.e6


def lowest_lip_alignment(vessels,poses,frames):
    """Plumb line from the lowest pouring point relative to the receiving aperture."""
    bottle,receiver=vessels
    rows=[]
    for frame in sorted(set(frames)):
        a,b=poses[frame]
        rotation=Rotation.from_quat(a[3:])
        vertical=rotation.inv().apply([0.,0.,1.])
        slope=np.linalg.norm(vertical[:2])
        if slope<.01:
            continue
        radial=-vertical[:2]/slope*bottle["r_m"][-1]
        lip=a[:3]+rotation.apply([*radial,bottle["local_floor_m"]+bottle["z_m"][-1]])
        receiving=Rotation.from_quat(b[3:])
        center=b[:3]+receiving.apply([0.,0.,receiver["local_floor_m"]+receiver["z_m"][-1]])
        normal=receiving.apply([0.,0.,1.])
        if normal[2]<=.1:
            continue
        fall=float((lip-center)@normal/normal[2])
        at_plane=lip-np.array([0.,0.,fall])
        rows.append({"frame":int(frame),"drop_to_aperture_plane_m":fall,
                     "plumb_distance_to_center_m":float(np.linalg.norm(at_plane-center)),
                     "aperture_radius_m":float(receiver["r_m"][-1])})
    return rows


def liquid_result(points, poses, record, source):
    inside = []
    for index, vessel in enumerate(record["vessels"]):
        trajectory = poses[:,index]
        local = np.asarray([rot.inv().apply(row-t[:3]) for rot,row,t in
                 zip(Rotation.from_quat(trajectory[:,3:]),points,trajectory,strict=True)])
        z = local[:,:,2]-vessel["local_floor_m"]
        radii = np.interp(z,vessel["z_m"],vessel["r_m"])
        inside.append((z>=-.002)&(z<vessel["z_m"][-1])&(np.linalg.norm(local[:,:,:2],axis=2)<radii))
    in_source,in_receiver = inside
    receiver=record["vessels"][1]
    crossings=receiver_plane_crossings(local,receiver["local_floor_m"]+receiver["z_m"][-1],
                                       receiver["r_m"][-1],in_source)
    in_receiver = in_receiver&~in_source
    floor_z = record["floor_z_m"]
    spill = ~in_source&~in_receiver&(points[:,:,2]<floor_z+.018)
    rest = ~(in_source|in_receiver|spill)
    volume_ml = record["volume_ml"]/points.shape[1]
    received = in_receiver.sum(axis=1)*volume_ml
    axis = Rotation.from_quat(poses[:,0,3:]).apply([0,0,1])
    pitch = np.degrees(np.arccos(np.clip(axis[:,2],-1,1)))
    lift = poses[:,0,2]-poses[0,0,2]
    captured = float(np.median(received[-max(1,round(source["fps"]*.30)):]))
    first = np.flatnonzero(received>2.)
    before_pickup = max(1,int(np.flatnonzero(lift>.025)[0])) if np.any(lift>.025) else len(lift)
    result={"seed_ml":record["volume_ml"],"max_bottle_lift_m":float(lift.max()),"peak_bottle_tilt_deg":float(pitch.max()),
            "terminal_tilt_deg":float(pitch[-1]),"terminal_receiver_ml":captured,
            "receiver_plane_crossings":crossings,
            "min_pre_lift_bottle_fraction":float(in_source[:before_pickup].mean(axis=1).min()),
            "first_receiver_frame":int(first[0]) if first.size else None,
            "terminal_compartments_ml":dict(zip(("bottle","receiver","spill","elsewhere"),
                                   (float(m[-1].sum()*volume_ml) for m in (in_source,in_receiver,spill,rest)))),
            "passed":bool(captured>min(10,record["volume_ml"]*.10) and lift.max()>.04 and
                          pitch.max()>75 and pitch[-1]<25)}

    if record.get("source_transfer_observation"):
        result["source_transfer_observation"]=record["source_transfer_observation"]
    capacities=static_lip_capacity(record["vessels"][0],pitch)
    peak=int(pitch.argmax())
    result["lowest_lip_alignment"]=lowest_lip_alignment(record["vessels"],poses,[peak])
    result["static_lip_capacity"]={"peak_tilt_frame":peak,"capacity_at_peak_ml":float(capacities[peak]),
        "frames_below_initial_volume":int((capacities<record["volume_ml"]).sum())}
    if record.get("solver")=="pbf" and points.shape[1]>=2:
        spacing=record["parameters"]["particle_spacing_m"]
        frames=[0,max(0,before_pickup-1),peak,len(points)//2,len(points)-1]
        result["particle_spacing"]=liquid_particle_spacing(points,spacing,frames)
        result["passed"] &= result["particle_spacing"]["passed"]
    return result


def seated_rim_reprojection(vessel, poses, marks, cameras):
    """Measure visible arc-to-ring distances at annotated reset and pre-contact frames."""
    import re
    from scipy.spatial import cKDTree

    angle=np.linspace(0.,2.*np.pi,720,endpoint=False)
    radius=vessel["r_m"][-1]
    ring=np.column_stack((radius*np.cos(angle),radius*np.sin(angle),
                         np.full_like(angle,vessel["local_floor_m"]+vessel["z_m"][-1])))
    scores={}
    for label,observations in marks.items():
        match=re.search(r"frame(\d+)",label)
        if not match or int(match[1])>=len(poses):
            continue
        frame=int(match[1])
        pose=poses[frame]
        world=Rotation.from_quat(pose[3:]).apply(ring)+pose[:3]
        if isinstance(observations,list):
            # Original DROID annotation order uses the two fixed exterior cameras.
            observations=dict(zip(("exterior_1_left","exterior_2_left"),observations,strict=True))
        errors={}
        for view,points in observations.items():
            if view not in cameras or view=="wrist_left" or not len(points):
                continue
            k,cam=cameras[view]
            projected=(world-cam[:3,3])@cam[:3,:3]@k.T
            if np.min(projected[:,2])<=0:
                continue
            pixels=projected[:,:2]/projected[:,2,None]
            distances=cKDTree(pixels).query(points)[0]
            errors[view]=float(np.sqrt(np.mean(distances**2)))
        if errors:
            scores[label]=errors
    return scores


def rim_pad_depth(local_pad, vessel):
    """Depth below the opening and inside its radial profile, measured at pad vertices."""
    height = local_pad[:,2] - vessel["local_floor_m"]
    depth = vessel["z_m"][-1] - height
    radial_margin = np.interp(height,vessel["z_m"],vessel["r_m"]) - np.linalg.norm(local_pad[:,:2],axis=1)
    inside = (height >= 0) & (depth >= 0) & (radial_margin > 0)
    return {"deepest_below_rim_m":float(depth.max()),
            "deepest_inside_cavity_m":float(depth[inside].max()) if inside.any() else None}


def droid_pad_frames(replay, frames, frame_count):
    """Posed collision vertices and finger tangent in the replay's robot-base frame."""
    from .droid_gripper import reference_model, finger_geometry
    from .droid_usd import body_path

    path=replay/"render_trajectory.npz"
    if not path.is_file() or not frames:
        return []
    with np.load(path,allow_pickle=False) as trace:
        paths=trace["body_paths"].tolist()
        poses=trace["positions_rotations_xyzw"]
    if len(poses)!=frame_count:
        raise ValueError("Particle and robot replays must share the frame clock")
    model=reference_model()
    sides=[]
    for index,vertices in finger_geometry(model):
        name=model.body(index).name
        path=body_path(name).replace("/Robot/","/World/Franka/",1)
        if path not in paths:
            return []
        sides.append((name,paths.index(path),vertices))
    rows=[]
    for frame in sorted(set(frames)):
        if not 0<=frame<len(poses):
            continue
        pads={}
        for name,index,vertices in sides:
            pose=poses[frame,index]
            rotation=Rotation.from_quat(pose[3:])
            pads[name]=(rotation.apply(vertices)+pose[:3],rotation.apply([0.,0.,1.]))
        rows.append((frame,pads))
    return rows


def source_mark_to_pads(replay, point, frame_count, radius):
    """Compare a multi-view source pinch mark with the physical jaws around closure."""
    from r2s_newton.cloth_grasp import shared_pad_footprint

    frame=point["source_frame"]
    target=np.asarray(point["source_xyz_m"])
    rows=[]
    for index,pads in droid_pad_frames(replay,range(frame-3,frame+4),frame_count):
        (left,tangent),(right,_)=pads.values()
        axis=left.mean(axis=0)-right.mean(axis=0)
        length=np.linalg.norm(axis)
        if length<1.e-8:
            continue
        axis/=length
        footprint=shared_pad_footprint([left,right],axis,tangent,radius,0.)
        if footprint is None:
            continue
        basis,low,high=footprint
        xy=target@basis.T
        upper,lower=float((left@axis).min()),float((right@axis).max())
        rows.append({"frame":index,"signed_gap_m":upper-lower,
            "outside_pad_slab_m":max(0.,lower-target@axis,target@axis-upper),
            "outside_common_footprint_m":float(np.linalg.norm(np.maximum(0.,np.maximum(low-xy,xy-high))))})
    return rows


def vessel_pad_geometry(replay, vessel, vessel_poses, frames):
    """Measure DROID pad colliders in the moving vessel's frame."""
    if not all(k in vessel for k in ("local_floor_m","r_m","z_m")):
        return None
    rows=[]
    for frame,pads in droid_pad_frames(replay,frames,len(vessel_poses)):
        cup=vessel_poses[frame]
        inverse=Rotation.from_quat(cup[3:]).inv()
        rows.append({"frame":int(frame),"pads":{name:rim_pad_depth(inverse.apply(vertices-cup[:3]),vessel)
                    for name,(vertices,_) in pads.items()}})
    return rows or None


def primitive_surface_distance(points, part):
    """Signed distance in metres to supported authored contact primitives."""
    local=Rotation.from_euler("XYZ",part["rotation_rad"]).inv().apply(points-part["offset_m"])
    size=part["size"]
    if part["shape"]=="capsule":
        local[:,2]-=np.clip(local[:,2],-size[1],size[1])
        return np.linalg.norm(local,axis=1)-size[0]
    if part["shape"]=="box":
        gap=np.abs(local)-size
    elif part["shape"]=="cylinder":
        gap=np.column_stack((np.linalg.norm(local[:,:2],axis=1)-size[0],np.abs(local[:,2])-size[1]))
    else:
        raise ValueError("Unsupported vessel contact primitive")
    return np.linalg.norm(np.maximum(gap,0),axis=1)+np.minimum(gap.max(axis=1),0)


def nearest_vessel_parts(replay, poses, frames, parts, collision_indices):
    """Identify nearby modeled rim and wall sections; positions are surface samples, not forces."""
    from scipy.spatial import ConvexHull

    supported=[i for i in collision_indices if parts[i]["shape"] in {"box","capsule","cylinder"}]
    if not supported:
        return {}
    divisions=12
    weights=np.array([(divisions-i-j,i,j) for i in range(divisions+1)
                      for j in range(divisions+1-i)],dtype=float)/divisions
    reports=[]
    for frame,pads in droid_pad_frames(replay,frames,len(poses)):
        pose=poses[frame]
        inv=Rotation.from_quat(pose[3:]).inv()
        nearest={}
        for name,(vertices,_) in pads.items():
            local=inv.apply(vertices-pose[:3])
            triangles=local[ConvexHull(local).simplices]
            samples=(weights@triangles).reshape(-1,3)
            distances=[]
            for i in supported:
                signed=primitive_surface_distance(samples,parts[i])
                j=int(np.argmin(signed))
                distances.append((float(signed[j]),i,j))
            distance,part,j=min(distances)
            nearest[name]={"part":part,"shape":parts[part]["shape"],"sample_signed_distance_m":distance,
                           "sample_local_m":samples[j].tolist()}
        reports.append({"frame":frame,"pads":nearest})
    return {"excluded_part_indices":[i for i in collision_indices if i not in supported],"frames":reports}


def vessel_motion_in_gripper(replay, vessel, poses, acquisition, frames):
    """Relative rim position and vessel orientation after the observed acquisition."""
    from .droid_usd import body_path
    path=replay/"render_trajectory.npz"
    if not path.is_file() or not 0<=acquisition<len(poses):
        return []
    with np.load(path,allow_pickle=False) as trace:
        paths=trace["body_paths"].tolist()
        base=body_path("robotiq_85_base_link").replace("/Robot/","/World/Franka/",1)
        if base not in paths:
            return []
        gripper=trace["positions_rotations_xyzw"][:,paths.index(base)]
    if len(gripper)!=len(poses):
        raise ValueError("Cup and jaw trajectories must share the source clock")
    hand=Rotation.from_quat(gripper[:,3:]).inv()
    cup=Rotation.from_quat(poses[:,3:])
    rim=poses[:,:3]+cup.apply([0.,0.,vessel["local_floor_m"]+vessel["z_m"][-1]])
    local=hand.apply(rim-gripper[:,:3])
    attitude=hand*cup
    return [{"frame":int(f),"rim_shift_m":float(np.linalg.norm(local[f]-local[acquisition])),
             "relative_rotation_deg":float(np.rad2deg((attitude[acquisition].inv()*attitude[f]).magnitude()))}
            for f in sorted(set(frames)) if acquisition<=f<len(poses)]


def vessel_grasp_evidence(root, replay, body, source=None):
    checks_path = root / "source_checks.json"
    trace_path = replay / "robot_trajectory.npz"
    if not checks_path.is_file() or not trace_path.is_file():
        return None
    checks = [row for row in read(checks_path)["checks"] if row["body"] == body and row["hand"] == "right"]
    frames = sorted({row["frame"] for row in checks})
    if len(frames) < 2:
        return None
    spec = read(replay / "source/task_spec.json")
    roles = read(replay / "source/contact_roles.json")
    sensors = spec["evidence"]["contact_sensors"]
    filters = spec["evidence"]["contact_filters"]
    path = roles["objects"].get(body)
    fingers = roles["fingers"].get("right", [])
    if path not in sensors or len(fingers) != 2 or any(finger not in filters for finger in fingers):
        return None
    with np.load(trace_path, allow_pickle=False) as trace:
        magnitude = np.linalg.norm(trace["contact_forces"][:, sensors.index(path)][:, [filters.index(f) for f in fingers]],
                                   axis=-1)
    if not np.isfinite(magnitude).all():
        return None
    tick = frames[0] * spec["control_stride"]
    radius = round(spec["physics_hz"] * .20)
    settle = tick + radius
    carry_frame = frames[min(2, len(frames)-1)]
    carry_end = min(carry_frame * spec["control_stride"] + 1, len(magnitude))
    onset = magnitude[max(0, tick-radius):settle]
    carry = magnitude[settle:carry_end]
    if not len(onset) or not len(carry):
        return None
    gate = .05
    evidence = {"source_frames": frames[:3], "force_threshold_n": gate,
                "pad_peak_force_n": onset.max(axis=0).tolist(),
                "bilateral_steps_at_acquisition": int((onset > gate).all(axis=1).sum()),
                "bilateral_fraction_during_carry": float((carry > gate).all(axis=1).mean())}
    actions = (source or {}).get("gripper_action")
    bilateral = np.flatnonzero((onset > gate).all(axis=1))
    if len(frames) >= 3 and len(bilateral):
        stride = spec["control_stride"]
        start = max(0, tick-radius) + int(bilateral[0])
        duration = max(1, round(spec["physics_hz"]*.15))
        unloaded = (magnitude[start:carry_end] < gate).all(axis=1)
        if len(unloaded) >= duration:
            counts = np.convolve(unloaded.astype(int), np.ones(duration, dtype=int), mode="valid")
            losses = np.flatnonzero(counts == duration)
            if len(losses):
                frame = (start+int(losses[0]))//stride
                release = None
                if actions is not None:
                    before = actions[max(0, frame-3):frame+1]
                    after = actions[frame:min(frame+5, carry_frame+1)]
                    if len(before) and len(after):
                        release = bool(float(np.median(after)) < float(np.median(before))-.12)
                loss = {"frame": frame, "source_carry_frame": carry_frame, "release_command_observed": release}
                evidence["after_acquisition_contact_loss"] = loss
                if frame >= frames[1]:
                    evidence["after_lift_contact_loss"] = loss
    return evidence


def compare_cloth_probe(root, key, name, points, events, stride):
    """Compare a full reset with live short replays of the identical compiled scene."""
    rows = []
    for report in sorted((root/"probes").glob("*/output/diagnostic.json")):
        diagnostic = read(report)
        if diagnostic.get("compiled_key") != key or diagnostic.get("fixed_vessels"):
            continue
        output = report.parent
        trajectory = output/"scene-particle-trajectory.npz"
        journal = output/"scene-particle-physics.json"
        if not trajectory.is_file() or not journal.is_file():
            continue
        with np.load(trajectory,allow_pickle=False) as trace:
            if name not in trace:
                continue
            prefix = trace[name]
        n = min(len(points),len(prefix))
        if not n or prefix.shape[1:] != points.shape[1:]:
            continue
        distance = np.linalg.norm(prefix[:n]-points[:n],axis=-1)
        p95 = np.percentile(distance,95,axis=1)
        indices = np.flatnonzero(p95 > .002)
        def first_grip(items):
            return next((e["step"]/stride for e in items if e["action"]=="pinch" and e["step"]/stride<n),None)
        probe_events = read(journal)["assets"][name].get("contact_pinch_events",[])
        probe_frame,full_frame = first_grip(probe_events),first_grip(events)
        rows.append({"probe":report.parent.parent.name, "compared_frames":n,
                     "first_vertex_p95_delta_over_2mm_frame":int(indices[0]) if len(indices) else None,
                     "peak_vertex_p95_delta_m":float(p95.max()), "probe_first_grip_frame":probe_frame,
                     "full_first_grip_frame":full_frame, "capture_presence_agrees":(probe_frame is None)==(full_frame is None)})
    return rows


def assess(root, replay, source, data, *, use_gpt=True):
    scene = read(replay/"source/particle-scene.json")
    plan = read(root/"plan.json")
    physics = read(replay/"physics.json")
    checks_path = root/"source_checks.json"
    source_checks = read(checks_path)["checks"] if checks_path.is_file() else []
    calibration_file = replay/"source/source-camera-calibration.json"
    calibration = read(calibration_file) if source.get("family") == "droid" and calibration_file.is_file() else {}
    with np.load(replay/"scene-particle-trajectory.npz",allow_pickle=False) as trace:
        mechanisms = {}
        for asset in scene["particles"]:
            name = asset["name"]
            points = trace[name]
            if asset["kind"]=="fluid":
                mechanisms[name] = liquid_result(points,trace[name+"_vessels"],asset,source)
                vessels = asset.get("vessels", [])
                if vessels and calibration:
                    from .droid import contact_camera_matrices
                    if len(vessels) == 2 and not vessels[1].get("tool_geometry"):
                        registration = receiver_registration(vessels[1],trace[name+"_vessels"][0,1],
                            source_checks,contact_camera_matrices(calibration,source,0),source)
                        if registration:
                            mechanisms[name]["receiver_registration"] = registration
                    mechanisms[name]["vessel_reset_projections"] = vessel_reset_projections(
                        asset, trace[name+"_vessels"][0], source_checks, calibration, source)
                if vessels:
                    body = vessels[0]["path"].rsplit("/", 1)[-1]
                    evidence_file=root/"refinement-evidence.json"
                    diagnostics=read(evidence_file) if evidence_file.is_file() else {}
                    marks=diagnostics.get("vessel_rim_fit",{}).get(body,{}).get("manual_arc_marks_px")
                    if calibration and marks and all(k in vessels[0] for k in ("r_m","z_m","local_floor_m")):
                        arcs=seated_rim_reprojection(vessels[0],trace[name+"_vessels"][:,0],marks,
                            contact_camera_matrices(calibration,source,0))
                        if arcs:
                            mechanisms[name]["rim_arc_rms_px_by_view"]=arcs
                    grasp = vessel_grasp_evidence(root, replay, body, source)
                    if grasp:
                        mechanisms[name]["vessel_grasp_evidence"] = grasp
                        if source.get("family") == "droid" and grasp.get("source_frames"):
                            first = grasp["source_frames"][0]
                            frames = [first-1, first, first+1, *grasp["source_frames"][1:]]
                            pads = vessel_pad_geometry(replay,vessels[0],trace[name+"_vessels"][:,0],frames)
                            if pads:
                                from .droid_gripper import native_widths
                                tracking=native_widths(source,replay/"render_trajectory.npz",
                                    [{"frame":row["frame"],"hand":"right"} for row in pads])
                                mechanisms[name]["grasp_jaw_and_flange_tracking"]=tracking["at_required_contact"]
                                mechanisms[name]["rim_relative_pads"] = pads
                                mechanisms[name]["vessel_motion_in_gripper"]=vessel_motion_in_gripper(
                                    replay,vessels[0],trace[name+"_vessels"][:,0],first,frames)
                                mode=diagnostics.get("source_grasp_modes",{}).get(body)
                                if mode:
                                    mechanisms[name]["source_vessel_grasp"]=mode
                                    specs_path=replay/"source/asset-specs.json"
                                    indices=data.get("collision_parts",{}).get(body)
                                    if mode.get("mode")=="inside_outside_wall" and indices and specs_path.is_file():
                                        parts=read(specs_path)[body]["parts"]
                                        mechanisms[name]["nearest_pad_contact_parts"]=nearest_vessel_parts(
                                            replay,trace[name+"_vessels"][:,0],frames,parts,indices)
            else:
                milestones=data.get("milestones_by_asset",{}).get(name,data.get("milestones",{}))
                mechanisms[name] = cloth_result(points,asset,source,milestones)
                if support := cloth_support_crossings(points,asset):
                    mechanisms[name]["support_contact"] = support
                    mechanisms[name]["passed"] &= support["passed"]
                if stages:=measured_cloth_manipulation(replay,points,asset,full=True):
                    mechanisms[name].update(stages)
                    mechanisms[name]["passed"] &= stages["cloth_stage_checks_passed"]
                if clearance:=cloth_visual_clearance(points,asset):
                    mechanisms[name]["visual_clearance"]=clearance
                    mechanisms[name]["passed"] &= clearance["passed"]
                events = physics["scene_particles"][name].get("contact_pinch_events",[])
                if (root/"probes").is_dir():
                    stride = read(replay/"source/task_spec.json")["control_stride"]
                    repeats = compare_cloth_probe(root,physics["compiled_key"],name,points,events,stride)
                    if repeats:
                        mechanisms[name]["matched_probe_repeats"] = repeats
                mechanisms[name]["pinch_events"] = events
                mechanisms[name]["pinch_started"] = any(e["action"]=="pinch" for e in events)
                mechanisms[name]["first_pinch_support"] = first_pinch_support(asset,events)
                mechanisms[name]["mesh_sampling"] = cloth_mesh_sampling(asset,events)
                if calibration:
                    stride = read(replay/"source/task_spec.json")["control_stride"]
                    location = source_pinch_result(source_checks,name,events,stride,calibration,source)
                    from .cloth_reconstruction import fit_reset_translation
                    fit = fit_reset_translation(root,asset,points,calibration,source,location)
                    if fit:
                        mechanisms[name]["cloth_reset_registration"] = fit
                    if location is not None:
                        mechanisms[name]["source_pinch_location"] = location
                        if source.get("family")=="droid" and location.get("source_xyz_m") is not None:
                            pad_window=source_mark_to_pads(replay,location,len(points),
                                                          asset["parameters"]["particle_radius_m"])
                            if pad_window:
                                mechanisms[name]["source_mark_to_jaws"]=pad_window
                                from .droid_gripper import native_widths,support_approach
                                frame=location["source_frame"]
                                mechanisms[name]["pad_support_clearance"]=support_approach(source,replay,asset,
                                    [frame-16,frame-8,*[row["frame"] for row in pad_window]])
                                measurements=native_widths(source,replay/"render_trajectory.npz",
                                    [{"frame":row["frame"],"hand":"right"} for row in pad_window])
                                mechanisms[name]["grasp_jaw_and_flange_tracking"]=measurements["at_required_contact"]
                        mechanisms[name]["passed"] &= location["passed"]
                if asset.get("first_grasp_target") or asset.get("cloth_validation"):
                    stride = read(replay/"source/task_spec.json")["control_stride"]
                    target = first_grasp_target_result(points,asset,events,stride)
                    if target is not None:
                        mechanisms[name]["first_grasp_target"] = target
                        mechanisms[name]["passed"] &= target["passed"]
                    mechanisms[name]["first_pinch_deformation"] = first_pinch_deformation(points,asset,events,stride)
                    staged_asset = asset
                    if (policy:=asset.get("cloth_validation")) and "first_grasp_window" not in policy:
                        if window:=source_cloth_grasp_window(source_checks,name):
                            staged_asset = asset | {"cloth_validation": policy | {"first_grasp_window": window}}
                    checks=staged_cloth_checks(staged_asset,events,mechanisms[name]["first_pinch_deformation"],stride,len(points),
                                              points=points)
                    if checks is not None:
                        location = mechanisms[name].get("source_pinch_location")
                        if location is not None:
                            checks["initial_grasp_window_passed"] = checks["initial_grasp_passed"]
                            if not location["passed"]:
                                checks["initial_grasp_passed"] = False
                                checks["passed"] = False
                        mechanisms[name]["staged_cloth_checks"]=checks
                        mechanisms[name]["passed"] &= checks["passed"]
    numerics = physics["finite"] and physics["contacts_peak"]<physics["contacts_capacity"] and physics["max_penetration_m"]<=.01
    mechanical_pass = numerics and all(v["passed"] for v in mechanisms.values())
    result = {"physics_finite":physics["finite"],"numeric_contact_gate":numerics,
              "max_penetration_m":physics["max_penetration_m"],"mechanics_passed":mechanical_pass,
              "mechanisms":mechanisms,"event_review":None,
              "event_review_status":"local_only","passed":False}
    trajectory = replay/"robot_trajectory.npz"
    task = replay/"source/task_spec.json"
    if source.get("family") == "droid" and trajectory.is_file() and task.is_file():
        from .native_review import tracking_errors
        with np.load(trajectory,allow_pickle=False) as joints:
            if {"joint_position","controls"} <= set(joints.files):
                result["robot_tracking"] = tracking_errors(read(task),joints["joint_position"],joints["controls"],
                                                        source,[row for row in source_checks if row.get("hand")])
    if use_gpt:
        anchors = {0, source["frames"] - 1}
        measured = []
        for mechanism in mechanisms.values():
            cloth = mechanism.get("staged_cloth_checks") or {}
            vessel = mechanism.get("vessel_grasp_evidence") or {}
            loss = vessel.get("after_acquisition_contact_loss") or vessel.get("after_lift_contact_loss") or {}
            window = cloth.get("first_grasp_window")
            measured.extend(((sum(window)/2) if window else None, cloth.get("first_grasp_frame"),
                             loss.get("frame"), (mechanism.get("first_grasp_target") or {}).get("frame"),
                             mechanism.get("first_receiver_frame"), *vessel.get("source_frames", ())))
        source_anchors = [row["frame"] for row in source_checks if row.get("hand") != "none"]
        evenly_spaced = np.linspace(0, source["frames"] - 1, 12).astype(int).tolist()
        for frame in (*measured, *source_anchors, *evenly_spaced):
            if frame is not None and 0 <= frame < source["frames"]:
                anchors.add(int(round(frame)))
            if len(anchors) == 12:
                break
        frames = sorted(anchors)
        annotation = root / "source-material-review.json"
        materials = read(annotation) if annotation.is_file() else {}
        diagnostics_path = root / "refinement-evidence.json"
        diagnostics = read(diagnostics_path) if diagnostics_path.is_file() else None
        binding = {"compiled_key": physics["compiled_key"], "material_review": materials.get("key")}
        binding.update(provider.review_cache_stamp())
        binding["sampled_frames"] = frames
        binding["mechanics_sha256"] = digest([mechanisms, result.get("robot_tracking")])
        if diagnostics is not None:
            binding["contact_diagnostics"] = digest(diagnostics)

        def fields(**properties):
            return {"type": "object", "properties": properties, "required": list(properties),
                    "additionalProperties": False}

        evidence = {"type": "string"}
        verdict = {"type": "string", "enum": ["match", "mismatch", "uncertain"]}
        event_row = fields(verdict=verdict, evidence=evidence)
        material_row = fields(
            verdict=verdict,
            action={"type": "string", "enum": ["none", "appearance", "geometry", "contact", "parameters", "investigate"]},
            view={"type": "string", "enum": list(source["videos"])},
            frame={"type": "integer", "enum": sorted(set(frames))}, evidence=evidence,
        )
        events_by_index = {str(index): event for index, event in enumerate(plan["events"])}
        schema = fields(events=fields(**dict.fromkeys(events_by_index, event_row)),
                        first_failure={"type": ["string", "null"]},
                        materials=fields(**dict.fromkeys(mechanisms, material_row)))

        def validate(answer):
            if answer.get("inputs") != binding:
                raise ValueError("VLM review belongs to another compiled scene or source material review")
            events = answer["events"]
            if ([row["index"] for row in events] != list(range(len(plan["events"]))) or
                    not all(row["verdict"] in ("match", "mismatch", "uncertain") and row["evidence"]
                            for row in events)):
                raise ValueError("Return each event once, with a verdict and visible evidence")
            rows = answer.get("materials")
            if not isinstance(rows, dict) or rows.keys() != mechanisms.keys():
                raise ValueError("Return a visible material verdict for every particle asset")
            for row in rows.values():
                if (not isinstance(row, dict) or row.get("verdict") not in ("match", "mismatch", "uncertain")
                        or row.get("action") not in ("none", "appearance", "geometry", "contact", "parameters", "investigate")
                        or (row["verdict"] == "match") != (row["action"] == "none")
                        or row.get("view") not in source["videos"] or type(row.get("frame")) is not int
                        or row["frame"] not in frames
                        or not isinstance(row.get("evidence"), str) or not row["evidence"].strip()):
                    raise ValueError("Material verdict needs a sampled frame, view, evidence and repair action")

        def ask(error):
            images = {f"Real {view}": sheet(path, frames) for view, path in source["videos"].items()}
            images.update({f"Newton {view}": sheet(replay / (view + ".mp4"), frames) for view in source["videos"]})
            answer = provider.request(
                root, "oracle", "Compare matched real and Isaac Sim views at the supplied frames. "
                "Check every ordered event, including grasp, deformation or liquid flow, support and terminal state. "
                "For each particle asset also compare visible material appearance and construction at rest and loaded "
                "response during motion, separating the earliest discrepancy. Choose appearance for texture/color, "
                "geometry for contour, layer or vessel structure, contact or parameters for a supported physical failure, "
                "investigate when ambiguous, and none for a match. Unknown material coefficients remain unmeasured. "
                "Return events keyed by their supplied index, with verdict and evidence in each row. "
                "For each particle material, the action must be none only when the verdict is match. "
                "Use a short string or null for first_failure. "
                "Verdicts are match, mismatch or uncertain. Cite the original view name and one supplied frame. "
                f"Frames: {frames}. Frozen events: {events_by_index}. Source material review: {materials.get('assets', {})}. "
                f"Hand command tracking on the video clock: {result.get('robot_tracking')}. "
                f"Measured Newton trajectories: {mechanisms}. Contact revalidation evidence: {diagnostics}. "
                "For a carried open vessel, determine the source grasp mode from the approach and wrist view. "
                "Compare cloth_reset_registration.source_iou for each reviewed view. An absent translation candidate can coexist with a large reset-shape mismatch. "
                "For a cloth miss, check source_mark_to_jaws and pad_support_clearance before changing stiffness. If encoder FK crosses the modeled support before closure, check the table, pad geometry and robot-frame registration. "
                "For an inside/outside wall pinch, compare nearest_pad_contact_parts across lift, hardware and simulated jaw opening, and entry depth of each pad in rim_relative_pads "
                "through closure and lift. Bilateral force alone cannot identify the contacted surfaces. "
                "Compare vessel_motion_in_gripper through the pour and receiver_plane_crossings when liquid exits. "
                "Mark occluded source insertion depths as unmeasured. "
                "Identify the earliest discrepancy and keep earlier rigid contact evidence separate from cloth response. "
                f"Validation: {error}", images,
                asset="particle_vlm_review", round_index=int(replay.parent.name.split("-")[-1]), response_schema=schema,
            )
            rows = answer.get("events")
            if isinstance(rows, dict):
                if rows.keys() != events_by_index.keys():
                    raise ValueError("Return each indexed event exactly once")
                answer["events"] = [rows[index] | {"index": int(index)} for index in events_by_index]
            return answer | {"inputs": binding}

        try:
            review = cached(replay.parent / f"particle-vlm-review-{digest(binding)[:16]}.json", ask, validate, attempts=2)
            provider.save(replay.parent / VLM_REVIEW, review)
        except (URLError, TimeoutError, ValueError) as exc:
            result["event_review_status"] = type(exc).__name__
            result["event_review_error"] = str(exc)
            result["event_review_retryable"] = provider.retryable(exc)
        else:
            result["event_review"] = review
            result["event_review_status"] = "completed"
            result["passed"] = bool(mechanical_pass and all(row["verdict"] == "match" for row in review["events"])
                                    and all(row["verdict"] == "match" for row in review["materials"].values()))
    return result
