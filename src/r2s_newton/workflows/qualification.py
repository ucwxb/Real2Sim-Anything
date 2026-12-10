"""Source-only event annotations and independent checks on the retained MuJoCo rollout."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

PROTOCOL = "source-event-audit-v1"
# Distances are evaluated in the original camera aspect ratio.
MAX_DIAGONAL_ERROR = 0.06
MAX_HOLD_DRIFT_M = 0.01
HOLD_SECONDS = 0.25


def repair_guidance():
    return ("Identify the first frame that fails a frozen check. Record the observed contact pair, "
            "direction and duration, then change the implicated geometry or physical parameter. "
            "Use a held-out camera and repeat the full replay to validate the change.")


def annotation_prompt(plan, source, frames, *, assets=None):
    from .physics_modeling import SOURCE_GUIDANCE, kind
    models = {k: a["physics"] for k, a in (assets or {}).items() if kind(a) != "rigid"}
    release = (
        " Only if a gripper acquires and then releases a grasp, add "
        "release:{hand:left|right,search_from_frame:int,window:[first,last]}. "
        "After a push, tap or press with no observed grasp, use an ordinary post-contact row with hand:none "
        "and omit release, including when a gripper leaves a hinged part after pushing it. "
        "Use original source frame indices. Search start must precede acquisition of this particular grasp, "
        "since an earlier drop must remain visible to the evaluator. Mark the narrowest supported release "
        "window from the original views and choose a printed frame within that window for this row. "
        "The row's required contact hand is none for the post-release check."
        if assets is not None else ""
    )
    return (
        "Annotate only the original video tiles. These annotations will be frozen before simulation. "
        "For each frozen event return one row per manipulated or outcome-critical target. "
        "Use the printed frame nearest the described event, in order. Mark unobservable events "
        "or outcomes requiring a physical representation missing from the supplied scene as unsupported. "
        "Per target row give at most ONE observation for each camera, even if both grippers appear. "
        "The hand field can be both; record only the clearly visible pinch in that camera. "
        "Each row: {event_index:zero-based, frame:int, body:exact asset id, hand:left|right|both|none, "
        "outcome:visible|settled|unsupported, observations:[{view, center:[u,v], "
        "pinch_side:left|right|null,pinch:[u,v]|null}]}. "
        "hand denotes required physical gripper contact at this time, none for no required contact. "
        "settled denotes a stationary final hold/placement over the preceding quarter second. "
        "center is the visible silhouette centroid of that target. pinch is the visible fingertip midpoint "
        "(for human hand: thumb/index pinch point). Supply pinch even for a non-contact hand if visible. "
        "All coordinates are within ONE image tile, normalized [0,1], origin top left. Include all views in "
        "which the target can be located, omit occluded observations. Never invent a hidden measurement. "
        "Return JSON {checks:[...]}."
        + release
        + (" Add the top-level physical array for task-relevant mechanisms only. Do not annotate "
           "incidental background props unless they affect the manipulation. " + SOURCE_GUIDANCE if models else "")
        + json.dumps(dict(plan=plan, frames=frames.tolist(), views=list(source["videos"]),
                          **({"physical_models": models} if models else {})))
    )


def validate(value, plan, source, frames, *, assets=None):
    rows = value["checks"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 6 * len(plan["events"]):
        raise ValueError("Expected one or more target checks per event")
    ids = {a["id"] for a in plan["assets"]}
    events = set()
    for r in rows:
        idx = r["event_index"]
        if type(idx) is not int or idx not in range(len(plan["events"])):
            raise ValueError("Invalid event index")
        events.add(idx)
        if type(r["frame"]) is not int or r["frame"] not in frames or r["body"] not in ids:
            raise ValueError("Use exact printed frame and inventory body ID")
        if r["hand"] not in ("left", "right", "both", "none") or r["outcome"] not in (
            "visible",
            "settled",
            "unsupported",
        ):
            raise ValueError("Invalid hand or outcome")
        observations = r["observations"]
        if assets is not None and "release" in r:
            release = r["release"]
            start = release["search_from_frame"]
            first, last = release["window"]
            if (release["hand"] not in ("left", "right") or r["hand"] != "none"
                    or any(type(f) is not int for f in (start, first, last))
                    or not 0 <= start < first <= last < source["frames"]
                    or not first <= r["frame"] <= last):
                raise ValueError("A release needs a pre-grasp search start, visible hand and source-time window")
        if not isinstance(observations, list) or len({o["view"] for o in observations}) != len(observations):
            raise ValueError("Expected unique camera measurements")
        for o in observations:
            if o["view"] not in source["videos"] or o.get("pinch_side") not in (None, "left", "right"):
                raise ValueError("Unknown source view or hand")
            if (o.get("pinch") is None) != (o.get("pinch_side") is None):
                raise ValueError("Pinch coordinate requires a named hand")
            for point in [o["center"]] + ([o["pinch"]] if o.get("pinch") is not None else []):
                v = np.asarray(point, dtype=float)
                if v.shape != (2,) or not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
                    raise ValueError("Use normalized image coordinates")
    if events != set(range(len(plan["events"]))):
        raise ValueError("Every frozen event needs a row including unobservable events")
    if assets is not None:
        from .physics_modeling import validate_observations
        validate_observations(value.get("physical", []), assets, source, frames)


def audit(folder, source, contract):
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    # Segment IDs are encoded as RGB integers. Multisampling blends neighbouring
    # IDs at silhouettes and can produce values outside MuJoCo's geometry table.
    model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    results = []
    required_contact = False
    checked_pinch = set()
    w = 480
    h = 2 * round(w * source["height"] / source["width"] / 2)
    dims = np.array([w, h])
    diag = np.linalg.norm(dims)

    with (
        np.load(folder / "robot_trajectory.npz", allow_pickle=False) as trace,
        mj.Renderer(model, h, w) as renderer,
    ):
        renderer.enable_segmentation_rendering()
        names = trace["object_names"].tolist()
        poses = trace["object_poses"][:, :, [0, 1, 2, 4, 5, 6, 3]]
        times = trace["time"]
        if (times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or poses.shape != (len(times), len(names), 7) or not np.isfinite(poses).all()
                or len(set(names)) != len(names)):
            raise ValueError("Invalid recorded pose trajectory")
        q = trace["q"]
        contacts = trace["named_gripper_contact"]
        cameras = trace.get("camera_world_from_mujoco")
        if (
            len(times) != source["frames"]
            or len(q) != len(times)
            or contacts.shape != (len(q), 2, len(names))
        ):
            raise ValueError("Incomplete rollout evidence")
        masks = {}
        for row in contract["checks"]:
            frame, body = row["frame"], row["body"]
            target = names.index(body)
            body_id = model.body("asset_" + body).id
            issues = []
            record = dict(
                event_index=row["event_index"], frame=frame, body=body, issues=issues, observations=[]
            )
            results.append(record)
            if row["outcome"] == "unsupported" or not row["observations"]:
                issues.append("insufficient source observation or unsupported physical representation")
            hands = {"none": (), "left": (0,), "right": (1,), "both": (0, 1)}[row["hand"]]
            radius = max(1, round(0.1 * source["fps"]))
            for hand in hands:
                required_contact = True
                flags = contacts[max(0, frame - radius) : frame + radius + 1, hand, target]
                if not flags.any():
                    issues.append(f"missing named {('left', 'right')[hand]} gripper contact within 0.1 s")
            if row["outcome"] == "settled":
                if times[frame] - times[0] < HOLD_SECONDS:
                    issues.append("insufficient observed hold duration")
                else:
                    start = np.searchsorted(times, times[frame] - HOLD_SECONDS)
                    xyz = poses[start:frame + 1, target, :3]
                    drift = np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)
                    hold = {"max_position_deviation_from_mean_m": float(drift.max())}
                    record["hold"] = hold
                    if hold["max_position_deviation_from_mean_m"] > MAX_HOLD_DRIFT_M:
                        issues.append("object drifted during observed hold")
            data.qpos[:] = q[frame]
            if cameras is not None:
                cam = model.camera("ego")
                cam.pos[:] = cameras[frame, :3, 3]
                cam.quat[:] = Rotation.from_matrix(cameras[frame, :3, :3]).as_quat()[[3, 0, 1, 2]]
                cam.fovy[:] = np.degrees(
                    2 * np.arctan(source["height"] / (2 * source["motion"]["intrinsic"][1, 1]))
                )
            mj.mj_forward(model, data)
            for obs in row["observations"]:
                view = obs["view"]
                cam = model.camera(view)
                key = (frame, view)
                if key not in masks:
                    renderer.update_scene(data, camera=view)
                    seg = renderer.render()
                    geom = seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
                    ids = np.full((h, w), -1, dtype=np.int32)
                    ids[geom] = model.geom_bodyid[seg[:, :, 0][geom]]
                    masks[key] = ids
                yy, xx = np.nonzero(masks[key] == body_id)
                item = {"view": view, "visible_pixels": int(len(xx))}
                record["observations"].append(item)
                if len(xx) < 4:
                    issues.append(f"{view}: target not measurable")
                else:
                    center = np.array([xx.mean() + 0.5, yy.mean() + 0.5])
                    item["sim_center_uv"] = (center / dims).tolist()
                    item["center_error_diagonal"] = float(
                        np.linalg.norm(center - dims * obs["center"]) / diag
                    )
                    if item["center_error_diagonal"] > MAX_DIAGONAL_ERROR:
                        issues.append(f"{view}: target silhouette centroid residual")
                if obs.get("pinch") is not None:
                    s = obs["pinch_side"][0]
                    if source.get("embodiment") == "dual_franka":
                        pinch=data.site(obs["pinch_side"]+"_pinch").xpos
                    elif source.get("family") == "droid":
                        pinch = data.site("tcp").xpos
                    else:
                        tips = [model.body(f"gripper_{s}_{part}_link5").id for part in ("inner", "outer")]
                        pinch = data.xpos[tips].mean(axis=0)
                    T = np.eye(4)
                    T[:3, 3] = data.cam_xpos[cam.id]
                    T[:3, :3] = data.cam_xmat[cam.id].reshape(3, 3) @ np.diag([1, -1, -1])
                    f = h / (2 * np.tan(np.radians(float(cam.fovy[0])) / 2))
                    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
                    camera_point = (pinch - T[:3, 3]) @ T[:3, :3]
                    depth = camera_point[2:]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        uv = ((K @ camera_point)[:2] / depth)[None, :]
                    if depth[0] > 0 and np.isfinite(uv).all():
                        checked_pinch.add(view)
                        err = float(np.linalg.norm(uv[0] - dims * obs["pinch"]) / diag)
                        item["pinch_error_diagonal"] = err
                        if err > MAX_DIAGONAL_ERROR:
                            issues.append(f"{view}: pinch reprojection residual")
                    else:
                        issues.append(f"{view}: pinch outside camera projection")
    issues = []
    for view, fit in source.get("camera_fits", {}).items():
        if fit["status"] != "fit":
            issues.append(f"{view}: exterior camera has no validated held-out fit")
    if not required_contact:
        issues.append("no source-identified manipulation contact")
    if not checked_pinch:
        issues.append("no observable pinch reprojection")
    observed_views = {o["view"] for row in results for o in row["observations"]}
    if observed_views != set(source["videos"]):
        issues.append("incomplete source-view coverage")
    return dict(
        protocol=PROTOCOL,
        passed=not issues and all(not r["issues"] for r in results),
        global_issues=issues,
        checks=results,
        image_tolerance_diagonal=MAX_DIAGONAL_ERROR,
    )
