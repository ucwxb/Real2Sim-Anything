"""Repair a dual Panda wrist approach around the recorded pinch axis after a failed native replay."""
import json

import numpy as np

from . import dual_franka as dual
from .motion import calibration


def prescription(fit):
    return {side: dict(roll=fit[side]["jaw_roll_degrees"], seed=fit[side]["elbow_seed_rad"],
                       angle=fit[side]["approach_adjustment_degrees"], downward=fit[side].get("downward",0.))
            for side in dual.SIDES}


def approached(source, weight):
    if weight == 0:
        return source
    motion = dict(source["motion"])
    for side in dual.SIDES:
        pose = motion[side].copy()
        axis = pose[:, :3, 1]
        approach = (1-weight)*pose[:, :3, 2] + weight*np.array([0.,0.,-1.])
        approach -= axis*(axis*approach).sum(axis=1,keepdims=True)
        lengths = np.linalg.norm(approach,axis=1,keepdims=True)
        if np.any(lengths < .02):
            raise ValueError("Table-normal approach is degenerate on this recording")
        pose[:,:3,2] = approach/lengths
        pose[:,:3,0] = np.cross(axis,pose[:,:3,2])
        motion[side] = pose
    return dict(source,motion=motion)


def solve(model, source, adjustment, recipe, cache):
    offset, scale = calibration(adjustment)
    key = (recipe['roll'],tuple(recipe['seed']),recipe['angle'],recipe['downward'])
    if key not in cache:
        adapted = approached(source,recipe['downward'])
        cache[key] = dual._solve(model,adapted,offset,scale,recipe['roll']==180,recipe['seed'],recipe['angle'],
                                 reference_motion=source['motion'] if recipe['downward'] else None)
    return cache[key]


def combine(model, source, adjustment, pair, cache):
    left, right = [solve(model,source,adjustment,pair[s],cache) for s in dual.SIDES]
    q = left[0].copy()
    q[:,7:14] = right[0][:,7:14]
    fit = dict(left[1])
    for side,result in zip(dual.SIDES,(left,right)):
        fit[side] = dict(result[1][side],downward=pair[side]['downward'])
        real_z = source["motion"][side][:,:3,2]
        retarget_z = approached(source,pair[side]["downward"])["motion"][side][:,:3,2]
        fit[side]["p95_table_normal_tilt_degrees"] = float(np.percentile(np.rad2deg(
            np.arccos(np.clip((real_z*retarget_z).sum(axis=1),-1.,1.))),95))
        fit[side]["orientation_reference"] = "original recorded wrist for rms_source_orientation_error_rad"
    return q,fit,left[2]


def improves(previous, current):
    keys = ("peak_m","rms_m")
    return (all(current[k][m] <= previous[k][m]+.001 for k in previous for m in keys)
            and any(previous["fixed_scene"][m]-current["fixed_scene"][m] >= .005 for m in keys))


def preserves_arm_tracking(old, new):
    return (new['p95_ik_error_m'] <= old['p95_ik_error_m']+.002
            and new['rms_ik_error_m'] <= old['rms_ik_error_m']+.002
            and new['rms_source_closure_axis_error_rad'] <= old['rms_source_closure_axis_error_rad']+.04
            and new['peak_joint_speed_rad_s'] <= max(2.2,old['peak_joint_speed_rad_s']+.25))


def preserves_tracking(original, revised):
    return all(preserves_arm_tracking(original[s],revised[s]) for s in dual.SIDES)


def propose(model, source, adjustment, fit):
    """Compare complete trajectories. Keep both pinch errors, closing axes, speeds and interarm overlap bounded."""
    baseline = fit["pose_collisions"]["selected"]
    if baseline["fixed_scene"]["peak_m"] < .005:
        return None
    original = prescription(fit)
    cache = {}
    options = {s:[original[s]] for s in dual.SIDES}
    for angle,weight in [(a,0.) for a in (-145,-115,-85,-55,55,85,115,145,180)] + [(0,w) for w in (.6,.8,1.)]:
        for roll in (0,180):
            trial = dict(angle=angle,downward=weight,roll=roll,seed=dual.HOME)
            try:
                _,report,_ = solve(model,source,adjustment,trial,cache)
            except ValueError as exc:
                if 'approach is degenerate' in str(exc):
                    continue
                raise
            for side in dual.SIDES:
                new,old = report[side],fit[side]
                if preserves_arm_tracking(old,new):
                    options[side].append(trial)
    best = None
    for left in options['left']:
        for right in options['right']:
            if left==original['left'] and right==original['right']:
                continue
            pair = dict(left=left,right=right)
            q = solve(model,source,adjustment,left,cache)[0].copy()
            q[:,7:14] = solve(model,source,adjustment,right,cache)[0][:,7:14]
            metrics = dual.pose_collisions(model,q)
            if improves(baseline,metrics):
                score = sum(v['peak_m']+v['rms_m'] for v in metrics.values())
                if best is None or score < best['score']:
                    best = dict(score=score,recipe=pair,reference=baseline,selected=metrics,
                                frames=source["frames"],method="recorded pinch and closure axis; adjust wrist approach")
    return best


def apply(model, source, adjustment, decision):
    q,fit,cameras = combine(model,source,adjustment,decision["recipe"],{})
    fit['pose_collisions'] = dict(reference=decision['reference'],selected=dual.pose_collisions(model,q),
                                  fixed_scene_geometry=True,max_approach_adjustment_degrees=180)
    return q,fit,cameras


def preceding(candidate):
    for earlier in sorted(candidate.parent.glob("round-*"),reverse=True):
        path = earlier/"next-retarget.json"
        if earlier.name < candidate.name and path.is_file():
            return json.loads(path.read_text())
    return None


def propose_after_collision(folder, source, assets, adjustment):
    """Persist a source-preserving IK correction for the next native replay."""
    from r2s_newton.contract import digest
    from .provider import save
    key = digest([assets,adjustment])
    path = folder/"next-retarget.json"
    if path.is_file():
        return json.loads(path.read_text()).get("candidate_inputs")==key
    fit = json.loads((folder/"solution/control-fit.json").read_text())
    if fit.get("trajectory_repair"):
        return False
    if not fit.get("pose_collisions",{}).get("fixed_scene_geometry"):
        return False
    trial_key = digest([key,fit])
    evaluated = folder/"evaluated-retarget.json"
    if evaluated.is_file() and json.loads(evaluated.read_text()).get("inputs")==trial_key:
        return False
    model = dual.clearance_model(folder.parent.parent/"kinematics/dual-franka/scene.xml",assets)
    trial = propose(model,source,adjustment,fit)
    if trial:
        save(path,trial | {"candidate_inputs":key})
        return True
    save(evaluated,dict(inputs=trial_key,improved=False))
    return False
