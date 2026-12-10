"""Per-asset acceptance policy for deformable triangle-mesh scenes."""
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def asset_policies(document, legacy_asset=None):
    """Normalize the per-asset policy and accept the early single-asset draft."""
    if not document:
        return {}
    if "assets" in document:
        result=document["assets"]
    elif legacy_asset and document.get("validation"):
        rules=document["validation"]
        result={legacy_asset:document|{"validation":{
            "placement":{"intermediate_max_footprint":.72,"terminal_max_footprint":.42,
                         "min_final_supported":.92,"min_edge_lift_m":.06,"max_p95_strain":.20},**rules}}}
    else:
        raise ValueError("A cloth validation policy needs asset IDs")
    for name,config in result.items():
        if not name or Path(name).name!=name:
            raise ValueError("Invalid cloth policy asset ID")
        policy=config["validation"]
        windows=policy.get("regrasp_windows",[])
        all_windows=[*windows,*(policy[k] for k in ("first_grasp_window","first_release_window") if k in policy)]
        if any(type(a) is not int or type(b) is not int or not 0<=a<=b for a,b in all_windows):
            raise ValueError("Cloth event windows must use nonnegative source frame indices")
        if any(a[1]>=b[0] for a,b in zip(windows,windows[1:])):
            raise ValueError("Cloth regrasp windows must be ordered and disjoint")
        previous=-1
        for turn in policy.get("manipulation_review",[]):
            a,b=turn["window"]
            if (type(a) is not int or type(b) is not int or not 0<=a<=b or a<=previous or not turn.get("label")
                    or any(a<=end and b>=begin for begin,end in windows)):
                raise ValueError("Closed-pad turns must be labeled, ordered and separate from actual regrasp")
            previous=b
        mode=policy.get("appearance_mode","measured_pattern" if policy.get("require_measured_stripes") else "reviewed")
        if mode not in ("reviewed","recorded_color","measured_pattern"):
            raise ValueError("Unknown deformable appearance evidence mode")
        placement=policy.get("placement",{})
        if any(not math.isfinite(placement[k]) or placement[k]<0.
               for k in ("terminal_max_p90_height_m","terminal_max_p90_speed_m_s") if k in placement):
            raise ValueError("Terminal cloth height and speed limits must be finite and nonnegative")
        if policy.get("grasp_required",True):
            ratio=policy["max_grasp_adjacent_length_ratio"]
            lift=policy["min_first_lifted_area_fraction"]
            if not (math.isfinite(ratio) and ratio>=1. and 0.<lift<=1.):
                raise ValueError("Invalid local deformation limits")
    return result


def overlap_masks(asset, xyz, margin=.0001):
    """Return vertex masks for visible analytic solids."""
    local=Rotation.from_euler("XYZ",asset["rotation_rad"]).inv().apply(np.asarray(xyz)-asset["position_m"])
    hits={}
    for i,part in enumerate(asset["parts"]):
        q=Rotation.from_euler("XYZ",part["rotation_rad"]).inv().apply(local-part["offset_m"])
        radius=np.asarray(part["size"])-margin
        if np.any(radius<=0.):
            continue
        if part["shape"]=="box":
            inside=(np.abs(q)<radius).all(axis=1)
        elif part["shape"]=="ellipsoid":
            inside=(np.square(q/radius).sum(axis=1)<1.)
        elif part["shape"]=="cylinder":
            inside=(np.linalg.norm(q[:,:2],axis=1)<radius[0]) & (np.abs(q[:,2])<radius[1])
        else:
            raise ValueError(f"No analytic cloth clearance check for {part['shape']}")
        if inside.any():
            hits[i]=inside
    return hits


def overlapping_parts(asset, xyz, margin=.0001):
    return {part:int(mask.sum()) for part,mask in overlap_masks(asset,xyz,margin).items()}
