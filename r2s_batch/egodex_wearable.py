"""Bind a video-confirmed wrist accessory to the retargeted Panda wrist."""
import json

import h5py
import numpy as np
from r2s_newton.contract import digest


def measure(root, source, asset, side, observations):
    if side not in ("left","right") or len(observations)<5:
        raise ValueError("Insufficient real wrist accessory observations")
    with h5py.File(source["videos"]["ego"].with_suffix(".hdf5")) as h:
        transforms=h["transforms"]
        wrist=transforms[side+"Hand"][:,:3,3]
        pinch=(transforms[side+"ThumbTip"][:,:3,3]+transforms[side+"IndexFingerTip"][:,:3,3])/2
        camera=transforms["camera"][:]
        K=h["camera/intrinsic"][:]
    reports=[]
    for frame,center in observations:
        ray=camera[frame,:3,:3].T@(wrist[frame]-camera[frame,:3,3])
        px=(K if K.ndim==2 else K[frame])@ray
        norm=px[:2]/px[2]/[source["width"],source["height"]]
        reports.append(dict(frame=frame,marked_center=center,wrist_center=norm.tolist(),
                            normalized_distance=float(np.linalg.norm(np.array(center)-norm))))
    travel=float(np.linalg.norm(wrist-wrist[0],axis=1).max())
    if travel<.05 or max(r["normalized_distance"] for r in reports)>.05:
        raise ValueError("Real labeled accessory does not follow the recorded moving wrist")
    distance=float(np.median(np.linalg.norm(wrist-pinch,axis=1)))
    return dict(asset=asset,side=side,input_fingerprint=digest(json.loads((root/"input.json").read_text())),
                parent="/World/"+side.title()+"Franka/panda_hand",observations=reports,
                wrist_travel_m=travel,median_wrist_to_pinch_m=distance,
                local_xyz_m=[0.,0.,.1029-distance],local_rotation_rad=[0.,0.,0.],
                source="Original RGB wrist accessory centers and independently recorded EgoDex wrist joints")


def expected(root, assets):
    path=root/"wrist-attachment.json"
    if not path.is_file():
        return assets
    record=json.loads(path.read_text())
    name=record["asset"]
    if record["input_fingerprint"]!=digest(json.loads((root/"input.json").read_text())) or name not in assets:
        raise ValueError("Wearable registration differs from the source episode")
    target=assets[name]
    if target["dynamic"]:
        raise ValueError("Worn accessory cannot be a free task object")
    binding={k:record[k] for k in ("side","parent","local_xyz_m","local_rotation_rad")}
    return assets|{name:target|{"wrist_attachment":binding}}


def attachment(asset):
    binding=asset.get("wrist_attachment")
    if binding and (binding["side"] not in ("left","right") or
                    binding["parent"]!="/World/"+binding["side"].title()+"Franka/panda_hand" or asset["dynamic"]):
        raise ValueError("Invalid wrist attachment parent")
    return binding


def asset_path(asset):
    binding=attachment(asset)
    return (binding["parent"]+"/Wearables/" if binding else "/World/Assets/")+asset["id"]


def bound(root, solution):
    if not (root/"wrist-attachment.json").exists():
        return True
    from pxr import Usd, UsdPhysics
    record=json.loads((root/"wrist-attachment.json").read_text())
    path=solution/"asset-specs.json"
    if not path.is_file():
        return False
    assets=json.loads(path.read_text())
    if expected(root,assets)!=assets:
        return False
    name=record["asset"]
    stage=Usd.Stage.Open(str((solution/"scene.usda").resolve()))
    prim=stage.GetPrimAtPath(asset_path(assets[name]))
    return bool(prim and not stage.GetPrimAtPath("/World/Assets/"+name)
                and stage.GetPrimAtPath(record["parent"]).HasAPI(UsdPhysics.RigidBodyAPI)
                and stage.GetPrimAtPath(str(prim.GetPath())+"/part_0").HasAPI(UsdPhysics.CollisionAPI))
