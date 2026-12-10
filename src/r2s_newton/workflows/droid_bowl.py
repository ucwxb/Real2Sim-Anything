"""Rebuild the shallow metal bowl from its recorded circular rim, retaining its open cavity."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest
from .droid_camera_release import bound_cameras


def apply_measurement(root, assets):
    path=root/"bowl-calibration.json"
    if not path.is_file():
        return assets
    record=json.loads(path.read_text())
    if (record["source"]!=digest(json.loads((root/"input.json").read_text()))
            or record["camera_hash"]!=digest(bound_cameras(root)["cameras"])
            or not record["selected"]):
        return assets
    name=record["asset"]
    asset=assets[name]
    if asset["dynamic"] or not np.allclose(asset["rotation_rad"],0.,atol=1e-6):
        return assets
    x,y,rim_z,radius=record["fit"]
    floor_z=record["floor_world_z_m"]
    if not .005<rim_z-floor_z<.06:
        raise ValueError("Measured bowl rim must clear its supporting surface")
    reference=record["reference"]
    floor,wall=reference["parts"][:2]
    height=floor["size"][1]*2
    inner=radius*floor["size"][0]/record["original"][3]
    thickness=wall["size"][2]
    rise=rim_z-floor_z-height
    segment=np.hypot(radius-inner,rise)
    appearance=dict(metallic=.85,roughness=.24)
    parts=[floor|{"size":[inner,floor["size"][1]],**appearance}]
    slope=np.arctan2(rise,radius-inner)
    for angle in np.arange(48)*2*np.pi/48:
        radial=np.array([np.cos(angle),np.sin(angle),0.])
        tangent=np.array([-np.sin(angle),np.cos(angle),0.])
        side=radial*np.cos(slope)+np.array([0.,0.,np.sin(slope)])
        orientation=Rotation.from_matrix(np.column_stack((side,tangent,np.cross(side,tangent))))
        center=.5*(radius+inner)*radial+[0.,0.,height+rise/2]
        parts.append(wall|dict(offset_m=center.round(8).tolist(),rotation_rad=orientation.as_euler("XYZ").tolist(),
                               size=[segment/2,radius*np.tan(np.pi/48),thickness],**appearance))
    # Slide the original wire loop to the measured rim while retaining its gauge and length.
    for part in reference["parts"]:
        if part["shape"]=="capsule":
            pos=part["offset_m"].copy()
            pos[1]+=record["original"][3]-radius
            pos[2]+=rim_z-record["original"][2]
            parts.append(part|dict(offset_m=pos,**appearance))
    return assets|{name:asset|dict(position_m=[x,y,floor_z],parts=parts)}


def fit_rim(root, raw, observations, training, original):
    """Fit a horizontal circle to independently marked rim pixels in the original rectified videos."""
    import h5py
    from scipy.optimize import least_squares
    read=lambda p:json.loads(p.read_text())
    fits=bound_cameras(root)["cameras"]
    rows=[]
    with h5py.File(raw/"trajectory.h5") as h:
        for row in observations:
            fit=fits[row["view"]]
            pose=h["observation/camera_extrinsics/"+fit["serial"]+"_left"][row["frame"]]
            R=Rotation.from_euler("xyz",pose[3:]).as_matrix().T
            uv=np.asarray(row["points_xy_px"])
            # The source recording has four pixels for each resampled RLDS pixel in each dimension.
            u=np.column_stack((uv/4,np.ones(len(uv))))
            rows.append((np.asarray(fit["K"])@R,pose[:3],u))
    def errors(params,index):
        x,y,z,r=params
        projection,center,pixels=rows[index]
        H=projection@np.column_stack(([r,0.,0.],[0.,r,0.],np.array([x,y,z])-center))
        inv=np.linalg.inv(H)
        conic=inv.T@np.diag([1.,1.,-1.])@inv
        grad=pixels@conic
        return (grad*pixels).sum(axis=1)/(2*np.linalg.norm(grad[:,:2],axis=1))
    heldout=[i for i in range(len(rows)) if i not in training]
    sample_ids={(row["view"],row["frame"]) for row in observations}
    if not heldout or len(sample_ids)!=len(rows):
        raise ValueError("Independent held-out source frames are required")
    bounds=np.array(original)+np.array([[-.06,-.06,-.035,-.04],[.06,.06,.035,.04]])
    result=least_squares(lambda v:np.concatenate([errors(v,i) for i in training]),
                         original,bounds=bounds,loss="soft_l1",f_scale=.7)
    def report(params):
        return [np.percentile(abs(errors(params,i)),[50,90]).round(3).tolist() for i in heldout]
    prior,revised=report(original),report(result.x)
    return dict(source=digest(read(root/"input.json")),original=list(original),fit=result.x.tolist(),training=training,
                heldout=heldout,observations=observations,prior=prior,revised=revised,
                selected=bool(np.all(np.asarray(revised)<np.asarray(prior))))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=Path)
    parser.add_argument("raw",type=Path)
    args=parser.parse_args()
    record=json.loads((args.scene/"bowl-calibration.json").read_text())
    result=fit_rim(args.scene,args.raw,record["observations"],record["training"],record["original"])
    print(json.dumps(dict(fit=result["fit"],heldout_p50_p90_px=result["revised"],selected=result["selected"])))
