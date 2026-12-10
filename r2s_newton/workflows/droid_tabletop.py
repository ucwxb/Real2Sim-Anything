"""Register DROID support geometry to the recorded camera views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest
from . import droid, provider
from .droid_camera_release import bound_cameras


def tabletop(asset, index):
    part = asset["parts"][index]
    if (asset["dynamic"] or part["shape"] != "cylinder" or any(asset["rotation_rad"][:2])
            or any(part["rotation_rad"][:2]) or any(part["offset_m"][:2])):
        raise ValueError("Rim calibration requires a fixed, upright circular support")
    radius, half_height = part["size"]
    z = asset["position_m"][2]+part["offset_m"][2]+half_height
    return np.array([*asset["position_m"][:2],radius]),z


def edge_samples(video, frames, camera, height):
    cap = cv2.VideoCapture(str(video))
    images = []
    try:
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame))
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing real tabletop frame {frame}")
            images.append(image)
    finally:
        cap.release()
    img = np.median(images,axis=0).astype(np.uint8)
    h,w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(5,5),0)
    mask = ((gray>112)&(cv2.cvtColor(img,cv2.COLOR_BGR2HSV)[:,:,1]<92)).astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No bright support silhouette in real image")
    outline = max(contours,key=cv2.contourArea)
    rim = np.zeros_like(mask)
    cv2.polylines(rim,[cv2.convexHull(outline)],True,1,3)
    points = outline[:,0,:]
    x,y = points.T
    # Discard the image border and artificial hull edges across occluders.
    pixels = points[(rim[y,x]>0)&(x>=4)&(y>=4)&(x<w-4)&(y<h-4)]
    focal = h/(2*np.tan(np.radians(camera["fovy"])/2))
    center=np.array([w/2,h/2])
    if "K" in camera:
        K=np.asarray(camera["K"])
        focal,center=K[[0,1],[0,1]],K[:2,2]
    rotation = Rotation.from_quat(camera["quat"],scalar_first=True).as_matrix()@np.diag([1,-1,-1])
    pos = np.array(camera["pos"])
    rays = np.column_stack(((pixels-center)/focal,np.ones(len(pixels))))@rotation.T
    valid = rays[:,2]<-.03
    pixels,rays = pixels[valid],rays[valid]
    if len(pixels)<40 or np.ptp(pixels[:,0])<.25*w or np.ptp(pixels[:,1])<.2*h:
        raise ValueError("Insufficient coverage of the visible circular rim")
    world = pos + (height-pos[2])*rays/rays[:,2:]
    return world[:,:2],pixels,rotation,pos,focal,center


def rim_errors(params, observations, z):
    errors = []
    for xy,pixels,rotation,pos,focal,center in observations:
        radial = xy-params[:2]
        circle = params[:2]+params[2]*radial/np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-8)
        points = (np.column_stack((circle,np.full(len(xy),z)))-pos)@rotation
        projected = focal*points[:,:2]/points[:,2:]+center
        tangent = np.column_stack((-radial[:,1],radial[:,0],np.zeros(len(xy))))@rotation
        tangent = tangent[:,:2]-points[:,:2]*tangent[:,2:]/points[:,2:]
        tangent /= np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
        delta = projected-pixels
        errors.extend(delta[:,0]*tangent[:,1]-delta[:,1]*tangent[:,0])
    return np.asarray(errors)


def measure(root, source, assets, name, index):
    original,z = tabletop(assets[name],index)
    fits = bound_cameras(root)["cameras"]
    views = droid.VIEWS[:2]
    if any(fits[v]["status"]!="fit" for v in views):
        raise ValueError("Two independently calibrated exterior cameras are required")
    frames = np.rint(np.linspace(0,source["frames"]-1,6)).astype(int)
    train,holdout = [{v:edge_samples(source["videos"][v],group,fits[v],z) for v in views}
                     for group in (frames[::2],frames[1::2])]
    def fit(obs):
        return least_squares(rim_errors,original,args=(obs,z),loss="soft_l1",f_scale=1.5,
                             bounds=(np.r_[original[:2]-.6,.22],np.r_[original[:2]+.6,.85])).x
    candidate = fit(list(train.values()))
    report = {}
    for v,other in zip(views,reversed(views)):
        cross = fit([train[other]])
        report[v] = {k:np.percentile(abs(rim_errors(p,[holdout[v]],z)),[50,90]).tolist()
                     for k,p in (("prior",original),("other_camera_fit",cross),("combined_fit",candidate))}
    selected = all(all(np.array(row[key])<.8*np.array(row["prior"])) for row in report.values()
                   for key in ("other_camera_fit","combined_fit"))
    return dict(source_fingerprint=digest(json.loads((root/"input.json").read_text())),
                cameras_sha256=digest(fits),asset=name,part=index,height=z,original_xy_radius_m=original.tolist(),
                fitted_xy_radius_m=candidate.tolist(),fit_frames=frames[::2].tolist(),
                heldout_frames=frames[1::2].tolist(),heldout_p50_p90_pixels=report,selected=selected)


def measure_rectangle(root, raw, asset, half_extents, samples, training):
    """Fit XY center, half-extents and yaw at the recorded support height from labeled image edges."""
    import h5py
    cameras = bound_cameras(root)["cameras"]
    prior = np.array([*asset["position_m"][:2], *half_extents, asset["rotation_rad"][2]])
    height = asset["position_m"][2]
    observations = []
    with h5py.File(raw, "r") as trajectory:
        for row in samples:
            camera = cameras[row["view"]]
            pose = trajectory["observation/camera_extrinsics/" + camera["serial"] + "_left"][row["frame"]]
            projection = np.asarray(camera["K"]) @ Rotation.from_euler("xyz",pose[3:]).as_matrix().T
            observations.append((projection, pose[:3], row["edge"], np.asarray(row["pixels_320x180"])))
    signs = np.array([[-1,-1], [1,-1], [1,1], [-1,1]])
    def errors(params, indices):
        x, y, w, h, yaw = params
        corners = np.column_stack((signs * [w,h], np.zeros(4)))
        world = Rotation.from_euler("z", yaw).apply(corners) + [x,y,height]
        result = []
        for i in indices:
            proj, center, (a,b), pixels = observations[i]
            homogeneous = (world[[a,b]] - center) @ proj.T
            uv = homogeneous[:,:2] / homogeneous[:,2:]
            dx,dy = uv[1] - uv[0]
            result.extend((pixels - uv[0]) @ [-dy,dx] / np.hypot(dx,dy))
        return np.asarray(result)
    heldout = sorted(set(range(len(samples))) - set(training))
    if not training or not heldout:
        raise ValueError("Rectangle registration requires training and held-out perimeter observations")
    radii = np.array([.20,.2,.10,.15,.6])
    fitted = least_squares(errors,prior,args=(training,),bounds=(prior-radii,prior+radii),
                           loss="soft_l1",f_scale=1.2).x
    def scores(model):
        return [np.percentile(abs(errors(model,[i])),[50,90]).tolist() for i in heldout]
    original, revised = scores(prior), scores(fitted)
    return dict(asset=asset["id"],reference=asset,reference_half_extents_m=half_extents,
                fit_xyz_half_extents_yaw=[*fitted[:2],height,*fitted[2:]],training=training,heldout=heldout,
                samples=samples,prior_p50_p90_pixels=original,revised_p50_p90_pixels=revised,
                cameras_sha256=digest(cameras),source_fingerprint=digest(json.loads((root/"input.json").read_text())),
                selected=bool(np.all(np.asarray(revised) < np.asarray(original))))


def rectangular_support(assets, record):
    """Resize the measured board and its frame, preserving support height and local materials."""
    from .usd_assets import asset_bounds
    name = record["asset"]
    asset = assets[name]
    x, y, z, half_x, half_y, yaw = record["fit_xyz_half_extents_yaw"]
    before = record["reference"]
    half = np.array(record["reference_half_extents_m"])
    if before["dynamic"] or any(p["shape"] != "box" or any(p["rotation_rad"]) for p in before["parts"]):
        raise ValueError("Measured tabletop frame requires axis-aligned local box parts")
    compatible = len(asset["parts"]) == len(before["parts"]) and all(p["shape"] == "box" for p in asset["parts"])
    appearance = asset if compatible else before
    scale = np.array([half_x / half[0], half_y / half[1], 1.])
    parts = []
    for authored, original in zip(appearance["parts"], before["parts"]):
        parts.append(authored | {"size": (scale * original["size"]).tolist(),
                                 "offset_m": (scale * original["offset_m"]).tolist(),
                                 "rotation_rad": original["rotation_rad"]})
    result = asset | dict(position_m=[x, y, z], rotation_rad=[0., 0., yaw], parts=parts, dynamic=False)
    if result == asset:
        return assets
    for n, a in assets.items():
        if n == name:
            continue
        low, high = asset_bounds(a)
        center = (low + high) / 2
        on_before = np.all(abs(center[:2] - before["position_m"][:2]) <= half)
        if abs(low[2] - z) < .015 and on_before:
            local = Rotation.from_euler("z", -yaw).apply(center - [x,y,z])
            if np.any(abs(local[:2]) > [half_x,half_y]):
                raise ValueError(f"Registered table would remove support from {n}")
    return assets | {name: result}


def apply_measurement(root, assets):
    from .usd_assets import asset_bounds
    path = root/"tabletop-calibration.json"
    if not path.is_file():
        return assets
    record = json.loads(path.read_text())
    if (not record["selected"] or record["source_fingerprint"]!=digest(json.loads((root/"input.json").read_text()))
            or record["cameras_sha256"]!=digest(bound_cameras(root)["cameras"])):
        return assets
    if "fit_xyz_half_extents_yaw" in record:
        return rectangular_support(assets, record)
    name,index = record["asset"],record["part"]
    asset = assets[name]
    try:
        original,z = tabletop(asset,index)
    except (ValueError,IndexError):
        return assets
    candidate = np.array(record["fitted_xy_radius_m"])
    if abs(z-record["height"])>.001 or np.allclose(original,candidate):
        return assets
    # Each object initially supported at tabletop height must keep its center over the support.
    for n,a in assets.items():
        if n==name:
            continue
        low,high = asset_bounds(a)
        if abs(low[2]-z)<.015 and np.linalg.norm((high[:2]+low[:2])/2-candidate[:2])>=candidate[2]:
            return assets
    parts = list(asset["parts"])
    parts[index] = parts[index]|{"size":[float(candidate[2]),parts[index]["size"][1]]}
    return assets|{name:asset|{"position_m":[*candidate[:2].tolist(),asset["position_m"][2]],"parts":parts}}


if __name__=="__main__":
    from .native_batch import INPUTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("previous",type=Path)
    parser.add_argument("asset")
    parser.add_argument("part",type=int)
    args=parser.parse_args()
    assets=json.loads((args.previous/"solution/asset-specs.json").read_text())
    record=measure(args.root,droid.load(INPUTS/"droid",args.root.name),assets,args.asset,args.part)
    provider.save(args.root/"tabletop-calibration.json",record)
    print(json.dumps(record,indent=2))
