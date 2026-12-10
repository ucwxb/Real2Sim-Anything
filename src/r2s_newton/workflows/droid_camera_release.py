"""Bind rectified SVO intrinsics and recorded camera poses to an exact DROID episode."""
import argparse
import base64
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import h5py
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest
from . import droid, provider

RELEASE = "https://huggingface.co/KarlP/droid/blob/bcb840c3b496533e0adf548a54b51f2f00057837/intrinsics.json"
RELEASE_SHA256 = "78c76755b075ae53e74a28c543bb1b185c50aa976458e95fbc9ba880a8cd2d51"
CV_TO_USD = np.diag([1.,-1.,-1.])


def read(p):
    return json.loads(p.read_text())


def bound_cameras(root, solution=None):
    """Reproduce the optics a specific USD used, or select the current authoring optics."""
    if solution is not None:
        snapshot=solution/"source-camera-calibration.json"
        if snapshot.is_file():
            return read(snapshot)
    else:
        record=root/"hardware-cameras.json"
        if record.is_file():
            candidate=read(record)
            if (candidate["input_fingerprint"]==digest(read(root/"input.json"))
                    and candidate["baseline_sha256"]==digest(read(root/"camera_fits.json"))):
                if candidate.get("checks",{}).get("wrist_left",{}).get("selected"):
                    return candidate | {"wrist_housing":"rigid with recorded lens"}
                return candidate
    return dict(cameras=read(root/"camera_fits.json"))


def calibrate(root, inputs, intrinsics, source_hash):
    source=droid.load(inputs,root.name)
    folder=inputs/root.name/"raw-calibration"
    raw=folder/"trajectory.h5"
    metadata_file,=folder.glob("metadata_*.json")
    metadata=read(metadata_file)
    provenance=read(folder/"sources.json")
    for file in (raw,metadata_file):
        if hashlib.sha256(file.read_bytes()).hexdigest()!=provenance[file.name]["sha256"]:
            raise ValueError("Raw camera acquisition differs from its verified release")
    source_path=read(inputs/root.name/"source.json")["episode_metadata/file_path"][0]
    episode=source_path.split("r2d2-data-full/")[-1]
    if episode!=metadata["lab"]+"/"+metadata["hdf5_path"]:
        raise ValueError("Raw and RLDS episode paths differ")
    old=read(root/"camera_fits.json")
    fits=dict(old)
    reports={}
    model=mj.MjModel.from_xml_path(str(droid.ROBOT))
    data=mj.MjData(model)
    flange=model.body("flange").id
    arm=[model.joint(j).qposadr[0] for j in droid.JOINTS[:7]]
    n=source["frames"]
    with h5py.File(raw) as h, np.load(inputs/root.name/"trajectory.npz",allow_pickle=False) as r:
        for key,path in (("observation.joint_position","observation/robot_state/joint_positions"),
                         ("action_dict.joint_position","action/joint_position"),
                         ("observation.gripper_position","observation/robot_state/gripper_position"),
                         ("action_dict.gripper_position","action/gripper_position")):
            values=r[key]
            measured=h[path][:n].reshape(values.shape)
            if not np.array_equal(measured.astype(values.dtype),values):
                raise ValueError("Raw and extracted DROID controls are not aligned: "+key)
        if "action_dict.target_gripper_position" in r:
            values = r["action_dict.target_gripper_position"]
            raw = h["action/target_gripper_position"][:n].reshape(values.shape)
            if not np.array_equal(raw.astype(values.dtype), values):
                raise ValueError("Raw and extracted DROID gripper targets differ")
        for view,key in zip(droid.VIEWS,("ext1","ext2","wrist")):
            serial=metadata[key+"_cam_serial"]
            optics=intrinsics[metadata["uuid"]][serial]
            if any(optics["distCoeffs"]):
                raise ValueError("A rectified left-camera release is required")
            fx,cx,fy,cy=optics["cameraMatrix"]
            sx,sy=source["width"]/optics["width"],source["height"]/optics["height"]
            K=np.array([[fx*sx,0,cx*sx],[0,fy*sy,cy*sy],[0,0,1]])
            pose=h[f"observation/camera_extrinsics/{serial}_left"][:n]
            rot=Rotation.from_euler("xyz",pose[:,3:]).as_matrix()
            if key=="wrist":
                positions=[]
                rotations=[]
                for i,q in enumerate(r["observation.joint_position"]):
                    data.qpos[arm]=q
                    mj.mj_kinematics(model,data)
                    parent=data.xmat[flange].reshape(3,3)
                    positions.append(parent.T@(pose[i,:3]-data.xpos[flange]))
                    rotations.append(parent.T@rot[i]@CV_TO_USD)
                positions=np.asarray(positions)
                rotations=Rotation.from_matrix(rotations)
                pos=np.median(positions[::2],axis=0)
                orientation=rotations[::2].mean()
                error=np.linalg.norm(positions[1::2]-pos,axis=1)
                angle=np.degrees((orientation.inv()*rotations[1::2]).magnitude())
                p95,angle95=float(np.percentile(error,95)),float(np.percentile(angle,95))
                use=p95<.001 and angle95<.5
                report=dict(heldout_mount_p95_m=p95,heldout_mount_angle_p95_deg=angle95)
            else:
                if np.ptp(pose,axis=0).max()>1.e-6:
                    raise ValueError("Exterior camera moved during the recording")
                pos=pose[0,:3]
                orientation=Rotation.from_matrix(rot[0]@CV_TO_USD)
                heldout=set(old[view].get("heldout_frames",[]))
                errors={}
                for point in read(root/("pinch_"+view+".json"))["points"]:
                    i=point["frame"]
                    if i not in heldout:
                        continue
                    data.qpos[arm]=r["observation.joint_position"][i]
                    mj.mj_kinematics(model,data)
                    ray=(data.site("tcp").xpos-pos)@rot[i]
                    if ray[2]<=0:
                        raise ValueError("Measured pinch falls behind camera")
                    uv=np.array(point["uv"])*[source["width"],source["height"]]
                    error=np.linalg.norm((K@(ray/ray[2]))[:2]-uv)
                    errors[i]=float(error/np.hypot(source["width"],source["height"]))
                use=bool(heldout) and set(errors)==heldout and max(errors.values())<=.06
                report=dict(heldout_residuals_diagonals=errors)
            reports[view]=report|dict(serial=serial,selected=use)
            if use:
                fits[view]=dict(status="fit",source="recorded DROID camera extrinsics and rectified SVO intrinsics",
                                serial=serial,K=K.tolist(),pos=pos.tolist(),quat=orientation.as_quat(scalar_first=True).tolist(),
                                fovy=float(np.degrees(2*np.arctan(source["height"]/(2*K[1,1])))))
    return dict(episode_id=metadata["uuid"],input_fingerprint=digest(read(root/"input.json")),
                source_trajectory_sha256=source["trajectory_sha256"],raw_sources=provenance,
                baseline_sha256=digest(old),intrinsics_release=RELEASE,intrinsics_sha256=source_hash,
                recorded_intrinsics=intrinsics[metadata["uuid"]],checks=reports,cameras=fits)


def download(url, dest, algorithm, expected):
    if dest.is_file():
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream,algorithm).hexdigest()==expected:
                return
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as stream:
        tmp=Path(stream.name)
    try:
        checksum=hashlib.new(algorithm)
        with urlopen(url,timeout=60) as response,tmp.open("wb") as stream:
            while chunk:=response.read(1024*1024):
                stream.write(chunk)
                checksum.update(chunk)
        if checksum.hexdigest()!=expected:
            raise ValueError("DROID release download failed its checksum")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(root,inputs):
    folder=inputs/root.name
    source_path,=read(folder/"source.json")["episode_metadata/file_path"]
    if not source_path.startswith("gs://xembodiment_data/r2d2/r2d2-data-full/"):
        raise ValueError("Unknown DROID episode path")
    relative=source_path.split("r2d2-data-full/")[1]
    prefix="robotics/droid_raw/1.0.1/"+relative.rsplit("/",1)[0]+"/"
    raw=folder/"raw-calibration"
    raw.mkdir(exist_ok=True)
    if not (raw/"sources.json").is_file():
        query=urlencode(dict(prefix=prefix,fields="items(name,md5Hash),nextPageToken",maxResults=1000))
        with urlopen("https://storage.googleapis.com/storage/v1/b/gresearch/o?"+query,timeout=30) as response:
            listing=json.load(response)
        if listing.get("nextPageToken"):
            raise ValueError("Incomplete DROID episode listing")
        files={row["name"].removeprefix(prefix):row for row in listing.get("items",[])}
        metadata=[k for k in files if k.startswith("metadata_") and k.endswith(".json") and "/" not in k]
        if not metadata or "trajectory.h5" not in files:
            provider.save(raw/"lookup.json",dict(prefix=prefix,available=False))
            return
        meta,=metadata
        provenance={}
        for name in (meta,"trajectory.h5"):
            dest=raw/name
            url="https://storage.googleapis.com/gresearch/"+quote(files[name]["name"])
            download(url,dest,"md5",base64.b64decode(files[name]["md5Hash"]).hex())
            provenance[name]=dict(url=url,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        provider.save(raw/"sources.json",provenance)
    cache=inputs/".camera-release"
    cache.mkdir(exist_ok=True)
    table=cache/"intrinsics.json"
    with (cache/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        download(RELEASE.replace("/blob/","/resolve/")+"?download=true",table,"sha256",RELEASE_SHA256)
        episode=read(next(raw.glob("metadata_*.json")))["uuid"]
        records=read(table)
        if episode not in records:
            provider.save(raw/"lookup.json",dict(prefix=prefix,available=True,intrinsics_available=False))
            return
        optics={episode:records[episode]}
        del records
    provider.save(root/"hardware-cameras.json",calibrate(root,inputs,optics,RELEASE_SHA256))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("batch","inputs","intrinsics"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    data=args.intrinsics.read_bytes()
    release_sha=hashlib.sha256(data).hexdigest()
    if release_sha!=RELEASE_SHA256:
        raise ValueError("Intrinsics file differs from the pinned DROID release")
    table=json.loads(data)
    for source in sorted(args.inputs.glob("*/raw-calibration/trajectory.h5")):
        root=args.batch/source.parents[1].name
        record=calibrate(root,args.inputs,table,release_sha)
        provider.save(root/"hardware-cameras.json",record)
        print(root.name,{v:r["selected"] for v,r in record["checks"].items()},flush=True)
