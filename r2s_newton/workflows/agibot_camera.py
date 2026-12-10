"""Validate wrist and head camera mounts against the source robot and visible source pinches."""
import h5py
import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .agibot_gripper import driver_positions, initial_linkage
from .motion import JOINTS

LINKS = {"head":"head_link2", "left_wrist":"gripper_l_base_link", "right_wrist":"gripper_r_base_link"}
CAMERAS = {"head":"Head_Camera", "left_wrist":"Left_Camera", "right_wrist":"Right_Camera"}
OPTICAL_TO_USD = np.diag([1., -1., -1., 1.])


def housing_coverage(stage, link_path, cameras, intrinsic, dimensions):
    """Count image rays intercepted by the rigid wrist camera's own CAD and mounting bracket."""
    mount = stage.GetPrimAtPath(link_path)
    bracket = stage.GetPrimAtPath(link_path+"/camera_stand")
    if not bracket:
        return {}
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(mount)).T)
    triangles = []
    for prim in Usd.PrimRange(bracket,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        im = UsdGeom.Imageable(prim)
        if im.ComputeVisibility()=="invisible" or im.ComputePurpose() in ("guide","proxy"):
            continue
        mesh = UsdGeom.Mesh(prim)
        faces = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if np.any(faces!=3):
            raise ValueError(f"Expected triangulated wrist mounting CAD at {prim.GetPath()}")
        transform = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3,:3].T + transform[:3,3]
        triangles.append(points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)])
    if not triangles:
        return {}
    a,b,c = np.concatenate(triangles).transpose(1,0,2)
    e,f = b-a,c-a
    uv = np.array([[u,v,1.] for v in np.linspace(.02,.98,15) for u in np.linspace(.02,.98,25)])
    uv[:,:2] *= dimensions
    rays = uv @ np.linalg.inv(intrinsic).T
    result = {}
    for name,camera in cameras.items():
        origin = camera[:3,3] - a
        q = np.cross(origin,e)
        numerator = np.einsum("ij,ij->i",f,q)
        hits = 0
        for direction in rays @ camera[:3,:3].T:
            p = np.cross(direction,f)
            det = np.einsum("ij,ij->i",p,e)
            det[np.abs(det)<1e-14] = np.nan
            u = np.einsum("ij,ij->i",origin,p)/det
            v = (q @ direction)/det
            depth = numerator/det
            hits += int(np.any((depth>=.01)&(depth<.12)&(u>=0)&(v>=0)&(u+v<=1)))
        result[name] = dict(blocked_rays=hits,sampled_rays=len(rays))
    return result


def untested_wrist_mount(mounts):
    return any(view.endswith("_wrist") and item["selected"]=="recorded mount" and "housing_coverage" not in item
               for view,item in mounts.items())


def mount_from_poses(parents, optical):
    """Estimate one rigid mount, validating on interleaved source poses excluded from its fit."""
    relative = np.linalg.inv(parents) @ optical
    train, heldout = relative[::2], relative[1::2]
    orientation = Rotation.from_matrix(train[:,:3,:3]).mean()
    mount = np.eye(4)
    mount[:3,:3] = orientation.as_matrix()
    mount[:3,3] = np.median(train[:,:3,3],axis=0)
    xyz = np.linalg.norm(heldout[:,:3,3]-mount[:3,3],axis=1)
    angles = np.degrees((orientation.inv()*Rotation.from_matrix(heldout[:,:3,:3])).magnitude())
    return mount, dict(heldout_poses=len(heldout),
                       translation_p95_m=float(np.percentile(xyz,95)), angle_p95_degrees=float(np.percentile(angles,95)))


def project_error(camera, K, xyz, point, dimensions):
    optical = camera[:3,:3].T @ (xyz-camera[:3,3])
    if optical[2] <= .01:
        return None
    pixel = K @ optical
    return float(np.linalg.norm(pixel[:2]/pixel[2]-point*dimensions)/np.linalg.norm(dimensions))


def visual_fit(samples):
    """Select only when training and held-out source frames independently favor the recorded mount."""
    frames = sorted({row["frame"] for row in samples})
    metrics = {}
    for label,indices in (("train",set(frames[::2])),("heldout",set(frames[1::2]))):
        rows = [r for r in samples if r["frame"] in indices]
        # An out-of-frame source pad counts against that candidate.
        errors = np.array([[v if v is not None else 1. for v in (r["vendor"],r["recorded"])] for r in rows])
        if not len(rows):
            return False, metrics
        vendor,recorded = np.median(errors,axis=0)
        q90 = np.percentile(errors,90,axis=0)
        metrics[label] = dict(frames=len(indices),points=len(rows),vendor_median=float(vendor),
                              recorded_median=float(recorded),vendor_p90=float(q90[0]),recorded_p90=float(q90[1]))
    passed = all(v["frames"]>=2 and v["recorded_median"]+.0075 <= v["vendor_median"]
                 and v["recorded_p90"]<=min(.06,v["vendor_p90"]) for v in metrics.values())
    return passed, metrics


def select_mounts(model, source, checks, stage, robot_path):
    """Use time-matched source FK and original mount data. Confirm each candidate against real images."""
    directory = source["videos"]["head"].parent
    with h5py.File(directory/"aux_state.h5") as stream:
        stamps = stream["timestamp"][:]
        openings = driver_positions(stream["state/effector/position"][:])
    anchors = {}
    for row in checks:
        for obs in row["observations"]:
            if obs.get("pinch_side") and obs.get("pinch") is not None:
                key = row["frame"],obs["view"],obs["pinch_side"]
                anchors.setdefault(key,[]).append(obs["pinch"])
    annotated = sorted({key[0] for key in anchors})
    fit_frames = np.unique(np.linspace(0,len(stamps)-1,min(161,len(stamps))).astype(int))
    indices = sorted(set(fit_frames)|set(annotated))
    rows = {f:i for i,f in enumerate(indices)}
    addresses = [model.joint(j).qposadr[0] for j in JOINTS]
    data = mj.MjData(model)
    parent = {k:[] for k in LINKS}
    pinches = {}
    for frame in indices:
        q = source["motion"]["targets"][frame].copy()
        q[-2:] = openings[frame]
        data.qpos[addresses] = q
        if frame in annotated:
            for item in initial_linkage(model,openings[frame]).values():
                for name,value in item["passive_initial"].items():
                    data.qpos[model.joint(name).qposadr[0]] = value
        mj.mj_kinematics(model,data)
        for view,link in LINKS.items():
            pos = np.eye(4)
            body = model.body(link).id
            pos[:3,:3] = data.xmat[body].reshape(3,3)
            pos[:3,3] = data.xpos[body]
            parent[view].append(pos)
        if frame in annotated:
            for side in ("left","right"):
                pads = [model.body(f"gripper_{side[0]}_{tag}_link5").id for tag in ("inner","outer")]
                pinches[frame,side] = data.xpos[pads].mean(axis=0)
    cache = UsdGeom.XformCache()
    dimensions = np.array([source["width"],source["height"]])
    report = {}
    for view,link in LINKS.items():
        cam = stage.GetPrimAtPath(f"{robot_path}/{link}/{CAMERAS[view]}")
        vendor = np.asarray(cache.ComputeRelativeTransform(cam,cam.GetParent())[0]).T @ OPTICAL_TO_USD
        with np.load(directory/(view+".calibration.npz"),allow_pickle=False) as packet:
            clock_matches = np.array_equal(stamps,packet["source_hardware_timestamp_ns"])
            poses = np.asarray(parent[view])
            mount,metric = mount_from_poses(poses[[rows[f] for f in fit_frames]],packet["source_raw_extrinsic"][fit_frames])
            K = packet["virtual_pinhole_K"]
        marks = []
        for (frame,name,hand),points in sorted(anchors.items()):
            if name != view:
                continue
            point = np.median(points,axis=0)
            errors = {label:project_error(poses[rows[frame]]@candidate,K,pinches[frame,hand],point,dimensions)
                      for label,candidate in (("vendor",vendor),("recorded",mount))}
            marks.append(dict(frame=frame,hand=hand,**errors))
        visual,split = visual_fit(marks)
        passed = clock_matches and metric["translation_p95_m"]<=.01 and metric["angle_p95_degrees"]<=2 and visual
        coverage = {}
        if passed and view.endswith("_wrist"):
            coverage = housing_coverage(stage,robot_path+"/"+link,{"recorded":mount,"vendor":vendor},K,dimensions)
            if coverage:
                native = coverage["vendor"]["blocked_rays"]
                recorded = coverage["recorded"]["blocked_rays"]
                # A calibrated optical pose inside the unmodified robot CAD cannot see the observed jaws.
                if recorded > coverage["recorded"]["sampled_rays"]/2 and native < recorded:
                    passed = False
        selected = (mount if passed else vendor)@OPTICAL_TO_USD
        report[view] = dict(selected="recorded mount" if passed else "vendor mount",
                            selected_link_from_usd_camera=selected.tolist(), hardware_rows_aligned=clock_matches,
                            kinematic_validation=metric, source_pinch_errors_diagonals=split, source_observations=marks,
                            housing_coverage=coverage)
    return report

def validated_source_poses(source, checks, mounts):
    """Reconstruct source camera poses only for views supported by frozen real pinch observations."""
    from .native_batch import REAL, ROBOT
    valid = {}
    for view,item in mounts.items():
        prefix = {"recorded mount": "recorded", "source-fitted mount": "refined"}.get(item["selected"], "vendor")
        subsets = item["source_pinch_errors_diagonals"]
        if (item["hardware_rows_aligned"] and set(subsets)=={"train","heldout"}
                and all(part["frames"]>=2 and part[prefix+"_p90"]<=.06 for part in subsets.values())):
            valid[view] = np.asarray(item["selected_link_from_usd_camera"])@OPTICAL_TO_USD
    frames = sorted({row["frame"] for row in checks})
    poses = {view:{} for view in valid}
    if valid:
        model = mj.MjModel.from_xml_path(str(REAL/ROBOT))
        data = mj.MjData(model)
        addresses = [model.joint(j).qposadr[0] for j in JOINTS]
        for frame in frames:
            data.qpos[addresses] = source["motion"]["targets"][frame]
            mj.mj_kinematics(model,data)
            for view,relative in valid.items():
                body = model.body(LINKS[view]).id
                parent = np.eye(4)
                parent[:3,:3] = data.xmat[body].reshape(3,3)
                parent[:3,3] = data.xpos[body]
                poses[view][frame] = parent@relative
    return poses
