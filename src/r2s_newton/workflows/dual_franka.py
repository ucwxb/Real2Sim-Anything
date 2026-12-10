"""Retarget the two measured EgoDex pinch frames to independent Franka Panda arms and hands."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import make_body

PANDA = Path(os.environ.get("R2S_PANDA_MJCF", "assets/robots/panda/panda.xml")).expanduser()
SIDES = ("left", "right")
ARMS = [[f"{s}_joint{i}" for i in range(1, 8)] for s in SIDES]
JOINTS = [*ARMS[0], *ARMS[1], "left_finger_joint1", "right_finger_joint1"]
HOME = [0, -0.45, 0, -2.1, 0, 1.65, 0.7854]
ROBOT_NAME = "Two Franka Panda arms, each with a native Panda Hand"


def _copy_meshes(root, src, dest):
    path = Path(root.find("compiler").get("meshdir", ""))
    for mesh in root.findall("asset/mesh"):
        rel = path / mesh.attrib["file"]
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        # Robot meshes are immutable. Every file remains present when the bundle is copied.
        try:
            os.link(src / rel, target)
        except OSError:
            shutil.copyfile(src / rel, target)


def prepare(folder):
    output = folder / "dual-franka"
    if (output / "scene.xml").is_file():
        return output / "scene.xml"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp) / "robot"
        dest.mkdir()
        tree = ET.parse(PANDA)
        root = tree.getroot()
        root.set("model", "egodex_dual_franka")
        root.remove(root.find("keyframe"))
        world = root.find("worldbody")
        original_arm = world.find("body")
        world.remove(original_arm)
        sections = ("actuator", "contact", "equality", "tendon")
        items = {section:list(root.find(section)) for section in sections}
        for section in sections:
            for item in items[section]:
                root.find(section).remove(item)
        def namespaced(template,side):
            item = deepcopy(template)
            for node in item.iter():
                for key in ("name","joint","joint1","joint2","body1","body2","tendon"):
                    if key in node.attrib:
                        node.set(key, f"{side}_{node.attrib[key]}")
            return item
        for side, sign in zip(SIDES,(1,-1)):
            arm = namespaced(original_arm,side)
            arm.set("pos", f"0 {sign*.34} 0.50")
            arm.set("euler", f"0 0 {-sign*.22}")
            hand = arm.find(f".//body[@name='{side}_hand']")
            ET.SubElement(hand,"site",name=f"{side}_pinch",pos="0 0 0.1029",size=".002",rgba="0 0 0 0")
            world.append(arm)
            for section in sections:
                for template in items[section]:
                    child = namespaced(template,side)
                    if section=="actuator":
                        joint=child.get("joint",f"{side}_finger_joint1")
                        child.set("name",joint+"__source_pd")
                    root.find(section).append(child)
        ET.SubElement(world,"camera",name="ego",pos="0 0 1",fovy="65")
        _copy_meshes(root,PANDA.parent,dest)
        shutil.copyfile(PANDA.parent/"LICENSE",dest/"PANDA-LICENSE")
        tree.write(dest/"scene.xml",encoding="utf-8",xml_declaration=True)
        model=mj.MjModel.from_xml_path(str(dest/"scene.xml"))
        if model.nu!=16 or model.njnt!=18:
            raise ValueError("Dual Panda assembly must contain two seven-axis arms and two two-finger hands")
        dest.rename(output)
    return output/"scene.xml"


def build(robot,assets,out):
    out.mkdir(parents=True)
    tree=ET.parse(robot)
    root=tree.getroot()
    _copy_meshes(root,robot.parent,out)
    shutil.copyfile(robot.parent/"PANDA-LICENSE",out/"PANDA-LICENSE")
    if not any(a["dynamic"] for a in assets):
        raise ValueError("EgoDex task requires a movable target")
    for asset in assets:
        root.find("worldbody").append(make_body(asset))
    tree.write(out/"scene.xml",encoding="utf-8",xml_declaration=True)


def source_registration(motion, offset):
    forward=motion["camera"][0,:3,2]
    rot=Rotation.from_euler("z",-np.arctan2(forward[1],forward[0])).as_matrix()
    center=(motion["left"][0,:3,3]+motion["right"][0,:3,3])/2
    return rot, np.array([.47,0,.88])+offset-rot@center


def _solve(model,source,offset,scale,swap_fingers,home=HOME,approach_degrees=0, *, reference_motion=None):
    motion=source["motion"]
    rot,translation=source_registration(motion,offset)
    q=np.zeros((source["frames"],len(JOINTS)))
    report=dict(embodiment=ROBOT_NAME,jaw_scale=scale,registration_R=rot.tolist(),registration_t_m=translation.tolist(),
                registration="estimated mounting positions and source-camera heading")
    approach=Rotation.from_euler("y",approach_degrees,degrees=True).as_matrix()
    for k,side in enumerate(SIDES):
        sites=model.site(side+"_pinch").id
        data=mj.MjData(model)
        joints=[model.joint(j) for j in ARMS[k]]
        adr=[j.qposadr[0] for j in joints]
        dof=[j.dofadr[0] for j in joints]
        lo,hi=np.array([j.range for j in joints]).T
        data.qpos[adr]=home
        jp,jr=np.zeros((3,model.nv)),np.zeros((3,model.nv))
        errors=[]
        angles=[]
        closure_errors=[]
        wrist_errors=[]
        for i,pose in enumerate(motion[side]):
            goal=rot@pose[:3,3]+translation
            measured=rot@pose[:3,:3]
            desired=measured@approach
            if swap_fingers:
                measured=measured@np.diag([-1.,-1.,1.])
                desired=desired@np.diag([-1.,-1.,1.])
            for _ in range(90 if i==0 else 15):
                mj.mj_kinematics(model,data)
                mj.mj_comPos(model,data)
                delta=goal-data.site_xpos[sites]
                angle=Rotation.from_matrix(desired@data.site_xmat[sites].reshape(3,3).T).as_rotvec()
                if np.linalg.norm(delta)<.0015 and np.linalg.norm(angle)<.045:
                    break
                mj.mj_jacSite(model,data,jp,jr,sites)
                jac=np.vstack([jp[:,dof],.09*jr[:,dof]])
                step=jac.T@np.linalg.solve(jac@jac.T+.00025*np.eye(6),np.r_[delta,.09*angle])
                data.qpos[adr]=np.clip(data.qpos[adr]+np.clip(step,-.15,.15),lo,hi)
            mj.mj_kinematics(model,data)
            errors.append(np.linalg.norm(goal-data.site_xpos[sites]))
            actual=data.site_xmat[sites].reshape(3,3)
            angles.append(Rotation.from_matrix(desired@actual.T).magnitude())
            closure_errors.append(np.arccos(np.clip(abs(measured[:,1]@actual[:,1]),0.,1.)))
            source_wrist=measured
            if reference_motion is not None:
                source_wrist=rot@reference_motion[side][i,:3,:3]
                if swap_fingers:
                    source_wrist=source_wrist@np.diag([-1.,-1.,1.])
            wrist_errors.append(Rotation.from_matrix(source_wrist@actual.T).magnitude())
            q[i,7*k:7*k+7]=data.qpos[adr]
        widths=np.asarray(motion[side+"_width"]).reshape(-1)*scale
        q[:,14+k]=np.clip(widths/2,0,.04)
        report[side]=dict(median_ik_error_m=float(np.median(errors)),max_ik_error_m=float(max(errors)),
                          p95_ik_error_m=float(np.percentile(errors,95)),
                          rms_ik_error_m=float(np.sqrt(np.mean(np.square(errors)))),
                          rms_orientation_error_rad=float(np.sqrt(np.mean(np.square(angles)))),
                          peak_joint_speed_rad_s=float(abs(np.diff(q[:,7*k:7*k+7],axis=0)).max(initial=0)*source["fps"]),
                          jaw_roll_degrees=180 if swap_fingers else 0, approach_adjustment_degrees=approach_degrees,
                          elbow_seed_rad=list(home),
                          rms_source_orientation_error_rad=float(np.sqrt(np.mean(np.square(wrist_errors)))),
                          rms_source_closure_axis_error_rad=float(np.sqrt(np.mean(np.square(closure_errors)))),
                          aperture_limit_m=.08,saturated_aperture_frames=int((widths>.08).sum()))
    cameras=motion["camera"].copy()
    cameras[:,:3,:3]=rot@cameras[:,:3,:3]@np.diag([1,-1,-1])
    cameras[:,:3,3]=cameras[:,:3,3]@rot.T+translation
    return q,report,cameras

def clearance_model(robot, assets):
    """Compose native robot collision meshes with the current candidate's fixed scene geometry for IK."""
    tree = ET.parse(robot)
    compiler = tree.find("compiler")
    compiler.set("meshdir", str((robot.parent/compiler.get("meshdir","")).resolve()))
    for asset in assets.values():
        if not asset["dynamic"]:
            from .egodex_wearable import attachment
            binding=attachment(asset)
            parent=tree.find("worldbody")
            if binding:
                asset=asset|{"position_m":binding["local_xyz_m"],"rotation_rad":binding["local_rotation_rad"]}
                parent=parent.find(f".//body[@name='{binding['side']}_hand']")
                if parent is None:
                    raise ValueError("Missing Panda wrist for attached asset")
            parent.append(make_body(asset))
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))


def pose_collisions(model, controls):
    """Measure both Panda collision meshes at every requested source-frame posture."""
    data = mj.MjData(model)
    active = [model.joint(name).qposadr[0] for name in JOINTS]
    passive = [model.joint(side+"_finger_joint2").qposadr[0] for side in SIDES]
    bodies = [model.body(body).name for body in model.geom_bodyid]
    sides = [name.partition("_")[0] for name in bodies]
    for i,body in enumerate(model.geom_bodyid):
        if sides[i]=="asset":
            parent=model.body_parentid[body]
            side=model.body(parent).name.partition("_")[0]
            if side in SIDES:
                sides[i]=side
    categories = ("interarm", "fixed_scene")
    depths = {group:[] for group in categories}
    worst = {group:{} for group in categories}
    for frame, row in enumerate(controls):
        data.qpos[active] = row
        data.qpos[passive] = row[-2:]
        mj.mj_kinematics(model, data)
        mj.mj_collision(model, data)
        depth = dict.fromkeys(categories,0.)
        for contact in data.contact:
            a, b = contact.geom
            pair = {sides[a], sides[b]}
            if pair == {"left","right"}:
                group = "interarm"
            elif "asset" in pair and pair.intersection(SIDES):
                # Pinch pads can legitimately touch a support. Score the arm and hand housing.
                if "finger" in bodies[a] or "finger" in bodies[b]:
                    continue
                group = "fixed_scene"
            else:
                continue
            value = float(-contact.dist)
            if value > depth[group]:
                depth[group] = value
                if value > worst[group].get("depth_m",0.):
                    worst[group] = dict(depth_m=value, frame=frame,bodies=[bodies[a],bodies[b]])
        for group in categories:
            depths[group].append(depth[group])
    return {group:dict(peak_m=max(values), rms_m=float(np.sqrt(np.mean(np.square(values)))),
                       overlapping_frames=sum(d>0 for d in values), frames=len(values), worst=worst[group])
            for group,values in depths.items()}


def targets(model,source,offset,scale):
    """Select continuous whole-recording arm paths using pinch accuracy and paired geometry."""
    solutions = [_solve(model,source,offset,scale,flip) for flip in (False,True)]
    paths, reports, cameras = zip(*solutions)
    paths, reports = list(paths), list(reports)

    def residual(fit):
        return float(np.hypot(fit["rms_ik_error_m"], .04*fit["rms_orientation_error_rad"]))

    def combine(left, right):
        q = paths[left].copy()
        q[:,7:14] = paths[right][:,7:14]
        return q

    original = tuple(min(range(2), key=lambda i: residual(reports[i][side])) for side in SIDES)
    best = original
    q = combine(*best)
    baseline = chosen = pose_collisions(model, q)
    if any(channel["peak_m"] > .002 for channel in baseline.values()):
        # Two opposite elbow seeds explore the redundant Panda joint while retaining the measured TCP.
        for sign in (1,-1):
            seed = [sign*1.15,.45,-sign*1.25,-2.2,0,2,.7854]
            for flip in (False,True):
                path, fit, _ = _solve(model,source,offset,scale,flip,seed)
                paths.append(path)
                reports.append(fit)
        # The human wrist can approach the same pinch from a direction a Panda housing cannot occupy.
        # Rotation about local Y preserves the measured line between the two fingertips and their midpoint.
        for angle in (25,-25):
            for flip in (False,True):
                path, fit, _ = _solve(model,source,offset,scale,flip,approach_degrees=angle)
                paths.append(path)
                reports.append(fit)
        options = []
        for k,side in enumerate(SIDES):
            reference = reports[original[k]][side]
            options.append([i for i,fit in enumerate(reports)
                            if residual(fit[side]) <= residual(reference)+.002
                            and fit[side]["p95_ik_error_m"] <= reference["p95_ik_error_m"]+.005
                            and fit[side]["rms_orientation_error_rad"] <= reference["rms_orientation_error_rad"]+.05
                            and fit[side]["rms_source_closure_axis_error_rad"] <= reference["rms_source_closure_axis_error_rad"]+.035])
        def rank(metrics, pair):
            # Include both sustained contact and isolated deep overlap, plus source tracking residual.
            return (sum(v["peak_m"]+v["rms_m"] for v in metrics.values())
                    +sum(residual(reports[i][side])+.04*np.deg2rad(abs(reports[i][side]["approach_adjustment_degrees"]))
                         for i,side in zip(pair,SIDES)))
        for left in options[0]:
            for right in options[1]:
                if (left,right)==original:
                    continue
                trial = combine(left,right)
                metrics = pose_collisions(model,trial)
                if (all(metrics[g][key] <= baseline[g][key]+.001 for g in baseline for key in ("peak_m","rms_m"))
                        and rank(metrics,(left,right)) < rank(chosen,best)):
                    best,chosen,q = (left,right),metrics,trial
    report = dict(reports[0])
    for k,side in enumerate(SIDES):
        report[side] = dict(reports[best[k]][side],
                            branch_residual_m={str(i*180):residual(reports[i][side]) for i in range(2)})
    report["pose_collisions"] = dict(reference=baseline, selected=chosen, max_approach_adjustment_degrees=25,
                                    fixed_scene_geometry=any(model.body(i).name.startswith("asset_") for i in range(model.nbody)))
    return q,report,cameras[0]
