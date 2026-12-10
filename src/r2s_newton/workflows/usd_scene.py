"""Build the USD task and its control/camera recordings from a metered scene."""
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest, write_json
from . import droid
from .motion import JOINTS
from .physics_modeling import kind
from .usd_assets import missing_opacity_bindings, set_hinge_world_frame, set_pose, write_asset

PANDA = Path(os.environ.get("R2S_PANDA_USD", "assets/robots/panda/franka.usd")).expanduser()
G1 = Path(os.environ.get("R2S_G1_USD", "assets/robots/g1/robot.usda")).expanduser()
ARM = [f"panda_joint{i}" for i in range(1,8)]
FINGERS = [f"panda_finger_joint{i}" for i in (1,2)]


def local_robot(folder, family, wrist_fit=None):
    if family != "droid":
        asset = {"egodex": PANDA, "agibot": G1}[family].resolve(strict=True)
        dest = folder / "robots" / asset.parent.name
        shutil.copytree(asset.parent, dest)
        if family == "agibot":
            # The vendor root and configuration layers reference the SDK shader by basename.
            shader = PANDA.resolve().parent / "Materials" / "OmniPBR.mdl"
            for parent in (dest, dest / "configuration"):
                shutil.copyfile(shader, parent / shader.name)
        return (dest / asset.name).relative_to(folder).as_posix()
    from .droid_usd import write_robot
    dest = folder / "robots/franka_robotiq.usdc"
    dest.parent.mkdir()
    write_robot(dest,wrist_fit)
    return dest.relative_to(folder).as_posix()


def matrix(xyz, quat):
    result=np.eye(4)
    result[:3,:3]=Rotation.from_quat(quat).as_matrix()
    result[:3,3]=xyz
    return result


def camera(stage, path, K, width, height, transform=None):
    cam=UsdGeom.Camera.Define(stage,path)
    fx, fy, cx, cy = map(float,(K[0,0], K[1,1], K[0,2], K[1,2]))
    focal=18.
    cam.CreateProjectionAttr("perspective")
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(width*focal/fx)
    cam.CreateVerticalApertureAttr(height*focal/fy)
    cam.CreateHorizontalApertureOffsetAttr((width/2-cx)*focal/fx)
    cam.CreateVerticalApertureOffsetAttr((cy-height/2)*focal/fy)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
    if transform is not None:
        cam.ClearXformOpOrder()
        cam.AddTransformOp(opSuffix="source").Set(Gf.Matrix4d(transform.T.tolist()))
    # Render small source clips into the comparison panel's native width.
    # The authored aperture above preserves calibration and field of view.
    output_width=min(2*width,640)
    output_height=2*round(output_width*height/width/2)
    return [path,output_width,output_height]


def set_servo_gains(root, spec, gains):
    """Set USD angular gains per degree and Newton tensor gains per radian."""
    joints = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}
    spec["stiffnesses"], spec["dampings"], spec["max_forces"] = map(list, zip(*gains))
    for name, (kp, kd, limit) in zip(spec["dofs"], gains, strict=True):
        prim = joints[name]
        rotary = prim.IsA(UsdPhysics.RevoluteJoint)
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular" if rotary else "linear")
        factor = np.pi/180 if rotary else 1.
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(kp * factor)
        drive.CreateDampingAttr(kd * factor)
        drive.CreateMaxForceAttr(limit)


def agibot_gains(name):
    if name == "idx01_body_joint1":
        return 10000., 400., 1500.
    if "_gripper_" in name:
        return 2., .04, .6
    return 500., 30., 50. if "_head_" in name else 85.


def calibrated_lighting(root):
    calibration=root/"lighting-calibration.json"
    if not calibration.is_file():
        return None
    record=json.loads(calibration.read_text())
    if record["source_fingerprint"]!=digest(json.loads((root/"input.json").read_text())):
        return None
    if not np.isfinite(record["exposure_ev"]):
        raise ValueError("Invalid calibrated USD light exposure")
    return record


def assemble(folder, root, source, assets, controls, cameras, *, kinematic_model=None, particle_setup=None):
    from .physics_candidates import task_particle_assets
    if particle_setup is None and task_particle_assets(root, assets):
        raise ValueError("A rigid Newton scene cannot replay particle geometry")
    folder.mkdir(parents=True)
    stage=Usd.Stage.CreateNew(str(folder/"scene.usda"))
    world=UsdGeom.Xform.Define(stage,"/World").GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.SetStageMetersPerUnit(stage,1)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage,1)
    UsdPhysics.Scene.Define(stage,"/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    ambient=UsdLux.DomeLight.Define(stage,"/World/Ambient")
    ambient.CreateIntensityAttr(500)
    sun=UsdLux.DistantLight.Define(stage,"/World/Light")
    sun.CreateIntensityAttr(1500)
    lighting=calibrated_lighting(root)
    if lighting:
        for light in (ambient,sun):
            light.CreateExposureAttr().Set(lighting["exposure_ev"])
        write_json(folder/"lighting-calibration.json",lighting)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(25,-35,15))
    (folder/"assets").mkdir()
    write_json(folder/"asset-specs.json",assets)
    objects={}
    fit = ((particle_setup or {}).get("cloth_discretization") or {}).get("source_fit")
    for a in assets.values():
        if particle_setup and a["id"] in particle_setup["selected"]:
            continue
        physical_parts = particle_setup.get("collision_parts",{}).get(a["id"],[]) if particle_setup else None
        write_asset(folder/"assets",a,collision_parts=physical_parts)
        from .egodex_wearable import asset_path,attachment
        path=asset_path(a)
        binding=attachment(a)
        obj=UsdGeom.Xform.Define(stage,path).GetPrim()
        obj.GetReferences().AddReference("./assets/"+a["id"]+".usda")
        if binding:
            set_pose(obj,binding["local_xyz_m"],binding["local_rotation_rad"])
        else:
            set_pose(obj,a["position_m"],a["rotation_rad"])
        representation = kind(a)
        if representation == "hinge":
            set_hinge_world_frame(stage, path, a)
            objects[a["id"]] = path + "/Moving"
        elif a["dynamic"] and representation == "rigid":
            objects[a["id"]] = path
        elif fit and a["id"]==fit["support_asset"]:
            # The support pose is fixed but is still part of the scene trace.
            UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim()).CreateKinematicEnabledAttr(True)
            objects[a["id"]] = path
    if not objects:
        supports = (particle_setup or {}).get("supports", {})
        cloth_supports = {supports[name] for name in supports if kind(assets[name]) == "deformable"}
        from .egodex_wearable import asset_path
        for name in sorted(cloth_supports):
            support_path = asset_path(assets[name])
            prim = stage.GetPrimAtPath(support_path)
            if assets[name]["dynamic"] or not prim:
                raise ValueError(f"Cloth replay needs a fixed support for {name}")
            # Use the actual support as a fixed pose reference for the cloth trace.
            UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
            objects[name] = support_path
        if not objects:
            raise ValueError("The source task requires a dynamic manipulation target")
    from .usd_visual_assets import apply_visual_assets
    apply_visual_assets(folder, root, assets)
    family=source["family"]
    from .droid_camera_release import bound_cameras
    recorded=bound_cameras(root) if family=="droid" else {}
    from .usd_surface_print import add_recorded_print
    add_recorded_print(folder, root, assets)
    wrist_housing=recorded["cameras"]["wrist_left"] if recorded.get("wrist_housing") else None
    rel=local_robot(folder,family,wrist_housing)
    robots=[]
    commands=[]
    def add_robot(path,names,values,pos,yaw,passive=False):
        prim=UsdGeom.Xform.Define(stage,path).GetPrim()
        prim.GetReferences().AddReference("./"+rel)
        xform=UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="mount").Set(Gf.Matrix4d(matrix(pos,Rotation.from_euler("z",yaw).as_quat()).T.tolist()))
        spec=dict(path=path,dofs=names,initial=values[0].tolist(),passive_linkage=passive)
        robots.append(spec)
        commands.append(values)
    width,height=source["width"],source["height"]
    views={}
    filters={}
    evidence=dict(record_all_bodies=True)
    if family=="egodex":
        for i,(side,sign) in enumerate([("Left",1),("Right",-1)]):
            path=f"/World/{side}Franka"
            values=np.c_[controls[:,i*7:i*7+7],controls[:,14+i],controls[:,14+i]]
            position,yaw=[0,sign*.34,.50],-sign*.22
            if kinematic_model is not None:
                base=kinematic_model.body(side.lower()+"_link0")
                position=base.pos.tolist()
                roll,pitch,yaw=Rotation.from_quat(base.quat,scalar_first=True).as_euler("xyz")
                if not np.allclose([roll,pitch],0,atol=1.e-8):
                    raise ValueError("Expected an upright Franka base in the retargeting model")
            add_robot(path,ARM+FINGERS,values,position,yaw)
            gains = [(1400.,85.,force) for force in [87.]*4+[12.]*3] + [(5000.,100.,30.)]*2
            set_servo_gains(stage.GetPrimAtPath(path), robots[-1], gains)
            filters[side.lower()]=[path+"/panda_leftfinger",path+"/panda_rightfinger"]
        K=source["motion"]["intrinsic"]
        if K.ndim==3: K=K[0]
        views["ego"]=camera(stage,"/World/EgoCamera",K,width,height,cameras[0])
        np.savez_compressed(folder/"camera.npz",ego=cameras)
        evidence["camera_trajectory"]="camera.npz"
    elif family=="agibot":
        path="/World/G1"
        add_robot(path,JOINTS,controls,[0,0,0],0,True)
        set_servo_gains(stage.GetPrimAtPath(path),robots[-1],[agibot_gains(j) for j in JOINTS])
        calibration=json.loads((source["videos"]["head"].parent/"pinhole_preparation.json").read_text())
        from .agibot_camera import CAMERAS, LINKS, select_mounts
        mounts=select_mounts(kinematic_model,source,json.loads((root/"source_checks.json").read_text())["checks"],stage,path)
        from .agibot_landmarks import held_assembly, register_head
        register_head(mounts, held_assembly(root))
        write_json(folder/"camera-mounts.json",mounts)
        for item in calibration["cameras"]:
            name=item["name"]
            camera_path=f"{path}/{LINKS[name]}/{CAMERAS[name]}"
            transform=(np.asarray(mounts[name]["selected_link_from_usd_camera"])
                       if mounts[name]["selected"]!="vendor mount" else None)
            views[name]=camera(stage,camera_path,np.asarray(item["virtual_pinhole_K"]),width,height,transform)
        for side,tag in [("left","l"),("right","r")]:
            filters[side]=[path+f"/gripper_{tag}_{part}_link5" for part in ("inner","outer")]
    else:
        path="/World/Franka"
        add_robot(path,ARM+["finger_joint"],controls,[0,0,0],0,True)
        from .droid_gripper import joint_mechanics
        robots[-1]["joint_mechanics"]=joint_mechanics()
        from .droid_opening import drive_spec
        opening=drive_spec(root)
        if opening:
            robots[-1]["opening_drive"]=opening
        gains = [(1400.,85.,87.)]*4 + [(700.,32.,12.)]*2 + [(500.,24.,12.),(80.,1.,8.)]
        set_servo_gains(stage.GetPrimAtPath(path), robots[-1], gains)
        robots[-1]["gravity_compensation_dofs"] = ARM.copy()
        record=recorded
        fits=record["cameras"]
        if "episode_id" in record:
            write_json(folder/"source-camera-calibration.json",record)
        if "wrist_left" in fits:
            wrist_fit=record["checks"]["wrist_left"] | {"selected":"recorded wrist mount"}
        else:
            wrist_fit=droid.wrist_mount(root,source,json.loads((root/"source_checks.json").read_text())["checks"])
        write_json(folder/"wrist-calibration.json",wrist_fit)
        robot_xml=ET.parse(droid.ROBOT)
        for model_cam,view in zip(("23404442","29838012","19824535"),droid.VIEWS):
            template=robot_xml.find(f".//camera[@name='{model_cam}']")
            fit=fits.get(view,{})
            pos=fit.get("pos",np.fromstring(template.get("pos"),sep=" "))
            quat=np.asarray(fit.get("quat",np.fromstring(template.get("quat"),sep=" ")))
            if view=="wrist_left" and wrist_fit["selected"]=="measured lateral offset":
                dx,dy=wrist_fit["candidate_xy_camera_cv_m"]
                pos = pos + Rotation.from_quat(quat[[1,2,3,0]]).apply([dx,-dy,0.])
            fovy=fit.get("fovy",float(template.get("fovy")))
            focal=height/(2*np.tan(np.radians(fovy)/2))
            K=np.asarray(fit.get("K",[[focal,0,width/2],[0,focal,height/2],[0,0,1]]))
            parent=path+"/panda_link8" if view=="wrist_left" else "/World"
            views[view]=camera(stage,parent+"/"+view,K,width,height,matrix(pos,quat[[1,2,3,0]]))
        filters["right"]=[path+"/Gripper/Robotiq_2F_85/"+s+"_inner_finger" for s in ("left","right")]
    for side,fingers in filters.items():
        for finger in fingers:
            if not stage.GetPrimAtPath(finger).HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f"Missing finger body {finger}")
    evidence.update(contact_sensors=list(objects.values()),contact_filters=sum(filters.values(),[]))
    if particle_setup is not None:
        from .scene_particle_setup import configure
        configure(folder,root,assets,particle_setup["selected"],particle_setup["supports"],
                  particle_setup.get("subdivisions"),particle_setup.get("fluid_discretization"),
                  particle_setup.get("pinch_constraint",False),particle_setup.get("pinch_radius_scale",1.),
                  particle_setup.get("cloth_discretization"))
        evidence["particle_scene"] = "particle-scene.json"
        evidence["binding_files"] = ["particle-scene.json"]
    write_json(folder/"contact_roles.json",dict(objects=objects,fingers=filters))
    fps=int(source["fps"])
    if fps!=source["fps"]: raise ValueError("Unsupported non-integer source clock")
    hz=240
    stride=hz//fps
    controls=np.column_stack(commands)
    # First source row is the initial state. Subsequent samples drive each next frame.
    np.savez_compressed(folder/"controls.npz",controls=controls[1:])
    render_settings = {"render_rt_subframes":8} if fit else {}
    write_json(folder/"task_spec.json",dict(preset="grasp",nconmax=8192 if family=="agibot" else 4096,physics_hz=hz,render_fps=fps,render_initial=True,
        control_stride=stride,steps=(len(controls)-1)*stride,controls="controls.npz",cameras=views,
        robots=robots,objects=objects,evidence=evidence,**render_settings))
    (folder/"run.py").write_text('import json, os\nfrom pathlib import Path\nimport numpy as np\n'
        'with np.load(Path(__file__).with_name("controls.npz"), allow_pickle=False) as f:\n'
        '    (Path(os.environ["R2S_OUTPUT_DIR"])/"controls.json").write_text(json.dumps(f["controls"].tolist()))\n')
    stage.GetRootLayer().Save()
    missing = missing_opacity_bindings(folder, assets)
    if missing:
        raise ValueError(f"Composed USD lost source opacity on {missing}")
