"""Author the calibrated DROID arm and gripper in metric OpenUSD from their source model."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from .droid import ROBOT


def quat(wxyz):
    return Gf.Quatf(float(wxyz[0]), Gf.Vec3f(*wxyz[1:]))


def body_path(name):
    if name == "flange":
        return "/Robot/panda_link8"
    if name.startswith("link"):
        return "/Robot/panda_" + name
    return "/Robot/Gripper/Robotiq_2F_85/" + ("base_link" if name == "robotiq_85_base_link" else name)


def pose(shape, xyz, wxyz):
    shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    shape.AddOrientOp().Set(quat(wxyz))


def write_robot(destination, wrist_fit=None, *, model_path=None):
    source = ROBOT if model_path is None else Path(model_path)
    model = mj.MjModel.from_xml_path(str(source))
    if wrist_fit is not None:
        camera=model.camera("19824535")
        nominal=Rotation.from_quat(np.roll(camera.quat,-1))
        measured=Rotation.from_quat(np.roll(wrist_fit["quat"],-1))
        delta=measured*nominal.inv()
        for name in ("camera_mount","wrist_camera_shell"):
            part=model.geom(name)
            if part.bodyid[0] != camera.bodyid[0] or part.contype[0] or part.conaffinity[0]:
                raise ValueError("DROID wrist enclosure must be flange-mounted visual geometry")
            part.pos[:]=wrist_fit["pos"]+delta.apply(part.pos-camera.pos)
            part.quat[:]=np.roll((delta*Rotation.from_quat(np.roll(part.quat,-1))).as_quat(),1)
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    stage = Usd.Stage.CreateNew(str(destination))
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.SetCustomDataByKey("metricDroidSource", True)
    joints = {}
    colliders = {}
    for i in range(1, model.nbody):
        name = model.body(i).name
        path = body_path(name)
        body = UsdGeom.Xform.Define(stage, path)
        pose(body, data.xpos[i], data.xquat[i])
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(float(model.body_mass[i]))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*model.body_inertia[i]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*model.body_ipos[i]))
        mass.CreatePrincipalAxesAttr(quat(model.body_iquat[i]))
        parent = model.body_parentid[i]
        hinge_id = model.body_jntadr[i]
        if model.body_jntnum[i]:
            assert model.body_jntnum[i] == 1 and model.jnt_type[hinge_id] == mj.mjtJoint.mjJNT_HINGE
            joint_name = model.joint(hinge_id).name
            usd_name = "panda_" + joint_name if joint_name.startswith("joint") else joint_name
            joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/Joints/" + usd_name)
            joints[joint_name] = joint
            axis = model.jnt_axis[hinge_id]
            rot, _ = Rotation.align_vectors([axis], [[0, 0, 1]])
            joint.CreateAxisAttr("Z")
            low, high = np.rad2deg(model.jnt_range[hinge_id])
            joint.CreateLowerLimitAttr(float(low))
            joint.CreateUpperLimitAttr(float(high))
            dof = model.jnt_dofadr[hinge_id]
            joint.GetPrim().CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(float(model.dof_armature[dof]))
            joint.GetPrim().CreateAttribute("mjc:damping", Sdf.ValueTypeNames.Float).Set(float(model.dof_damping[dof]))
            anchor = model.jnt_pos[hinge_id]
            if joint_name.startswith("joint") or joint_name == "finger_joint":
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
                stiffness, damping, effort = (80, 1, 8)
                if joint_name.startswith("joint"):
                    k = int(joint_name[-1]) - 1
                    stiffness = [500, 500, 400, 100, 100, 80, 60][k]
                    damping = [25, 25, 20, 4, 4, 3, 3][k]
                    effort = [87, 87, 87, 87, 12, 12, 12][k]
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float(np.deg2rad(stiffness)))
                drive.CreateDampingAttr(float(np.deg2rad(damping)))
                drive.CreateMaxForceAttr(effort)
        else:
            joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/Joints/fixed_" + name)
            rot = Rotation.identity()
            anchor = np.zeros(3)
        if parent:
            joint.CreateBody0Rel().SetTargets([body_path(model.body(parent).name)])
        joint.CreateBody1Rel().SetTargets([path])
        offset = Rotation.from_quat(model.body_quat[i], scalar_first=True)
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(model.body_pos[i] + offset.apply(anchor))))
        joint.CreateLocalRot0Attr(quat((offset * rot).as_quat(scalar_first=True)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*anchor))
        joint.CreateLocalRot1Attr(quat(rot.as_quat(scalar_first=True)))
        colliders[name] = []
        for g in range(model.body_geomadr[i], model.body_geomadr[i] + model.body_geomnum[i]):
            dest = path + f"/geom_{g}"
            if model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                idx = model.geom_dataid[g]
                vertices = model.mesh_vertadr[idx]
                faces = model.mesh_faceadr[idx]
                points = model.mesh_vert[vertices:vertices + model.mesh_vertnum[idx]]
                triangles = model.mesh_face[faces:faces + model.mesh_facenum[idx]]
                mesh = UsdGeom.Mesh.Define(stage, dest)
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.copy()))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.flatten()))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
                mesh.CreateSubdivisionSchemeAttr("none")
            elif model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
                mesh = UsdGeom.Cube.Define(stage, dest)
                mesh.CreateSizeAttr(2)
            else:
                raise ValueError(f"Unsupported robot geometry {model.geom_type[g]}")
            pose(mesh, model.geom_pos[g], model.geom_quat[g])
            if mesh.GetPrim().IsA(UsdGeom.Cube):
                mesh.AddScaleOp().Set(Gf.Vec3f(*model.geom_size[g]))
            color = model.mat_rgba[model.geom_matid[g]] if model.geom_matid[g] >= 0 else model.geom_rgba[g]
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*color[:3].tolist())])
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                colliders[name].append(mesh.GetPrim())
                mesh.CreateVisibilityAttr("invisible")
                mesh.CreatePurposeAttr("proxy")
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                if mesh.GetPrim().IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                mat = UsdShade.Material.Define(stage, f"/Robot/Materials/geom_{g}")
                physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                friction = float(model.geom_friction[g, 0])
                physics.CreateStaticFrictionAttr(friction)
                physics.CreateDynamicFrictionAttr(friction)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, materialPurpose="physics")
    for row in ET.parse(source).findall("contact/exclude"):
        for a in colliders[row.get("body1")]:
            targets = UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel()
            for b in colliders[row.get("body2")]:
                targets.AddTarget(b.GetPath())
    for row in ET.parse(source).findall("equality/joint"):
        prim = joints[row.get("joint1")].GetPrim()
        prim.AddAppliedSchema("MjcEqualityJointAPI")
        prim.CreateRelationship("mjc:target").SetTargets([joints[row.get("joint2")].GetPath()])
        prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*map(float,row.get("solref").split())))
        for k, value in enumerate(map(float, row.get("polycoef").split())):
            prim.CreateAttribute(f"mjc:coef{k}", Sdf.ValueTypeNames.Float).Set(value)
    stage.GetRootLayer().Save()
