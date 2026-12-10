"""Author the calibrated DROID arm and gripper in metric OpenUSD from their source model."""
from pathlib import Path
import xml.etree.ElementTree as ET

import os
import newton
import warp as wp
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation



def quat(wxyz):
    return Gf.Quatf(float(wxyz[0]), Gf.Vec3f(*map(float, wxyz[1:])))


def wxyz(quaternion):
    return np.roll(np.asarray(quaternion), 1)


def body_path(name):
    if name == "flange":
        return "/Robot/panda_link8"
    if name.startswith("link"):
        return "/Robot/panda_" + name
    return "/Robot/Gripper/Robotiq_2F_85/" + ("base_link" if name == "robotiq_85_base_link" else name)


def pose(shape, xyz, wxyz):
    shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    shape.AddOrientOp().Set(quat(wxyz))


def write_robot(destination, wrist_fit=None, *, model_path=None):
    source = Path(model_path or os.environ.get("R2S_DROID_MJCF", "assets/robots/droid/robot.xml"))
    xml = ET.parse(source)
    builder = newton.ModelBuilder()
    with wp.ScopedDevice("cpu"):
        builder.add_mjcf(str(source), floating=False, collapse_fixed_joints=False)
    names = [label.split("/")[-1] for label in builder.body_label]
    if len(set(names)) != len(names):
        raise ValueError("DROID body names must be unique")
    # XML supplies calibrated display colors that the Newton importer can replace
    # with generated defaults for untextured primitives.
    geometry = {body.get("name"): list(body.findall("geom")) for body in xml.findall(".//worldbody//body")}
    materials = {m.get("name"): m.get("rgba") for m in xml.findall("asset/material")}
    color_defaults = {row.get("class"): row.find("geom").attrib for row in xml.findall(".//default")
                      if row.find("geom") is not None}
    joint_nodes = {node.get("name"): node for node in xml.findall(".//worldbody//joint")}
    joint_default = xml.find(".//default/joint")
    nominal_camera = xml.find(".//camera[@name='19824535']")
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
    geom_number = 0
    for joint_id, i in enumerate(builder.joint_child):
        name = names[i]
        path = body_path(name)
        body = UsdGeom.Xform.Define(stage, path)
        transform = np.asarray(builder.body_q[i])
        pose(body, transform[:3], wxyz(transform[3:]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(float(builder.body_mass[i]))
        inertia, axes = np.linalg.eigh(np.asarray(builder.body_inertia[i]).reshape(3, 3))
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, builder.body_com[i])))
        mass.CreatePrincipalAxesAttr(quat(wxyz(Rotation.from_matrix(axes).as_quat())))
        parent = builder.joint_parent[joint_id]
        parent_frame = np.asarray(builder.joint_X_p[joint_id])
        child_frame = np.asarray(builder.joint_X_c[joint_id])
        rot = Rotation.identity()
        if builder.joint_type[joint_id] == newton.JointType.REVOLUTE:
            joint_name = builder.joint_label[joint_id].split("/")[-1]
            usd_name = "panda_" + joint_name if joint_name.startswith("joint") else joint_name
            joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/Joints/" + usd_name)
            joints[joint_name] = joint
            dof = builder.joint_qd_start[joint_id]
            axis = np.asarray(builder.joint_axis[dof])
            rot, _ = Rotation.align_vectors([axis], [[0, 0, 1]])
            joint.CreateAxisAttr("Z")
            low = np.rad2deg(builder.joint_limit_lower[dof])
            high = np.rad2deg(builder.joint_limit_upper[dof])
            joint.CreateLowerLimitAttr(float(low))
            joint.CreateUpperLimitAttr(float(high))
            joint.GetPrim().CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(float(builder.joint_armature[dof]))
            damping = joint_nodes[joint_name].get("damping", joint_default.get("damping", "0") if joint_default is not None else "0")
            joint.GetPrim().CreateAttribute("newton:damping", Sdf.ValueTypeNames.Float).Set(float(np.deg2rad(float(damping))))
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
        if parent >= 0:
            joint.CreateBody0Rel().SetTargets([body_path(names[parent])])
        joint.CreateBody1Rel().SetTargets([path])
        for attr_pos, attr_rot, frame in ((joint.CreateLocalPos0Attr, joint.CreateLocalRot0Attr, parent_frame),
                                         (joint.CreateLocalPos1Attr, joint.CreateLocalRot1Attr, child_frame)):
            attr_pos(Gf.Vec3f(*map(float, frame[:3])))
            attr_rot(quat(wxyz((Rotation.from_quat(frame[3:]) * rot).as_quat())))
        colliders[name] = []
        indices = [idx for idx, bid in enumerate(builder.shape_body)
                   if bid == i and not builder.shape_flags[idx] & newton.ShapeFlags.SITE]
        # Shape paths remain stable across changes in site import order.
        for g, node in zip(indices, geometry[name], strict=True):
            geom_name = f"geom_{geom_number}"
            geom_number += 1
            dest = path + "/" + geom_name
            if builder.shape_type[g] == newton.GeoType.MESH:
                shape = builder.shape_source[g]
                points = np.asarray(shape.vertices, dtype=np.float32) * np.asarray(builder.shape_scale[g], dtype=np.float32)
                triangles = np.asarray(shape.indices, dtype=np.int32).reshape(-1, 3)
                mesh = UsdGeom.Mesh.Define(stage, dest)
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.copy()))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.flatten()))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
                mesh.CreateSubdivisionSchemeAttr("none")
            elif builder.shape_type[g] == newton.GeoType.BOX:
                mesh = UsdGeom.Cube.Define(stage, dest)
                mesh.CreateSizeAttr(2)
            else:
                raise ValueError(f"Unsupported robot geometry {builder.shape_type[g]}")
            frame = np.asarray(builder.shape_transform[g])
            xyz, orient = frame[:3], Rotation.from_quat(frame[3:])
            if wrist_fit is not None and node.get("name") in ("camera_mount", "wrist_camera_shell"):
                nominal = Rotation.from_quat(np.fromstring(nominal_camera.get("quat"), sep=" "), scalar_first=True)
                delta = Rotation.from_quat(wrist_fit["quat"], scalar_first=True) * nominal.inv()
                xyz = wrist_fit["pos"] + delta.apply(xyz - np.fromstring(nominal_camera.get("pos"), sep=" "))
                orient = delta * orient
            pose(mesh, xyz, wxyz(orient.as_quat()))
            if mesh.GetPrim().IsA(UsdGeom.Cube):
                mesh.AddScaleOp().Set(Gf.Vec3f(*map(float, builder.shape_scale[g])))
            attributes = color_defaults.get(node.get("class"), {}) | node.attrib
            rgba = materials.get(attributes.get("material")) or attributes.get("rgba")
            rgb = np.fromstring(rgba, sep=" ")[:3] if rgba else (0.5, 0.5, 0.5)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgb))])
            if builder.shape_flags[g] & newton.ShapeFlags.COLLIDE_SHAPES:
                colliders[name].append(mesh.GetPrim())
                mesh.CreateVisibilityAttr("invisible")
                mesh.CreatePurposeAttr("proxy")
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                if mesh.GetPrim().IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                mat = UsdShade.Material.Define(stage, f"/Robot/Materials/{geom_name}")
                physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                friction = float(builder.shape_material_mu[g])
                physics.CreateStaticFrictionAttr(friction)
                physics.CreateDynamicFrictionAttr(friction)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, materialPurpose="physics")
    for row in xml.findall("contact/exclude"):
        for a in colliders[row.get("body1")]:
            targets = UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel()
            for b in colliders[row.get("body2")]:
                targets.AddTarget(b.GetPath())
    for row in xml.findall("equality/joint"):
        prim = joints[row.get("joint1")].GetPrim()
        coefficients = list(map(float, row.get("polycoef").split()))
        if any(coefficients[2:]):
            raise ValueError("Newton mimic joints require a linear follower relationship")
        prim.AddAppliedSchema("NewtonMimicAPI")
        prim.CreateRelationship("newton:mimicJoint").SetTargets([joints[row.get("joint2")].GetPath()])
        prim.CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(coefficients[0])
        prim.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(coefficients[1])
    stage.GetRootLayer().Save()
