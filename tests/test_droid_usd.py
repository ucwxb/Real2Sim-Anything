import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import mujoco as mj
    from pxr import Usd, UsdGeom, UsdPhysics
    from r2s_newton.workflows.droid import ROBOT
    from r2s_newton.workflows.droid_usd import body_path, write_robot
except ImportError:
    mj = None


@unittest.skipIf(mj is None, "Requires batch kinematic and OpenUSD authoring dependencies")
class DroidRobotTests(unittest.TestCase):
    def test_loaded_gripper_uses_commanded_target_during_a_hold(self):
        from unittest.mock import patch
        from r2s_newton.workflows import droid

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "hold"
            folder.mkdir()
            (folder / "source.json").write_text('{"frames": 3, "instruction": "hold"}')
            trajectory = {
                "observation.joint_position": np.zeros((3, 7)),
                "observation.gripper_position": [.3, .68, .68],
                "action_dict.gripper_position": [.3, .68, .68],
                "action_dict.target_gripper_position": [.3, 1., 1.],
                "timestamp_s_nominal": np.arange(3) / 15,
            }
            with patch.object(droid, "video_info", return_value=(3, 15, 640, 360)):
                for key in ("action_dict.target_gripper_position", "action_dict.gripper_position"):
                    np.savez(folder / "trajectory.npz", **trajectory)
                    loaded = droid.load(folder.parent, folder.name)
                    self.assertEqual(loaded["gripper_action_key"], key)
                    np.testing.assert_array_equal(loaded["gripper_action"], trajectory.pop(key))

    @unittest.skipUnless(mj and ROBOT.is_file(), "Set R2S_DROID_MJCF for the calibrated Franka/Robotiq")
    def test_recorded_lens_and_shell_move_together_in_the_flange(self):
        from scipy.spatial.transform import Rotation
        model = mj.MjModel.from_xml_path(str(ROBOT))
        camera = model.camera("19824535")
        delta = Rotation.from_euler("y",.15)
        lens = np.array([-.083,.039,.009])
        quat = delta*Rotation.from_quat(np.roll(camera.quat,-1))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"rig.usdc"
            write_robot(file,dict(pos=lens.tolist(),quat=np.roll(quat.as_quat(),1).tolist()))
            stage = Usd.Stage.Open(str(file))
            for name in ("camera_mount","wrist_camera_shell"):
                g = model.geom(name)
                prim = stage.GetPrimAtPath(body_path("flange")+f"/geom_{g.id}")
                center = np.array(prim.GetAttribute("xformOp:translate").Get())
                np.testing.assert_allclose(delta.inv().apply(center-lens),g.pos-camera.pos,atol=1e-8)
                self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI))

    def test_recorded_off_axis_intrinsics_survive_usd_projection(self):
        from pxr import Gf, Usd, UsdGeom
        from r2s_newton.workflows.usd_scene import camera
        stage=Usd.Stage.CreateInMemory()
        K=np.array([[137.,0.,165.],[0.,133.,86.],[0.,0.,1.]])
        camera(stage,"/Cam",K,320,180)
        projection=UsdGeom.Camera.Get(stage,"/Cam").GetCamera(0).frustum.ComputeProjectionMatrix()
        point=np.array([.04,-.08,1.])
        clip=projection.Transform(Gf.Vec3d(point[0],-point[1],-point[2]))
        np.testing.assert_allclose([(clip[0]+1)*160,(1-clip[1])*90],(K@point)[:2],atol=1.e-5)

    @unittest.skipUnless(mj and ROBOT.is_file(), "Set R2S_DROID_MJCF for the calibrated Franka/Robotiq")
    def test_recorded_gripper_action_drives_the_interval_after_its_observation(self):
        from r2s_newton.workflows import droid
        from r2s_newton.workflows.droid_gripper import driver_from_width
        observed = np.zeros((4,8))
        observed[:,-1] = [.2,.3,.4,.4]
        actions = np.array([.25,.8,.9,0.])
        source = dict(motion=dict(targets=observed),gripper_action=actions,trajectory_sha256="source")
        controls,fit,_ = droid.targets(source,1.)
        np.testing.assert_array_equal(controls[:,:7],observed[:,:7])
        np.testing.assert_allclose(controls[:,-1],driver_from_width(np.r_[.2,actions[:-1]],1.)[0])
        self.assertEqual(fit["gripper_control_source"],"action_dict.gripper_position")
        self.assertEqual(fit["source_trajectory_sha256"],"source")
        fallback,fit,_=droid.targets(dict(motion=source["motion"]),1.)
        np.testing.assert_allclose(fallback[:,-1],driver_from_width(observed[:,-1],1.)[0])
        self.assertEqual(fit["gripper_control_source"],"observation.gripper_position")

    @unittest.skipUnless(mj and ROBOT.is_file(), "Set R2S_DROID_MJCF for the calibrated Franka/Robotiq")
    def test_gripper_actuator_response_limits_speed_without_using_future_actions(self):
        from r2s_newton.workflows.droid import targets
        from r2s_newton.workflows.droid_gripper import actuator_closure, driver_from_width
        actions=np.array([0.,1.,1.,0.,0.,0.])
        observed=np.zeros((len(actions),8))
        response=dict(delay_frames=1,gain_per_frame=.8,closing_rate_per_s=1.,opening_rate_per_s=2.)
        result=actuator_closure(actions,0.,10.,response)
        np.testing.assert_allclose(result,[0.,0.,0.,.1,.2,.04])
        source=dict(motion=dict(targets=observed),gripper_action=actions,trajectory_sha256="source",fps=10)
        mapped,fit,_=targets(source,1.,response=response)
        np.testing.assert_allclose(mapped[:,-1],driver_from_width(result,1.)[0])
        np.testing.assert_array_equal(mapped[:,:7],observed[:,:7])
        self.assertEqual(fit["gripper_actuator_response"],response)
        np.testing.assert_array_equal(source["gripper_action"],[0.,1.,1.,0.,0.,0.])

    @unittest.skipUnless(mj and ROBOT.is_file(), "Set R2S_DROID_MJCF for the calibrated Franka/Robotiq")
    def test_inverse_width_respects_the_mesh_limits_and_hardware_opening(self):
        from r2s_newton.workflows.droid_gripper import driver_from_width, width_curve
        closure=np.array([0.,.5,.88,1.])
        q,fit=driver_from_width(closure,1.)
        angles,widths=width_curve()
        self.assertEqual(fit["open_limit_frames"],1)
        self.assertGreater(fit["open_limit_max_error_m"],.006)
        self.assertEqual(q[0],0.)
        self.assertLess(q[-1],.82)
        np.testing.assert_allclose(np.interp(q[1:],angles,widths),.085*(1-closure[1:]),atol=1e-6)

    @unittest.skipUnless(mj and ROBOT.is_file(), "Set R2S_DROID_MJCF for the calibrated Franka/Robotiq")
    def test_metric_links_and_gripper_constraints(self):
        model = mj.MjModel.from_xml_path(str(ROBOT))
        data = mj.MjData(model)
        mj.mj_kinematics(model, data)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"panda.usdc"
            write_robot(dest)
            stage = Usd.Stage.Open(str(dest))
            cache = UsdGeom.XformCache()
            for i in range(1, model.nbody):
                body = stage.GetPrimAtPath(body_path(model.body(i).name))
                self.assertTrue(body.HasAPI(UsdPhysics.RigidBodyAPI))
                inertia = UsdPhysics.MassAPI(body)
                self.assertAlmostEqual(inertia.GetMassAttr().Get(),model.body_mass[i],places=5)
                axes = np.asarray(inertia.GetPrincipalAxesAttr().Get().GetImaginary())
                from scipy.spatial.transform import Rotation
                rotation = Rotation.from_quat([*axes, inertia.GetPrincipalAxesAttr().Get().GetReal()]).as_matrix()
                expected_axes = Rotation.from_quat(model.body_iquat[i], scalar_first=True).as_matrix()
                np.testing.assert_allclose(rotation @ np.diag(inertia.GetDiagonalInertiaAttr().Get()) @ rotation.T,
                    expected_axes @ np.diag(model.body_inertia[i]) @ expected_axes.T, rtol=3e-5, atol=1e-7)
                xyz = cache.GetLocalToWorldTransform(body).ExtractTranslation()
                np.testing.assert_allclose(xyz, data.xpos[i], atol=1e-7)
            driven = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.DriveAPI,"angular")]
            self.assertEqual(len(driven),8)
            for index in range(model.njnt):
                prim=stage.GetPrimAtPath("/Robot/Joints/"+("panda_"+model.joint(index).name
                                         if model.joint(index).name.startswith("joint") else model.joint(index).name))
                dof=model.jnt_dofadr[index]
                self.assertAlmostEqual(prim.GetAttribute("newton:armature").Get(),model.dof_armature[dof])
                self.assertAlmostEqual(np.rad2deg(prim.GetAttribute("newton:damping").Get()),model.dof_damping[dof])
            followers = [p for p in stage.Traverse() if p.HasRelationship("newton:mimicJoint")]
            self.assertEqual(len(followers),model.neq)
            for p in followers:
                idx = model.joint(p.GetName()).id
                (row,) = np.where(model.eq_obj1id == idx)[0]
                self.assertEqual(p.GetAttribute("newton:mimicCoef1").Get(),model.eq_data[row,1])
                self.assertEqual(str(p.GetRelationship("newton:mimicJoint").GetTargets()[0]),"/Robot/Joints/finger_joint")
