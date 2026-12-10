import tempfile
import unittest
from pathlib import Path

import numpy as np

from r2s_newton.asset_contacts import AssetContacts
from r2s_newton.workflows.native_support import event_evidence, event_supports


class AssetContactTests(unittest.TestCase):
    def test_contact_surface_proximity_uses_authored_dimensions_and_orientation(self):
        from r2s_newton.workflows.particle_scene_results import primitive_surface_distance
        part=dict(shape="capsule",offset_m=[1.,0.,0.],rotation_rad=[0.,np.pi/2,0.],size=[.002,.02])
        d=primitive_surface_distance(np.array([[1.02,0.,0.],[1.,.005,0.],[1.024,0.,0.]]),part)
        np.testing.assert_allclose(d,[-.002,.003,.002],atol=1.e-10)
        prism=dict(shape="box",offset_m=[0.,0.,0.],rotation_rad=[0.,0.,0.],size=[.1,.02,.05])
        np.testing.assert_allclose(primitive_surface_distance(np.array([[0.,.021,0.],[0.,0.,0.]]),prism),
                                   [.001,-.02])

    def test_pad_clearance_excludes_vertices_outside_the_support(self):
        from r2s_newton.workflows.droid_gripper import pad_support_clearance
        bounds=[[0.,0.,-.2],[1.,1.,0.]]
        vertices=np.array([[.5,.5,-.018],[1.3,.5,-.5]])
        self.assertAlmostEqual(pad_support_clearance(vertices,bounds),-.018)
        self.assertIsNone(pad_support_clearance(vertices[1:],bounds))

    def test_regular_lip_repair_preserves_every_center_and_rejects_incomplete_ring(self):
        from r2s_newton.workflows.particle_asset_repair import align_segmented_lip
        from scipy.spatial.transform import Rotation
        parts=[dict(shape="capsule",size=[.001,.01],offset_m=[.05*np.cos(a),.05*np.sin(a),.05],
                    rotation_rad=[np.pi/2,0.,0.]) for a in np.arange(16)*np.pi/8]
        self.assertIsNone(align_segmented_lip({"parts":parts[:-1]}))
        cup,review=align_segmented_lip({"parts":parts})
        self.assertAlmostEqual(review["max_axis_error_deg"],90.)
        for part,old in zip(cup["parts"],parts):
            self.assertEqual(old["offset_m"],part["offset_m"])
            self.assertEqual(old["size"],part["size"])
            axis=Rotation.from_euler("XYZ",part["rotation_rad"]).apply([0,0,1])
            self.assertAlmostEqual(axis[2],0.)
            self.assertAlmostEqual(axis[:2]@part["offset_m"][:2],0.)
        self.assertIsNone(align_segmented_lip(cup))

    def test_conical_wall_panels_meet_each_lip_sector_and_preserve_decorations(self):
        from r2s_newton.workflows.particle_asset_repair import register_vessel_walls
        from scipy.spatial.transform import Rotation
        directions=np.c_[np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8),np.zeros(16)]
        floor=dict(shape="cylinder",size=[.035,.001],offset_m=[0.,0.,-.05],rotation_rad=[0.,0.,0.])
        rim=[dict(shape="capsule",size=[.001,.01],offset_m=(.05*d+[0,0,.05]).tolist(),
                  rotation_rad=[np.pi/2,0.,0.]) for d in directions]
        panels=[dict(shape="box",size=[.001,.01,.05],offset_m=(.042*d).tolist(),
                     rotation_rad=[0.,.15,0.]) for d in directions]
        label=dict(shape="box",size=[.001,.01,.003],offset_m=[.04,0.,0.],rotation_rad=[0.,0.,0.])
        self.assertIsNone(register_vessel_walls(dict(parts=[floor,*rim,*panels[:-1],label])))
        updated,review=register_vessel_walls(dict(parts=[floor,*rim,*panels,label]))
        self.assertEqual(updated["parts"][-1],label)
        self.assertGreater(review["max_wall_top_error_m"],.01)
        for d,r,p in zip(directions,rim,updated["parts"][17:-1],strict=True):
            axis=Rotation.from_euler("XYZ",p["rotation_rad"]).as_matrix()[:,2]*p["size"][2]
            np.testing.assert_allclose(p["offset_m"]+axis,r["offset_m"],atol=1.e-10)
            np.testing.assert_allclose(p["offset_m"]-axis,.035*d+[0,0,-.05],atol=1.e-10)
        self.assertIsNone(register_vessel_walls(updated))

    def test_receiver_plane_counts_first_crossing_after_exit_and_interpolates(self):
        from r2s_newton.workflows.particle_scene_results import receiver_plane_crossings
        trace=np.array([[[0.,0.,1.],[.2,0.,1.],[0.,0.,1.]],
                        [[.1,0.,-1.],[.2,0.,-1.],[0.,0.,-1.]]])
        source=np.zeros((2,3),dtype=bool)
        source[:,2]=True
        result=receiver_plane_crossings(trace,0.,.09,source)
        self.assertEqual((result["particles"],result["inside_aperture"]),(2,1))
        self.assertAlmostEqual(result["median_radial_distance_m"],.125)

    def test_static_rim_volume_and_persistent_particle_collapse(self):
        from r2s_newton.workflows.particle_scene_results import static_lip_capacity, liquid_particle_spacing
        v={"z_m":[0.,.1],"r_m":[.04,.04]}
        capacity=static_lip_capacity(v,[0.,45.,90.,135.])
        self.assertAlmostEqual(capacity[0],np.pi*.04**2*.1*1.e6)
        self.assertTrue(np.all(np.diff(capacity)<=0))
        self.assertAlmostEqual(capacity[-1],0.)
        grid=np.array([[0.,0.,0.],[.003,0.,0.]])
        points=np.array([grid,grid*.01,grid*.01])
        self.assertFalse(liquid_particle_spacing(points,.003,[0,1,2])["passed"])
        self.assertTrue(liquid_particle_spacing(points,.003,[0,0,1])["passed"])

    def test_seated_rim_scores_heldout_pose_and_keeps_view_errors_separate(self):
        from r2s_newton.workflows.particle_scene_results import seated_rim_reprojection
        vessel={"r_m":[.1,.1],"z_m":[0.,.1],"local_floor_m":-.1}
        poses=np.array([[0.,0.,2.,0.,0.,0.,1.],[.04,0.,2.,0.,0.,0.,1.]])
        cameras={v:(np.diag([100.,100.,1.]),np.eye(4)) for v in ("exterior_1_left","exterior_2_left")}
        marks={"fit_frame0":[[[5.,0.]],[[0.,5.]]],"holdout_frame1":{"exterior_2_left":[[5.,0.]]}}
        scores=seated_rim_reprojection(vessel,poses,marks,cameras)
        self.assertAlmostEqual(max(scores["fit_frame0"].values()),0.)
        self.assertAlmostEqual(scores["holdout_frame1"]["exterior_2_left"],2.)

    def test_solver_substeps_and_posed_support_share_the_source_frame_clock(self):
        def body(moving,shape,size):
            return dict(dynamic=moving,position_m=[0,0,0],rotation_rad=[0,0,0],
                        parts=[dict(shape=shape,size=size,offset_m=[0,0,0],rotation_rad=[0,0,0])])
        assets = dict(ball=body(True,"sphere",[.1]),table=body(False,"box",[1,1,.1]))
        contacts = AssetContacts(assets,{"/World/Assets/table":"/Table"},
                                ["/World/Assets/ball/part_0","/Table/part_0","/Other"],[0,1,2])
        contacts.add(1,np.array([[2,0],[-1,1],[0,1],[1,0]]),np.array([-.7,-.8,.003,-.002]))
        contacts.add(2,np.array([[0,1]]),np.array([.005]))
        trace = dict(object_names=np.array(["ball"]),object_poses=np.array([[[0,0,.198,1,0,0,0]]]))
        checks = [dict(body=name,frame=1) for name in assets]
        with tempfile.TemporaryDirectory() as folder:
            contacts.save(Path(folder),10,2)
            row, = event_supports(Path(folder),assets,checks,dict(control_stride=1,physics_hz=10),trace)
        self.assertAlmostEqual(row["solver_pair_at_frame_m"],-.002)
        self.assertEqual(row["nearest_nonpositive_solver_gap_dt_s"],0.)
        self.assertAlmostEqual(row["lowest_point_to_supported_face_m"],-.002)

    def test_contact_between_dynamic_assets_is_available_to_event_review(self):
        assets = {name: dict(dynamic=True, parts=[{}]) for name in ("lid", "pot")}
        contacts = AssetContacts(assets, {}, [f"/World/Assets/{name}/part_0" for name in assets], [0, 1])
        contacts.add(1, np.array([[1,0]]), np.array([-.0005]))
        checks = [dict(body=name, frame=frame) for frame in (1, 2) for name in assets]
        trace = dict(object_names=np.array(list(assets)), object_poses=np.empty((2, 2, 7)))
        with tempfile.TemporaryDirectory() as folder:
            contacts.save(Path(folder), 10, 2)
            supports, (touching, later) = event_evidence(
                Path(folder), assets, checks, dict(control_stride=1, physics_hz=10), trace)
        self.assertEqual(supports, [])
        self.assertEqual(touching["bodies"], ["lid", "pot"])
        self.assertAlmostEqual(touching["solver_pair_at_frame_m"], -.0005)
        self.assertEqual(touching["nearest_nonpositive_solver_gap_dt_s"], 0.)
        self.assertIsNone(later["solver_pair_at_frame_m"])
        self.assertEqual(later["nearest_nonpositive_solver_gap_dt_s"], -.1)

    def test_moving_hinge_contacts_keep_robot_and_base_separate(self):
        from r2s_newton.workflows.native_review import hinge_shape_contacts
        root = "/World/Assets/door"
        labels = [root+"/Base/part_0",root+"/Moving/part_1","/Robot/finger","/Case/stop"]
        tracker = AssetContacts({"door":{"parts":[{},{}],"dynamic":True,
                                         "physics":{"kind":"hinge","moving_parts":[1]}}}, {}, labels, range(4))
        tracker.add(3,np.array([[0,2],[1,2],[2,1],[1,3],[-1,1]]),np.array([0,.0008,-.0002,.0012,0]))
        tracker.add(4,np.array([[1,3]]),np.array([-.0004]))
        with tempfile.TemporaryDirectory() as target:
            tracker.save(Path(target),15,1)
            measurements = hinge_shape_contacts(Path(target),root,15,3,3)["pairs"]
        self.assertEqual(len(measurements),1)
        self.assertEqual(measurements[0]["shapes"],[labels[1],labels[2]])
        self.assertEqual(measurements[0]["observed_substeps"],1)
        self.assertAlmostEqual(measurements[0]["min_gap_m"],-.0002)
