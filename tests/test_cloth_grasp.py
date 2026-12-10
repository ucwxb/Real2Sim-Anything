from unittest import TestCase

import cv2
import numpy as np

from r2s_newton.workflows.cloth_reconstruction import (apply_local_relief, cloth_mesh, fit_sparse_rest_relief,
                                           hem_particle_radii, in_support, project, refine_contact_hem,
                                           source_camera)
from r2s_newton.workflows.cloth_validation import asset_policies,overlapping_parts
from r2s_newton.workflows.scene_particle_setup import cloth_contact_boxes
from r2s_newton.workflows.particle_scene_results import (
    first_grasp_target_result, first_pinch_deformation, first_pinch_support, lifted_cloth_area_fraction,
    pinch_neighborhood_strain, source_cloth_grasp_window, staged_cloth_checks, cloth_visual_clearance, cloth_result,
)
from r2s_newton.cloth_grasp import (ClothPatch, SupportClearance, clipped_area_fraction, limited_grip_force,
                                  limited_patch_traction, shared_pad_footprint)


class ClothGraspTest(TestCase):
    def test_jaw_response_fit_excludes_duplicate_holdout_and_scores_recorded_gap(self):
        from unittest.mock import patch
        from r2s_newton.workflows.droid_gripper import actuator_closure,heldout_gripper_response
        from pathlib import Path
        from tempfile import TemporaryDirectory
        action=np.tile(np.r_[np.zeros(7),np.ones(12),np.zeros(12)],2)
        response=dict(delay_frames=2,gain_per_frame=.6,closing_rate_per_s=1.1,opening_rate_per_s=2.2)
        obs=actuator_closure(action,0.,15,response)
        def load(inputs,name):
            sha="target" if name in ("droid_holdout","droid_copy") else name
            return {"frames":len(action),"fps":15,"gripper_action":action,
                    "motion":{"targets":obs[:,None]},"trajectory_sha256":sha}
        with TemporaryDirectory() as tmp,patch("r2s_newton.workflows.droid.load",side_effect=load):
            inputs=Path(tmp)
            for name in ("droid_holdout","droid_copy","droid_one","droid_two"):
                folder=inputs/name
                folder.mkdir()
                for file in ("source.json","trajectory.npz","wrist_left.mp4","exterior_1_left.mp4","exterior_2_left.mp4"):
                    (folder/file).touch()
            fit=heldout_gripper_response(inputs,"droid_holdout",4,24)
        self.assertEqual(set(fit["training_episode_hashes"]),{"droid_one","droid_two"})
        self.assertLess(fit["calibrated_gap_mae_m"],fit["uncalibrated_gap_mae_m"]*.1)

    def test_refined_hem_preserves_both_folded_surfaces_and_remaps_boundary(self):
        from r2s_newton.workflows.cloth_reconstruction import refine_layered_hem
        rest=np.array([[x,y,0.] for x in [0.,.02,.04] for y in [0.,.02]])
        initial=rest.copy()
        initial[4:,0]=.002
        initial[4:,2]=.006
        faces=np.array([[0,2,1],[1,2,3],[2,4,3],[3,4,5]])
        rr,ii,ff,seam=refine_layered_hem(rest,initial,faces,[[0,1]],.012,.007)
        def area(x,f):
            a,b,c=x[f].transpose(1,0,2)
            return np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2
        for before,after in ((rest,rr),(initial,ii)):
            np.testing.assert_equal(after[:len(before)],before)
            self.assertAlmostEqual(area(before,faces),area(after,ff))
        edges,counts=np.unique(np.sort(ff[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0,return_counts=True)
        boundary=set(map(tuple,edges[counts==1]))
        self.assertTrue(all(tuple(sorted(edge)) in boundary for edge in seam))
        self.assertTrue(np.all(counts<=2))
        self.assertGreater(len(seam),1)
        self.assertLessEqual(np.linalg.norm(np.diff(rr[np.asarray(seam)],axis=1),axis=2).max(),.007)

    def test_source_contact_window_rejects_pinch_after_the_lift(self):
        rows = [{"body": "cloth", "frame": frame, "hand": hand}
                for frame, hand in [(175,"none"),(204,"right"),(233,"right")]]
        window = source_cloth_grasp_window(rows, "cloth")
        record = {"cloth_validation": {"first_grasp_window": window,
                  "max_grasp_adjacent_length_ratio": 1.4, "min_first_lifted_area_fraction": .1}}
        early = staged_cloth_checks(record,[{"action":"pinch","step":3422}],None,16,322)
        late = staged_cloth_checks(record,[{"action":"pinch","step":4376}],None,16,322)
        self.assertEqual(window,[175,233])
        self.assertTrue(early["initial_grasp_passed"])
        self.assertFalse(late["initial_grasp_passed"])
        self.assertEqual(late["first_grasp_frame"],273.5)

    def test_cloth_reference_uses_reviewed_static_pose_at_native_resolution(self):
        intrinsics = [[300., 0., 320.], [0., 310., 180.], [0., 0., 1.]]
        optics = {"serial": "5", "K": intrinsics, "image_size": [640, 360]}
        trajectory = {"observation/camera_extrinsics/5_left": [[1., 2., 3., 0., 0., 0.]]}
        raw_camera = source_camera(optics, trajectory, 0, (360, 640))
        refined = optics | {"source_pose_xyz_rpy": [2., 2., 3., 0., 0., 0.]}
        native_camera = source_camera(refined, trajectory, 0, (720, 1280, 3))
        np.testing.assert_allclose(project(np.array([[1., 2., 4.]]), raw_camera), [[320., 180.]])
        np.testing.assert_allclose(project(np.array([[2., 2., 4.]]), native_camera), [[640., 360.]])

    def test_garment_lift_does_not_inherit_towel_folding_or_regrasp_requirements(self):
        rest=np.array([[0.,0.,.01],[.02,0.,.01],[0.,.02,.01]])
        policy={"assets":{"jersey":{"validation":{"appearance_mode":"recorded_color","first_grasp_window":[1,3],
                 "max_grasp_adjacent_length_ratio":1.3,"min_first_lifted_area_fraction":.1}}}}
        validation=asset_policies(policy)["jersey"]["validation"]
        record={"cloth_validation":validation,"initial_xyz":rest,"faces":[[0,1,2]],
                "support_bounds":[[-1,-1,-.1],[1,1,0]]}
        response={"peak_grasp_adjacent_p90_length_ratio":1.1,"peak_lifted_cloth_area_fraction":.8}
        checks=staged_cloth_checks(record,[{"action":"pinch","step":32}],response,16,8)
        self.assertTrue(checks["passed"])
        self.assertEqual(checks["regrasps"],[])
        self.assertTrue(cloth_result(np.repeat(rest[None],8,axis=0),record,{"fps":15},{})["passed"])

    def test_regrasp_stays_pending_outside_prefix_and_slip_cannot_pass_release(self):
        policy={"max_grasp_adjacent_length_ratio":1.4,"min_first_lifted_area_fraction":.1,
                "first_release_window":[8,11],"regrasp_windows":[[20,30]],"min_regrasp_hold_frames":2}
        response={"peak_grasp_adjacent_p90_length_ratio":1.1,"peak_lifted_cloth_area_fraction":.4}
        events=[{"action":"pinch","step":16},{"action":"release","step":160,"reason":"slipped_out"}]
        clip=staged_cloth_checks({"cloth_validation":policy},events,response,16,19)
        self.assertIsNone(clip["regrasps"][0]["passed"])
        self.assertFalse(clip["first_release_passed"])
        full=staged_cloth_checks({"cloth_validation":policy},events,response,16,40)
        self.assertFalse(full["regrasps"][0]["passed"])

    def test_dynamic_clearance_catches_contact_with_visible_obstacle_after_clean_rest(self):
        box={"position_m":[0,0,0],"rotation_rad":[0,0,0],"parts":[
            {"shape":"box","size":[.1,.1,.05],"offset_m":[0,0,0],"rotation_rad":[0,0,0]}]}
        points=np.ones((5,3,3))*.3
        points[4,0]=0.
        self.assertEqual(overlapping_parts(box,points[0]),{})
        record={"static_visual_geometry":{"bench":box},"cloth_validation":{"max_visual_overlap_fraction":.02}}
        check=cloth_visual_clearance(points,record)
        self.assertEqual(check["frame"],4)
        self.assertFalse(check["passed"])

    def test_cloth_contacts_use_the_reviewed_static_part_world_transform(self):
        trim={"position_m":[1.,2.,.1],"rotation_rad":[0.,0.,np.pi/2],"parts":[
              {"shape":"box","size":[.2,.1,.02],"offset_m":[.3,0.,.05],"rotation_rad":[0.,0.,0.]}]}
        boxes=cloth_contact_boxes({"trim":trim},["trim"],"lid",{"trim":[0]})
        self.assertEqual(len(boxes),1)
        np.testing.assert_allclose(boxes[0]["center_m"],[1.,2.3,.15])
        np.testing.assert_allclose(boxes[0]["orientation_xyzw"],[0.,0.,2**-.5,2**-.5])
        with self.assertRaises(ValueError):
            cloth_contact_boxes({"trim":trim | {"dynamic":True}},["trim"],"lid",{"trim":[0]})

    def test_compliant_grip_caps_force_without_teleporting_particles(self):
        q=np.zeros((3,3))
        target=np.ones_like(q)
        force=limited_grip_force(q,q,target,q,np.array([.01,.02,.03]),1/240,90.,.1,.15)
        self.assertGreater(float(force.sum()),0.)
        self.assertLessEqual(float(np.linalg.norm(force,axis=1).sum()),.15+1.e-12)
        np.testing.assert_array_equal(q,np.zeros_like(q))

    def test_cloth_grip_respects_the_calibrated_tray_without_extending_its_footprint(self):
        tray=SupportClearance([0.,0.,.03],[.05,.15,.01],90.,.008)
        targets=np.array([[.12,0.,.039],[0.,.12,.039],[.01,0.,.043]])
        allowed,correction=tray.compatible_target(targets,[.002,.002,.002])
        np.testing.assert_allclose(allowed,[[.12,0.,.042],[0.,.12,.039],[.01,0.,.043]])
        self.assertAlmostEqual(correction,.003)
        past_tray=targets.copy()
        past_tray[0,2]=.024
        invalid,depth=tray.compatible_target(past_tray,[.002,.002,.002])
        self.assertIsNone(invalid)
        self.assertGreater(depth,.008)

    def test_interpolated_contact_tests_the_area_not_just_vertices(self):
        axis=np.array([0.,0.,1.])
        face=np.array([[0.,0.,0.],[.01,0.,.01],[0.,.01,-.01]])
        self.assertAlmostEqual(clipped_area_fraction(face,axis,0.,.005),.75)
        self.assertEqual(clipped_area_fraction(face+[0,0,.04],axis,0.,.005),0.)

    def test_capture_requires_actual_pad_overlap_when_faces_fit_in_the_slab(self):
        axis=np.array([0.,0.,1.])
        left=np.array([[0.,0.,.002],[.02,0.,.002],[0.,.02,.002],[.02,.02,.002]])
        right=left+[.01,0.,-.004]
        pads=shared_pad_footprint((left,right),axis,np.array([1.,0.,0.]),.001,.0)
        near=np.array([[.011,.001,0.],[.018,.001,0.],[.011,.008,0.]])
        outside=near-[.01,0.,0.]
        self.assertAlmostEqual(clipped_area_fraction(near,axis,0.,.003,pads),1.)
        self.assertAlmostEqual(clipped_area_fraction(outside,axis,0.,.003),1.)
        self.assertEqual(clipped_area_fraction(outside,axis,0.,.003,pads),0.)

    def test_patch_traction_is_finite_and_does_not_drop_when_hem_vertices_are_refined(self):
        # A 4 mm pad displacement gives the same total traction whether the surface
        # is sampled densely or coarsely. These masses are much less than 1 gram.
        totals=[]
        for count,mass in ((3,6.e-5),(12,5.e-5)):
            rest=np.zeros((count,3))
            goal=rest+[.004,0.,0.]
            force=limited_patch_traction(rest,rest,goal,rest,np.full(count,mass/count),55.,.12,.55)
            totals.append(force.sum(0))
            capped=limited_patch_traction(rest,rest,goal*10,rest,np.full(count,mass/count),55.,.12,.55)
            self.assertAlmostEqual(np.linalg.norm(capped,axis=1).sum(),.55)
        np.testing.assert_allclose(totals,[[.22,0.,0.],[.22,0.,0.]])

    def test_patch_grips_one_connected_sheet_when_another_fold_is_nearby(self):
        # Simulate two parts of a folded towel lying 1 mm apart but far apart in
        # the rest surface. Jaw contact seeds alone do not establish connectivity.
        sheet = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.],[.01,.01,0.]])
        rest = np.vstack((sheet,sheet+[.06,0,0]))
        folded = np.vstack((sheet,sheet+[0,0,.001]))
        patch = ClothPatch(rest,[[0,1,2],[1,3,2],[4,5,6],[5,7,6]],.019)
        indices,area = patch.select(folded,[1,5],np.array([0,0,1]),.0005,.004)

        self.assertEqual(indices.tolist(),[0,1,2,3])
        self.assertAlmostEqual(area,.0001)

    def test_patch_rejects_point_only_grasp_when_neighboring_faces_are_outside_jaws(self):
        rest = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]])
        patch = ClothPatch(rest,[[0,1,2]],.019)
        stretched = rest+[[0,0,0],[0,0,.014],[0,0,.014]]

        indices,area = patch.select(stretched,[0],np.array([0,0,1]),0.,.005)

        self.assertIsNone(indices)
        self.assertEqual(area,0.)

    def test_finite_patch_expands_only_across_material_edges_inside_the_pads(self):
        sheet = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.],[.01,.01,0.],[.02,0.,0.]])
        rest = np.vstack((sheet, sheet[:3]+[0.,0.,.001]))
        faces = [[0,1,2],[1,3,2],[1,4,3],[5,6,7]]
        footprint = (np.eye(3)[:2], np.array([-.001,-.001]), np.array([.011,.011]))
        patch = ClothPatch(rest, faces, .025, .5, expand_connected=True)

        indices, area = patch.select(rest, [5,0], np.array([0.,0.,1.]), 0., .003, footprint)

        self.assertEqual(indices.tolist(), [0,1,2,3])
        self.assertAlmostEqual(area, .0001)

    def test_held_path_follows_folded_material_and_excludes_unconnected_layer(self):
        from r2s_newton.cloth_grasp import nearest_held_material_paths
        rest=np.array([[0.,0.,0.],[.02,0.,0.],[0.,.02,0.],[.02,0.,.001],[0.,0.,.001],
                       [0.,0.,.0001],[.02,0.,.0001],[0.,.02,.0001]])
        faces=np.array([[0,1,2],[1,2,3],[2,3,4],[5,6,7]])
        anchors,lengths=nearest_held_material_paths(rest,faces,np.array([0]))
        self.assertEqual(anchors[:5].tolist(),[0]*5)
        self.assertGreater(lengths[4],.039)
        self.assertTrue((anchors[5:]==-1).all())
        self.assertTrue(np.isinf(lengths[5:]).all())

    def test_lift_metric_ignores_a_single_high_vertex(self):
        rest = [[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]]
        points = np.array([rest,rest,rest])
        points[1,0,2] = .15
        points[2,:,2] = .04
        record = {"initial_xyz":rest,"faces":[[0,1,2]],"support_bounds":[[0,0,-.1],[1,1,0.]]}

        np.testing.assert_array_equal(lifted_cloth_area_fraction(points,record),[0.,0.,1.])

    def test_initial_raised_fold_is_not_counted_as_first_pickup(self):
        rest=np.array([[0.,0.,.04],[.01,0.,.04],[0.,.01,.04]])
        record={"initial_xyz":rest,"faces":[[0,1,2]],"support_bounds":[[0,0,-.1],[1,1,0]]}
        points=np.stack([rest,rest+[0.,0.,.002],rest+[0.,0.,.02]])
        np.testing.assert_array_equal(lifted_cloth_area_fraction(points,record,before_grasp=rest),[0.,0.,1.])

    def test_hem_envelope_is_local_and_rejects_an_interior_edge(self):
        rest=[[0,0,0],[.02,0,0],[.01,.005,0],[.01,.03,0]]
        faces=[[0,1,2],[2,1,3],[2,3,0]]
        profile={"width_m":.01,"added_radius_m":.001}
        np.testing.assert_allclose(hem_particle_radii(rest,faces,[[0,1]],.002,profile),
                                   [.003,.003,.0025625,.002])
        with self.assertRaises(ValueError):
            hem_particle_radii(rest,faces,[[1,2]],.002,profile)

    def test_sparse_relief_retains_unobserved_geometry_and_uv_positions(self):
        xyz=np.array([[0.,0.,.01],[.2,.1,.005],[.015,0.,.01]])
        samples=np.array([[.004*i, .004*(i%2), .040] for i in range(6)])
        fitted=fit_sparse_rest_relief(xyz,samples,.01,.02,.035)
        np.testing.assert_array_equal(fitted[:,:2],xyz[:,:2])
        self.assertEqual(fitted[1,2],xyz[1,2])
        self.assertGreater(fitted[0,2],.03)
        self.assertLessEqual(fitted[:,2].max(),.040)

    def test_source_outline_produces_one_wound_metric_surface(self):
        mask = np.zeros((80,100),dtype=np.uint8)
        cv2.rectangle(mask,(20,25),(80,55),255,-1)
        k = np.array([[100.,0.,50.],[0.,100.,40.],[0.,0.,1.]])
        cam = k,np.zeros(3),np.eye(3)

        xyz,faces = cloth_mesh(mask,cam,1.,.05)
        normals = np.cross(xyz[faces[:,1]]-xyz[faces[:,0]],xyz[faces[:,2]]-xyz[faces[:,0]])

        np.testing.assert_allclose(np.ptp(xyz,axis=0),[.6,.3,0.])
        self.assertTrue((normals[:,2]>0).all())
        self.assertAlmostEqual(normals[:,2].sum()/2,.18)
        np.testing.assert_allclose(project(xyz,cam).min(0),[20.,25.])

    def test_rotated_support_does_not_count_overhanging_cloth(self):
        box = {"center_m":[0.,0.,0.],"half_size_m":[.1,.02,.01],"yaw_deg":45.}
        np.testing.assert_array_equal(in_support(np.array([[.05,.05,.01],[.05,-.05,.01]]),box),[True,False])

    def test_local_relief_leaves_the_outline_and_unaffected_vertices_fixed(self):
        xyz = np.array([[0.,0.,.05],[.035,0.,.05],[.07,0.,.05],[.0,.1,.05]])
        result = apply_local_relief(xyz,{"center_xy_m":[0.,0.],"radii_xy_m":[.07,.065],"height_m":.02})
        np.testing.assert_array_equal(result[:,:2],xyz[:,:2])
        np.testing.assert_array_equal(result[2:],xyz[2:])
        self.assertAlmostEqual(result[0,2],.07)
        self.assertTrue(.05<result[1,2]<.07)

    def test_first_pinch_reports_disconnected_grip_vertices(self):
        record = {"initial_xyz":[[0,0,0],[.01,0,0],[.01,.01,0],[.02,.01,0],[.02,.02,0]],
                  "faces":[[0,1,2],[1,2,3],[2,3,4]]}
        lone = first_pinch_support(record,[{"action":"pinch","vertices":[0,1,4]}])
        self.assertEqual(lone,{"vertex_count":3,"rest_mesh_components":2,"fully_constrained_face_area_m2":0.})
        patch = first_pinch_support(record,[{"action":"pinch","vertices":[0,1,2]}])
        self.assertEqual(patch["rest_mesh_components"],1)
        self.assertAlmostEqual(patch["fully_constrained_face_area_m2"],.00005)

    def test_grip_strain_exposes_an_overstretched_edge_at_first_anchor(self):
        record = {"initial_xyz":[[0,0,0],[.01,0,0],[0,.01,0]],"faces":[[0,1,2]]}
        rest = np.array(record["initial_xyz"])
        loaded = rest.copy()
        loaded[0,2] = .04
        result = pinch_neighborhood_strain(np.array([rest,loaded]),record,[{"action":"pinch","vertices":[0]}],(0,1))

        self.assertEqual(result["frames"]["0"]["max_edge_length_ratio"],1.)
        self.assertAlmostEqual(result["frames"]["1"]["max_edge_length_ratio"],np.sqrt(17))
        self.assertTrue(result["frames"]["1"]["worst_edge_touches_grasp"])

    def test_grip_strain_uses_unfolded_material_lengths(self):
        rest = np.array([[0.,0.,0.],[.02,0.,0.],[0.,.01,0.]])
        folded = rest.copy()
        folded[1,0] = .01
        record = {"initial_xyz":folded,"separate_rest_shape":True,
                  "rest_xyz":rest,"faces":[[0,1,2]]}
        result = pinch_neighborhood_strain(np.array([folded,rest]),record,
                                           [{"action":"pinch","vertices":[0]}],(0,1))
        self.assertEqual(result["frames"]["1"]["grasp_adjacent_p90_length_ratio"],1.)

    def test_first_pinch_detects_stretched_fiber_without_counting_it_as_lifted_cloth(self):
        rest = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]])
        points = np.repeat(rest[None],4,axis=0)
        points[1,0,2] = .10
        points[2:,:,2] = .20  # The second lift cannot qualify the first.
        record = {"initial_xyz":rest,"faces":[[0,1,2]],"support_bounds":[[0,0,-.1],[1,1,0.]]}
        events = [{"action":"pinch","step":11,"vertices":[0]},{"action":"release","step":29}]
        result = first_pinch_deformation(points,record,events,16)

        self.assertGreater(result["peak_grasp_adjacent_p90_length_ratio"],10.)
        self.assertEqual(result["peak_local_strain_frame"],1)
        self.assertEqual(result["peak_lifted_cloth_area_fraction"],0.)

    def test_source_hem_gate_rejects_first_pinch_inside_the_cloth(self):
        rest = np.array([[0.,0.,0.],[.02,0.,0.],[0.,.12,0.],[.02,.12,0.]])
        record = {"initial_xyz":rest,"faces":[[0,1,2],[1,3,2]],
                  "first_grasp_target":{"target_xyz_m":[.01,0.,0.],"boundary_segments":[[0,1]],
                      "frame_window":[1,1],"max_rest_distance_m":.02,"max_world_distance_m":.03}}
        points = np.stack((rest,rest,rest))
        def event(vertices):
            return {"action":"pinch","step":16,"vertices":vertices}

        wrong = first_grasp_target_result(points,record,[event([2,3]),event([0,1])],16)
        self.assertFalse(wrong["passed"])
        self.assertFalse(wrong["on_target_hem"])
        one_point = first_grasp_target_result(points,record,[event([0])],16)
        self.assertTrue(one_point["on_target_hem"])
        self.assertFalse(one_point["passed"])
        self.assertTrue(first_grasp_target_result(points,record,[event([0,1])],16)["passed"])
        record["first_grasp_target"]["max_vertical_error_m"]=.012
        offset=event([0,1])|{"centroid_world_m":[.01,0.,-.018]}
        result=first_grasp_target_result(points,record,[offset],16)
        self.assertTrue(result["world_location_passed"])
        self.assertFalse(result["height_passed"])
        self.assertFalse(result["passed"])

    def test_source_hem_tracks_material_coordinates_when_layers_overlap(self):
        rest = np.array([[0.,0.,0.],[.02,0.,0.],[0.,.08,0.],[.02,.08,0.]])
        folded = rest.copy()
        folded[2:] = [[0.,.001,.004],[.02,.001,.004]]
        record = {"initial_xyz":folded,"rest_xyz":rest,"separate_rest_shape":True,
                  "faces":[[0,1,2],[1,3,2]],
                  "first_grasp_target":{"target_xyz_m":[.01,0.,0.],"boundary_segments":[[0,1]],
                      "frame_window":[1,1],"max_rest_distance_m":.02,"max_world_distance_m":.03}}
        points = np.stack((folded,folded))
        pinch = [{"action":"pinch","step":16,"vertices":[2,3]}]
        result = first_grasp_target_result(points,record,pinch,16)
        self.assertTrue(result["world_location_passed"])
        self.assertFalse(result["on_target_hem"])
        self.assertFalse(result["passed"])

    def test_hem_refinement_preserves_the_surface_and_shared_edges(self):
        fit={"xyz_m":[[0,0,0],[.04,0,0],[.04,.04,0],[0,.04,0]],
             "faces":[[0,1,2],[0,2,3]],"vertex_rgb":[[.5,.6,.7]]*4,
             "contact_hem":{"target_xyz_m":[.02,0,0],"boundary_segments":[[0,1]]}}
        result=refine_contact_hem(fit,radius_m=.026,max_edge_m=.01)
        faces=np.asarray(result["faces"])
        vertices=np.asarray(result["xyz_m"])[faces]
        normals=np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0])
        self.assertTrue((normals[:,2]>0).all())
        self.assertAlmostEqual(normals[:,2].sum()/2,.04**2)
        segments=result["contact_hem"]["boundary_segments"]
        topology,counts=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0,return_counts=True)
        edge_count=dict(zip(map(tuple,topology),counts))
        self.assertEqual(len(segments),2)
        self.assertTrue(all(edge_count[tuple(sorted(edge))]==1 for edge in segments))
