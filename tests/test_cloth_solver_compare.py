import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.workflows.cloth_full_capture import stage_contact, stage_geometry
from r2s_newton.workflows.cloth_solver_compare import (calibrated_pad_tip_candidate, closed_pad_motion, manipulation_checks, next_probe, pad_proximity,
                                           prepare, read_prefix, read_rollout, refinement_for)
from r2s_newton.workflows.cloth_source_hem import folded_layer_candidate, local_hem_layer_gap
from r2s_newton.workflows.particle_scene_results import cloth_result, measured_cloth_manipulation
from r2s_newton.cloth_boundary import ClothBoundary
from r2s_newton.cloth_capture import CAPTURE_FILES, file_hash, verify_external_capture
from r2s_newton.contract import write_json


class ClothSolverCompareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cloth = dict(name='sheet', initial_xyz=[[0,0,0],[.1,0,0],[0,.1,0]], faces=[[0,1,2]], pins=[],
                          parameters=dict(areal_density_kg_m2=.3,bend=.002,particle_radius_m=.002))
        boundary = ClothBoundary()
        for i, x in enumerate((-.011,.011)):
            boundary.box('sheet',i,[x,0,.05,0,0,0,1],[.01,.03,.03],'pad')
        boundary.box('sheet',-1,[0,0,-.008,0,0,0,1],[.15,.2,.008],'support')
        self.reset = np.array([[0.,0,0,0,0,0,1],[0.,0,0,0,0,0,1]])
        for i in range(11):
            poses = self.reset.copy()
            poses[:,:3] += [0, i*.1, 0]
            # Ensure both local shape placement and link rotation are applied.
            poses[:,3:] = Rotation.from_euler('z',90,degrees=True).as_quat()
            boundary.sample(poses)
        boundary.save(self.root,dict(physics_hz=60,render_fps=15,settle_steps=2),10,'id')
        write_json(self.root/'diagnostic.json',dict(compiled_key='id',finite=True,diagnostic_frames=3))

    def test_reset_boundary_and_clock(self):
        meta,_,poses,stride = read_prefix(self.root)
        plan, sample, faces = prepare(self.root/'case',self.cloth,meta,poses,stride,{})
        self.assertEqual(plan['physics']['dt'],1/300)
        self.assertEqual(plan['steps'],50)
        self.assertEqual(plan['save_stride'],10)
        np.testing.assert_array_equal(sample,[10,30,50])
        with np.load(self.root/'case/sequence/body.npz') as archive:
            self.assertAlmostEqual(archive['timestamps'][-1],1/6)
            # Center of the first pad, moved by link frame 4, in y-up coordinates.
            np.testing.assert_allclose(archive['vertices'][4,:8].mean(0),[0,.05,-.389],atol=1.e-6)
            np.testing.assert_allclose(archive['vertices'][4,-8:].mean(0),[0,-.008,0],atol=1.e-6)
        with np.load(self.root/'case/sequence/garment.npz') as archive:
            self.assertNotIn('cloth_vertex_ids',archive)
            np.testing.assert_array_equal(archive['triangles'],faces)

    def test_rejects_missing_source_sample(self):
        out = self.root/'output'
        out.mkdir()
        write_json(out/'result.json',dict(status='complete',steps=50))
        np.savez(out/'rollout.npz',saved_steps=[0,10,40,50],positions=np.zeros((4,3,3)),faces=[[0,1,2]])
        with self.assertRaisesRegex(ValueError,'exact source-frame'):
            read_rollout(out,{'steps':50},np.array([10,30,50]),np.array([[0,1,2]]),3)

    def test_crease_band_uses_horizontal_world_coordinates(self):
        meta,_,poses,stride = read_prefix(self.root)
        band = {'normal_xy':[.6,.8], 'center_m':.04, 'half_width_m':.02}
        crease = {'yield_radius_m':.03, 'cap_deg':40, 'rate_hz':7, 'rest_band':band}
        plan,_,_ = prepare(self.root/'crease',self.cloth,meta,poses,stride,{'cloth_crease_memory':crease})
        solver_band = plan['cloth_crease_memory']['rest_band']
        np.testing.assert_allclose(solver_band['normal_xyz'],[.6,0.,-.8])
        self.assertEqual(solver_band['center_m'],band['center_m'])
        self.assertEqual(solver_band['half_width_m'],band['half_width_m'])

    def test_finite_pads_reject_point_outside_footprint(self):
        meta,_,_,stride = read_prefix(self.root)
        poses = np.broadcast_to(self.reset,(11,2,7))
        record = self.cloth | {'cloth_validation':{'first_grasp_window':[0,0], 'first_release_window':[2,2]}}
        cloth = np.array([[[0,0,.05],[0,.05,.05],[.02,0,.05]]]*3)
        rows = pad_proximity(cloth,record,meta,poses,stride)['frames']
        self.assertEqual([r['bilateral_vertices'] for r in rows],[1,1,1])

    def test_contact_tuning_requires_both_pads_before_lift(self):
        record = self.cloth | {'cloth_validation':{'first_grasp_window':[1,2],
                                                   'min_first_lifted_area_fraction':.15}}
        rows = [{'frame':frame,'bilateral_vertices':0} for frame in (1,2)]
        result = {'nedo_pad_proximity':{'frames':rows}, 'nedo':{'first_lifted_area_fraction':.01,
                  'peak_local_p90_length_ratio':1.05},'nedo_sampled_dropped_contact_candidates':0,
                  'nedo_sampled_body_max_depth_mm':0.}
        plan = {'material':{'friction':.8,'edge_ke':.02}}
        result['next_probe'] = next_probe(result,record)
        self.assertIsNone(refinement_for(result,plan))
        rows[1]['bilateral_vertices'] = 3
        result['next_probe'] = next_probe(result,record)
        trial = refinement_for(result,plan)
        self.assertAlmostEqual(trial['after']['friction'],.95)
        self.assertEqual(trial['after']['edge_ke'],plan['material']['edge_ke'])

    def test_closed_pad_motion_can_use_one_pad_without_pinch(self):
        meta,_,_,stride = read_prefix(self.root)
        poses = np.broadcast_to(self.reset,(11,2,7))
        record = self.cloth | {'cloth_validation':{'first_grasp_window':[0,0],'first_release_window':[2,2]}}
        cloth = np.array([[[.022,0,.05],[.022,.01,.05],[.1,.1,.05]]]*3)
        cloth[2,:2,1] += .004
        audit = closed_pad_motion(cloth,record,meta,poses,stride,[[0,2]])[0]
        self.assertEqual(audit['first_near_frame'],0)
        self.assertAlmostEqual(audit['peak_contact_patch_xy_motion_m'],.004)
        self.assertFalse(any(row['bilateral_vertices'] for row in pad_proximity(cloth,record,meta,poses,stride)['frames']))

    def test_closed_pad_audit_distinguishes_clearance_and_layer_proximity(self):
        meta,_,_,stride = read_prefix(self.root)
        poses = np.broadcast_to(self.reset,(11,2,7))
        record = self.cloth | {'initial_layer_reconstruction':{'upper_vertex_count':2}}
        cloth = np.array([[[.0225,0,.05],[.0205,.01,.05],[.0225,.012,.05],[.0208,-.01,.05]]]*3)
        audit = closed_pad_motion(cloth,record,meta,poses,stride,[[0,2]],pad_contact_radius_m=.001)[0]
        self.assertEqual(audit['peak_near_vertices'],4)
        self.assertEqual(audit['peak_vertices_within_pad_contact_radius'],2)
        self.assertEqual(audit['frames'][0]['contact_radius_vertices_by_initial_layer'],{'upper':1,'lower':1})

    def test_retreat_reports_contact_even_if_later_frames_are_clear(self):
        meta,_,_,stride=read_prefix(self.root)
        poses=np.broadcast_to(self.reset,(11,2,7))
        cloth=np.array([[[.0205,0,.05],[.021,.01,.05],[.1,.1,.05]]]*3)
        cloth[[0,2],:,2]=0.
        options={'pad_retreat_review':[{'window':[1,2],'min_clearance_m':.004}]}
        result=stage_contact(cloth,self.cloth,meta,poses,stride,options)['pad_retreat_checks'][0]
        self.assertFalse(result['passed'])
        self.assertEqual(result['first_frame_below_clearance'],1)
        self.assertEqual(result['last_frame_below_clearance'],1)
        self.assertEqual(result['first_frame_clear_through_window_end'],2)
        partial=stage_contact(cloth[:2],self.cloth,meta,poses,stride,options)['pad_retreat_checks'][0]
        self.assertIsNone(partial['first_frame_clear_through_window_end'])

    def test_retreat_sees_triangle_interior_and_uses_its_own_clearance(self):
        meta,_,poses,stride = read_prefix(self.root)
        contact = [[0.,.189,.02],[.01,.189,.02],[0.,.196,.02]]
        spanning_face = np.array([[-.2,.4,.017],[.2,.4,.017],[0.,.8,.017]])
        trace = np.stack((contact,spanning_face,spanning_face+[0.,.4,.13]))
        continuity = {'window':[1,2],'max_gap_frames':0,'max_surface_distance_m':.002}
        stage = {'label':'press','window':[0,2],'contact_continuity':continuity}
        retreat = {'window':[1,2],'min_clearance_m':.004}
        report = stage_contact(trace,self.cloth,meta,poses,stride,
                               {'manipulation_review':[stage],'pad_retreat_review':[retreat]})
        check = report['pad_retreat_checks'][0]
        self.assertIsNone(check['closest_sampled_vertex_m'])
        self.assertAlmostEqual(check['sampled_surface_distance_upper_bound_m'], .003)
        self.assertFalse(check['passed'])
        self.assertEqual(check['first_frame_below_clearance'],1)
        self.assertEqual(check['first_frame_clear_through_window_end'],2)
        self.assertEqual(report['manipulation_checks'][0]['contact_continuity']['missing_frames'],[1,2])

    def test_native_terminal_settling_gate_stays_pending_on_a_short_prefix(self):
        points=np.asarray(self.cloth['initial_xyz'])
        trace=np.stack([points,points,1.3*points])
        policy={"fold_settling_review":[{"window":[1,2],"max_footprint_growth_ratio":1.1,
                                         "max_centroid_drift_m":.01}]}
        record=self.cloth | {"cloth_validation":policy}
        prefix=measured_cloth_manipulation(self.root,trace[:2],record,full=False)
        self.assertTrue(prefix["cloth_stage_checks_passed"])
        final=measured_cloth_manipulation(self.root,trace,record,full=True)
        self.assertFalse(final["cloth_stage_checks_passed"])
        self.assertEqual(final["fold_settling"][0]["first_exceeded_frame"],2)

    def test_source_outline_gate_sees_bad_fold_before_terminal_checks(self):
        valid=np.asarray(self.cloth["initial_xyz"])
        trace=np.stack([valid,valid+[.15,0.,0.],valid])
        outline={"view":"left","frame":1,"image_size":[64,64],
                 "camera_xyz_rpy":[0.,0.,-1.,0.,0.,0.],
                 "K":[[100.,0.,20.],[0.,100.,20.],[0.,0.,1.]],
                 "polygon_px":[[20,20],[30,20],[20,30]],"min_silhouette_iou":.8}
        record=self.cloth | {"cloth_validation":{"outline_review":[outline,outline|{"frame":2}]}}
        short=measured_cloth_manipulation(self.root,trace[:1],record,full=False)
        self.assertTrue(short["cloth_stage_checks_passed"])
        full=measured_cloth_manipulation(self.root,trace,record,full=True)
        self.assertEqual([check["passed"] for check in full["source_outline"]],[False,True])
        self.assertFalse(full["cloth_stage_checks_passed"])

    def test_source_surface_gate_checks_top_ply_and_cloth_coverage(self):
        lower = np.asarray(self.cloth['initial_xyz'])
        upper = lower + [0., 0., .03]
        stack = np.vstack((lower, upper))
        exposed = np.vstack((lower, upper + [.2, 0., 0.]))
        reference = [[.02, .02, .03], [.04, .02, .03], [.02, .04, .03], [.2, .2, .03]]
        review = {'frame': 1, 'world_xyz_m': reference, 'min_covered_fraction': .75,
                  'max_median_absolute_error_m': .004}
        record = self.cloth | {'faces': [[0, 1, 2], [3, 4, 5]],
                               'cloth_validation': {'source_surface_review': [review]}}
        prefix = measured_cloth_manipulation(self.root, stack[None], record, full=False)
        self.assertIsNone(prefix['source_surface'][0]['passed'])
        self.assertTrue(prefix['cloth_stage_checks_passed'])
        self.assertFalse(measured_cloth_manipulation(self.root, stack[None], record, full=True)['cloth_stage_checks_passed'])
        good = measured_cloth_manipulation(self.root, np.stack((stack, stack)), record, full=True)
        self.assertTrue(good['cloth_stage_checks_passed'])
        self.assertEqual(good['source_surface'][0]['paired_samples'], 3)
        bad = measured_cloth_manipulation(self.root, np.stack((stack, exposed)), record, full=True)
        self.assertFalse(bad['cloth_stage_checks_passed'])
        self.assertAlmostEqual(bad['source_surface'][0]['median_signed_error_m'], -.03)
        missing = measured_cloth_manipulation(
            self.root, np.stack((stack, stack + [.5, 0., 0.])), record, full=True)
        self.assertFalse(missing['cloth_stage_checks_passed'])
        self.assertEqual(missing['source_surface'][0]['covered_fraction'], 0.)

    def test_outline_excess_is_assigned_to_the_visible_moving_ply(self):
        near = np.array([[.21, .06, .10], [.31, .06, .10], [.21, .16, .10]])
        hidden = np.c_[near[:, :2] * (1.2 / 1.1), np.full(3, .20)]
        cloth = np.vstack((hidden, near))
        points = np.stack((cloth - [.15, 0., 0.], cloth))
        outline = {'view': 'side', 'frame': 1, 'image_size': [64, 64],
                   'camera_xyz_rpy': [0., 0., -1., 0., 0., 0.],
                   'K': [[100., 0., 20.], [0., 100., 20.], [0., 0., 1.]],
                   'polygon_px': [[24, 24], [34, 24], [24, 34]], 'max_projected_area_ratio': 1.5,
                   'excess_material_review': {'reference_frame': 0, 'support_height_m': 0.,
                                              'lift_height_m': .02, 'border_margin_px': 2}}
        record = self.cloth | {'faces': [[0, 1, 2], [3, 4, 5]],
                               'initial_layer_reconstruction': {'upper_vertex_count': 3},
                               'cloth_validation': {'outline_review': [outline]}}
        prefix = measured_cloth_manipulation(self.root, points[:1], record, full=False)
        self.assertIsNone(prefix['source_outline'][0]['passed'])
        full = measured_cloth_manipulation(self.root, points, record, full=True)
        material = full['source_outline'][0]['excess_material']
        self.assertGreater(material['pixels_outside_source_outline'], 10)
        self.assertEqual(material['fraction_by_initial_layer'], {'upper': 0., 'lower': 1., 'connector': 0.})
        self.assertEqual(material['lifted_fraction'], 1.)
        self.assertAlmostEqual(material['median_horizontal_movement_m'], .15)

    def test_material_transport_can_reject_movement_in_the_wrong_direction(self):
        cloth=np.asarray(self.cloth["initial_xyz"])
        start=[[21.,21.],[22.,21.],[21.,22.]]
        view={"camera_xyz_rpy":[0.,0.,-1.,0.,0.,0.],"K":[[100.,0.,20.],[0.,100.,20.],[0.,0.,1.]]}
        tracks={"window":[0,1],"view":"left","start_camera":view,"end_camera":view,
                "source_start_px":start,"source_end_px":(np.asarray(start)+[10.,0.]).tolist(),
                "min_matches":3,"max_median_motion_error_px":2.}
        record=self.cloth | {"cloth_validation":{"material_transport_review":[tracks]}}
        good=measured_cloth_manipulation(self.root,np.stack([cloth,cloth+[.1,0.,0.]]),record,full=True)
        bad=measured_cloth_manipulation(self.root,np.stack([cloth,cloth-[.1,0.,0.]]),record,full=True)
        self.assertTrue(good["cloth_stage_checks_passed"])
        self.assertFalse(bad["cloth_stage_checks_passed"])
        self.assertAlmostEqual(bad["material_transport"][0]["median_motion_error_px"],20.)
        other_start=np.asarray(start)+[1.,1.]
        local=tracks | {"label":"Exposed hem","source_start_px":other_start.tolist(),
                        "source_end_px":(other_start-[10.,0.]).tolist()}
        grouped=self.cloth | {"cloth_validation":{"material_transport_review":[tracks,local]}}
        report=measured_cloth_manipulation(self.root,np.stack([cloth,cloth+[.1,0.,0.]]),grouped,full=True)
        self.assertFalse(report["cloth_stage_checks_passed"])
        self.assertEqual([check["passed"] for check in report["material_transport"]],[True,False])
        self.assertEqual(report["material_transport"][1]["label"],"Exposed hem")

    def test_world_material_transport_rejects_depth_motion_and_wrong_start_surface(self):
        cloth = np.asarray(self.cloth['initial_xyz'])
        source = np.array([[.02, .02, 0.], [.03, .02, 0.], [.02, .03, 0.]])
        view = {'camera_xyz_rpy': [0., 0., -1., 0., 0., 0.],
                'K': [[100., 0., 20.], [0., 100., 20.], [0., 0., 1.]]}
        track = {'window': [0, 1], 'view': 'left', 'start_camera': view, 'end_camera': view,
                 'source_start_world_m': source.tolist(), 'source_end_world_m': (source+[0., 0., .03]).tolist(),
                 'max_start_correspondence_m': .01, 'min_matches': 3, 'max_median_motion_error_m': .005}
        record = self.cloth | {'cloth_validation': {'material_transport_review': [track]}}
        matching = measured_cloth_manipulation(self.root, np.stack([cloth, cloth+[0., 0., .03]]), record, full=True)
        static = measured_cloth_manipulation(self.root, np.stack([cloth, cloth]), record, full=True)
        occluded = measured_cloth_manipulation(
            self.root, np.stack([cloth+[0., 0., .03], cloth+[0., 0., .06]]), record, full=True)
        self.assertTrue(matching['cloth_stage_checks_passed'])
        self.assertFalse(static['cloth_stage_checks_passed'])
        self.assertFalse(occluded['cloth_stage_checks_passed'])
        self.assertAlmostEqual(static['material_transport'][0]['median_motion_error_m'], .03)
        self.assertEqual(occluded['material_transport'][0]['matched_tracks'], 0)

    def test_equal_footprint_can_hide_a_misaligned_fold(self):
        rest = np.array([[x,y,0.] for x in (0.,.1,.2) for y in (0.,.1)])
        faces = np.array([[0,1,2],[1,2,3],[2,3,4],[3,4,5]])
        aligned = rest.copy()
        aligned[4:,0]=0.
        offset = aligned.copy()
        offset[4:,0]=.04
        opts = {'fold_review':[{'frame':f,'axis_xy':[1.,0.]} for f in (1,2,3)]}
        rows = stage_geometry(np.array([rest,aligned,offset]),faces,{'initial_xyz':rest},opts)['fold_alignment']
        self.assertEqual(rows[0]['half_overlap_iou'],1.)
        self.assertLess(rows[1]['half_overlap_iou'],.7)
        self.assertEqual(rows[2]['status'],'pending')

    def test_fold_settling_reports_first_expansion_before_regrasp(self):
        points=np.array(self.cloth['initial_xyz'],dtype=float)
        trace=np.stack([points,points,points*1.3])
        review=[{'window':[0,2],'max_footprint_growth_ratio':1.15,'max_centroid_drift_m':.1}]
        args=(np.asarray(self.cloth['faces']),self.cloth,{'fold_settling_review':review})
        self.assertIsNone(stage_geometry(trace[:2],*args)['fold_settling'][0]['passed'])
        partial=stage_geometry(np.stack([points,points*1.3]),*args)['fold_settling'][0]
        self.assertFalse(partial['passed'])
        self.assertEqual(partial['first_exceeded_frame'],1)
        result=stage_geometry(trace,*args)['fold_settling'][0]
        self.assertFalse(result['passed'])
        self.assertEqual(result['first_exceeded_frame'],2)
        self.assertGreater(result['peak_footprint_growth_ratio'],1.6)

    def test_small_footprint_while_held_is_not_settled(self):
        geometry=np.array(self.cloth['initial_xyz'],dtype=float)
        compact=geometry*.5
        record=self.cloth | {'support_bounds':[[-.1,-.1,-.01],[.2,.2,0.]],
                             'cloth_validation':{'placement':{'terminal_max_footprint':.42,
                                                               'terminal_max_p90_height_m':.05}}}
        settled=np.stack([geometry]+[compact]*5)
        raised=settled.copy()
        raised[1:,:,2]+=.15
        self.assertTrue(cloth_result(settled,record,{'fps':15},{})['passed'])
        result=cloth_result(raised,record,{'fps':15},{})
        self.assertLess(result['footprint_area_fraction'][-1],.42)
        self.assertFalse(result['passed'])

    def test_a_later_turn_does_not_make_a_missed_turn_pass(self):
        stages=[{'label':'left turn','window':[1,3],'yaw_range_deg':[-20,-5]},
                {'label':'right turn','window':[4,6],'yaw_range_deg':[-20,-5]}]
        measured=[{'window':[1,3],'complete':True,'first_contact_patch_xy_m':None,
                   'planar_motion':{'yaw_deg':-9.,'median_residual_m':.003}},
                  {'window':[4,6],'complete':True,'first_contact_patch_xy_m':[.1,.2],
                   'planar_motion':{'yaw_deg':-9.,'median_residual_m':.003}}]
        rows=manipulation_checks(measured,stages)
        self.assertEqual([row['passed'] for row in rows],[False,True])
        self.assertEqual(rows[0]['next_probe'],'review_incoming_layers_and_tip_clearance')

    def test_closed_turn_rejects_wrong_direction_and_slipping_layers(self):
        stages=[{'label':'stack turn','window':[1,3],'yaw_range_deg':[8,28],
                 'max_interlayer_yaw_difference_deg':5}]
        row={'window':[1,3],'complete':True,'first_contact_patch_xy_m':[.1,.2],
             'planar_motion':{'yaw_deg':-10.,'median_residual_m':.003},
             'transport_by_initial_material_layer':{'upper':{'yaw_deg':12.},'lower':{'yaw_deg':-4.}}}
        audit=manipulation_checks([row],stages)[0]
        self.assertEqual(audit['reasons'],['turn_outside_source_range','layers_turn_apart'])
        self.assertEqual(audit['interlayer_yaw_difference_deg'],16.)
        row['planar_motion']['yaw_deg']=11.
        row['transport_by_initial_material_layer']['lower']['yaw_deg']=10.
        self.assertTrue(manipulation_checks([row],stages)[0]['passed'])

    def test_contact_continuity_sees_cloth_triangle_interior_and_reports_gap(self):
        meta,_,poses,stride = read_prefix(self.root)
        contact = [[0.,.189,.02],[.01,.189,.02],[0.,.196,.02]]
        spanning_face = np.array([[-.2,.4,.02],[.2,.4,.02],[0.,.8,.02]])
        trace = np.stack((contact,spanning_face,spanning_face+[0.,.4,.13]))
        continuity = {'window':[1,2],'max_gap_frames':0,'max_surface_distance_m':.002}
        stage = {'label':'continuous press','window':[0,2],'contact_continuity':continuity}
        options = {'manipulation_review':[stage]}
        report = stage_contact(trace,self.cloth,meta,poses,stride,options)
        rows = report['closed_pad_motion'][0]['frames']
        self.assertIsNone(rows[1]['closest_sampled_vertex_m'])
        self.assertTrue(rows[1]['sampled_surface_within_limit'])
        check = report['manipulation_checks'][0]
        self.assertEqual(check['reasons'],['contact_continuity_gap'])
        self.assertEqual(check['contact_continuity']['missing_frames'],[2])
        relaxed = stage | {'contact_continuity':continuity | {'max_gap_frames':1}}
        self.assertTrue(stage_contact(trace,self.cloth,meta,poses,stride,
                                      {'manipulation_review':[relaxed]})['manipulation_checks'][0]['passed'])

    def test_two_layer_hypothesis_welds_the_hidden_layer_and_keeps_the_grasp_edge(self):
        vertices=[[x,y,.002] for x in (0.,.05,.1) for y in (0.,.05,.1)]
        faces=[]
        for i in (0,3):
            for j in (0,1):
                a=i+j
                faces.extend(([a,a+3,a+4],[a,a+4,a+1]))
        evidence={'initial_xyz':vertices,'faces':faces,'vertex_rgb':[[.7,.6,.2]]*9,
                  'render_material':'assets/test-cloth','first_grasp_target':{'boundary_segments':[[6,7],[7,8]],
                                                                          'target_xyz_m':[.1,.05,.008]},
                  'support_bounds':[[-.15,-.15,-.01],[.15,.15,0.]],'parameters':{'particle_radius_m':.002}}
        hypothesis=folded_layer_candidate(evidence,seam_inward_xy=[1,0],seam_band_m=.009,
                                         layer_gap_m=.006,evidence='two source layers')
        rest=np.asarray(hypothesis['rest_xyz'])
        initial=np.asarray(hypothesis['initial_xyz'])
        triangles=np.asarray(hypothesis['faces'])
        self.assertGreater(rest[:9,0].min(),rest[9:,0].max())
        np.testing.assert_allclose(initial[:9,:2],initial[9:,:2])
        self.assertTrue(((triangles<9).any(1)&(triangles>=9).any(1)).any())
        self.assertEqual(hypothesis['first_grasp_target'],evidence['first_grasp_target'])
        local=local_hem_layer_gap(hypothesis,extra_gap_m=.004,edge_band_m=.020,reach_m=.045,
                                  base_gap_m=.003,support_shell_m=.007)
        self.assertEqual(local['rest_xyz'],hypothesis['rest_xyz'])
        self.assertEqual(max(local['support_hem_shell_m'][:9]),0.)
        self.assertEqual(max(local['hem_layer_gap_m'][9:]),0.)
        self.assertGreater(local['initial_xyz'][16][2],hypothesis['initial_xyz'][16][2])

        shortened=folded_layer_candidate(evidence,seam_inward_xy=[1,0],seam_band_m=.009,
                                        layer_gap_m=.006,evidence='shorter hidden layer',lower_depth_factor=.8)
        local=local_hem_layer_gap(shortened,extra_gap_m=.004,edge_band_m=.035,reach_m=.045,
                                  base_gap_m=.003,support_shell_m=.007)
        self.assertGreater(local['support_hem_shell_m'][16],0.)
        self.assertLess(local['support_hem_shell_m'][16],.007)
        self.assertEqual(local['initial_xyz'][7][2],shortened['initial_xyz'][7][2])

        tapered=folded_layer_candidate(evidence,seam_inward_xy=[1,0],seam_band_m=.009,
                                       layer_gap_m=.006,evidence='shorter distal edge',lower_depth_factor=.9,
                                       lower_depth_start_fraction=.55)
        points=np.asarray(tapered['initial_xyz'])
        np.testing.assert_array_equal(points[9:15,:2],initial[9:15,:2])
        np.testing.assert_allclose(points[15:,0],.09)
        self.assertEqual(tapered['vertex_rgb'],evidence['vertex_rgb']*2)
        self.assertEqual(tapered['render_uv_reference_xyz'],vertices*2)

    def test_pad_tip_candidate_preserves_proximal_surface_and_support(self):
        meta,_,_,_=read_prefix(self.root)
        revised=calibrated_pad_tip_candidate(meta,'sheet',{'extension_m':.004,'distal_band_m':.010,
                                                            'body_axes':{'0':[0,0,1],'1':[0,0,1]}})
        old,updated=meta['assets']['sheet'],revised['assets']['sheet']
        self.assertEqual(old[2],updated[2])
        for a,b in zip(old[:2],updated[:2],strict=True):
            vertices=np.asarray(a['vertices'])
            moved=np.asarray(b['vertices'])
            self.assertEqual(a['faces'],b['faces'])
            np.testing.assert_allclose(moved[vertices[:,2]<0.],vertices[vertices[:,2]<0.])
            np.testing.assert_allclose(moved[vertices[:,2]>0.,2]-vertices[vertices[:,2]>0.,2],.004)

    def test_full_render_handoff_is_bound_to_clock_and_tracks(self):
        boundary = self.root/'full-cloth-boundary.json'
        write_json(boundary,dict(compiled_key='boundary',source_frames=3,finite=True,steps=8,solver_samples=8,
                                 contacts_peak=1,contacts_capacity=20))
        for filename in CAPTURE_FILES-{'full-cloth-boundary.json'}:
            (self.root/filename).write_bytes(b'captured')
        manifest={'key':'render','inputs':{'task':dict(render_fps=15,physics_hz=60,steps=8,settle_steps=0,
              render_initial=True,preset='default',solver_substeps=1,cameras={'view':None})}}
        seal={'solver':'nedo','qualification':'repair_record','compiled_key':'render','boundary_key':'boundary',
              'frames':3,'fps':15,'views':['view'],'files':{k:file_hash(self.root/k) for k in CAPTURE_FILES}}
        write_json(self.root/'external-cloth-capture.json',seal)
        self.assertEqual(verify_external_capture(self.root,manifest),seal)
        (self.root/'scene-particle-trajectory.npz').write_bytes(b'replaced')
        with self.assertRaisesRegex(ValueError,'sealed source-clocked'):
            verify_external_capture(self.root,manifest)


if __name__ == '__main__':
    unittest.main()
