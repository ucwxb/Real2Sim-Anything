import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.workflows import droid
from r2s_newton.workflows.native_cost import scene_cost
from r2s_newton.workflows.native_run import contact_budget
from r2s_newton.workflows.usd_assets import initial_support_overlaps
from r2s_newton.contract import digest, inventory


def put(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


class NativeCampaignTests(unittest.TestCase):
    def test_external_stop_resumes_same_native_job_and_keeps_failure_evidence(self):
        from unittest.mock import patch
        from r2s_newton.workflows import native_execution
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, log = root/"output", root/"replay.log"
            def run(compiled, out, path, *, render_from, **kwargs):
                self.assertEqual(compiled, root/"compiled")
                out.mkdir()
                if render_from is None:
                    put(out/"render-checkpoint.json", {"compiled_key": "same"})
                    path.write_text("Terminated\nThere was an error running python\n")
                else:
                    self.assertEqual(json.loads((render_from/"render-checkpoint.json").read_text())["compiled_key"], "same")
                    self.assertEqual(len(list(root.glob("replay.terminated-*.log"))), 1)
                    put(out/"failure.json", {"detail": "Non-finite GPU state"})
                    path.write_text("Terminated\nThere was an error running python\n")
                return 1
            with patch.object(native_execution.host, "execute", side_effect=run) as api:
                self.assertEqual(native_execution.execute(root/"compiled", output, log), 1)
            self.assertEqual(api.call_count, 2)
            self.assertTrue((output/"failure.json").is_file())

    def test_budgeted_replay_recovers_only_from_a_sealed_solver_checkpoint(self):
        from unittest.mock import patch
        from r2s_newton.workflows import native_execution

        for has_checkpoint in (False, True):
            with self.subTest(has_checkpoint=has_checkpoint), TemporaryDirectory() as tmp:
                root = Path(tmp)
                output, log = root/"output", root/"replay.log"

                def run(compiled, out, path, *, render_from, **kwargs):
                    out.mkdir()
                    if render_from is None:
                        path.write_text("RTX runtime timed out\n")
                        if has_checkpoint:
                            put(out/"render-checkpoint.json", {"compiled_key": "same"})
                        return 124
                    self.assertTrue((render_from/"render-checkpoint.json").is_file())
                    put(out/"physics.json", {"compiled_key": "same"})
                    return 0

                with patch.object(native_execution.host, "execute", side_effect=run) as api:
                    code = native_execution.execute(root/"compiled", output, log, max_attempts=1)
                self.assertEqual(code, 0 if has_checkpoint else 124)
                self.assertEqual(api.call_count, 2 if has_checkpoint else 1)

    def test_repeat_trace_reports_first_divergence_on_physics_clock(self):
        from r2s_newton.workflows.repeatability import compare
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.npz", Path(tmp)/"b.npz"
            poses = np.zeros((3,1,7))
            poses[...,6] = 1
            data = dict(object_names=["cup"], time=np.arange(4)*.01, controls=np.zeros((3,1)),
                        q=np.zeros((4,1)), object_poses=poses, contact_forces=np.zeros((4,1,1,3)))
            np.savez(a,**data)
            np.savez(b,**data)
            self.assertTrue(compare(a,b)["trajectory_agrees"])
            poses[1,0,0]=.04
            poses[2,0,6]=-1
            np.savez(b,**data)
            result=compare(a,b)
            self.assertFalse(result["trajectory_agrees"])
            body=result["fields"]["object_poses"]
            self.assertEqual(body["first_difference_s"],.02)
            self.assertEqual(body["most_divergent_body"],"cup")
            self.assertEqual(body["max_translation_m"],.04)
            self.assertEqual(body["max_rotation_deg"],0.)
            self.assertTrue(result["fields"]["q"]["agrees"])

    def test_held_load_uses_measured_geometry_without_overwriting_later_repairs(self):
        from r2s_newton.workflows.agibot_landmarks import register_load, solid_geometry, load_bound, register_head
        part = dict(shape="box", size=[.14,.16,.01], offset_m=[0,0,0], rotation_rad=[0,0,0])
        base = dict(parts=[part], position_m=[0,0,0], rotation_rad=[0,0,0])
        fit = dict(base) | {"parts":[part | {"size":[.11,.16,.01]}], "position_m":[0,0,.19]}
        change = dict(dimensions=[{"size":fit["parts"][0]["size"]}], pose={"position_m":fit["position_m"]},
                      compatible_geometry=[solid_geometry(base),solid_geometry(fit)])
        split = dict(frames=3, refined_p90=.02, vendor_p90=.14)
        matrix = np.eye(4).tolist()
        record = dict(source=digest({}), round=9, load={"tray":change},
                      head=dict(base=matrix, result=matrix, source_pinch_errors_diagonals={"train":split,"heldout":split}))
        mounts = {"head":{"selected_link_from_usd_camera":matrix}}
        register_head(mounts,record)
        self.assertEqual(register_load({"tray":base},record),{"tray":fit})
        other = base | {"parts":[part | {"shape":"ellipsoid"}]}
        self.assertEqual(register_load({"tray":other},record),{"tray":other})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            put(root/"input.json",{})
            put(root/"held-assembly.json",record)
            for idx in (9,10):
                solution=root/f"round-{idx:02d}/solution"
                put(solution/"camera-mounts.json",mounts)
                put(solution/"asset-specs.json",{"tray":base})
                self.assertEqual(load_bound(root,solution),idx==10)
                put(solution/"asset-specs.json",{"tray":fit})
                self.assertTrue(load_bound(root,solution))

    def test_billing_collision_needs_unique_response_times(self):
        from r2s_newton.workflows.native_billing import reconcile
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            one, two = [root / "scene/usage" / (name + ".json") for name in ("one", "two")]
            usage = dict(input_tokens=100, output_tokens=20)
            receipt = dict(model="gpt-6.2-sol", usage=usage, received_at_unix=100.5, response_id="a")
            put(one, receipt)
            put(two, receipt | dict(received_at_unix=181.5, response_id="b"))
            first = dict(id="1", model=receipt["model"], prompt=100, out=20, cached=0, usd="$0.01",
                         ts=80., latency_ms=20000)
            bills = [first, first | dict(id="2", ts=161.)]
            result = root / "key-billing-reconciliation.json"
            reconcile(root, bills)
            matches = json.loads(result.read_text())["rows"]
            self.assertEqual([matches[str(f.relative_to(root))]["ledger_id_hash"] for f in (one, two)], ["1", "2"])
            reconcile(root, [])
            self.assertEqual(json.loads(result.read_text())["rows"], matches)
            put(two, receipt | dict(received_at_unix=101., response_id="b"))
            reconcile(root, bills)
            self.assertFalse(json.loads(result.read_text())["rows"])

    def test_opening_drive_compares_derived_geometry_at_machine_precision(self):
        from copy import deepcopy
        from r2s_newton.workflows.droid_opening import same_drive
        expected = dict(driver="finger", base="base", delay_s=.12, speed_m_s=.09,
                        driver_rad=[0., .5], gap_m=[.085, .04],
                        pads=[dict(body="left", vertices_m=[[.024, .007, .1]])])
        measured = deepcopy(expected)
        measured["gap_m"][0] = np.nextafter(.085, 0)
        measured["pads"][0]["vertices_m"][0][0] = np.nextafter(.024, 0)
        self.assertTrue(same_drive(measured, expected))
        for key, change in [("delay_s", .11), ("driver_rad", [.5, 0.]), ("gap_m", [.086, .04]),
                            ("pads", []), ("pads", [dict(body="right", vertices_m=[[.024, .007, .1]])])]:
            self.assertFalse(same_drive(measured | {key: change}, expected))

    def test_partial_independent_contact_audit_cannot_publish(self):
        from r2s_newton.workflows.native_gallery import check_evidence
        with TemporaryDirectory() as tmp:
            tests = Path(tmp)
            rows = [dict(body="pepper", frame=f) for f in (78, 112)]
            frozen = {"checks": rows}
            put(tests / "source_checks.json", frozen)
            for prefix in ("", "independent-"):
                put(tests / (prefix + "event-audit.json"),
                    dict(global_issues=[], checks=[r | {"issues": []} for r in rows]))
                put(tests / (prefix + "comparison.json"),
                    dict(events=[dict(event="release", verdict="match")]))
            check_evidence(tests, ["release"], frozen)
            put(tests / "independent-event-audit.json",
                dict(global_issues=[], checks=[rows[0] | {"issues": []}]))
            with self.assertRaisesRegex(ValueError, "both native runs"):
                check_evidence(tests, ["release"], frozen)

    def test_delayed_opening_holds_gap_then_tracks_requested_width_at_limited_speed(self):
        from r2s_newton.workflows.droid_opening import stroke
        gaps = stroke([.045, .047, .08, .08, .08, .08], .045, 10., .15, .1)
        np.testing.assert_allclose(gaps, [.045, .045, .045, .047, .052, .062, .072])

    def test_native_release_uses_current_pad_faces_and_respects_new_closing_action(self):
        from r2s_newton.opening_drive import OpeningDrive
        pad = lambda name: dict(body=name,vertices_m=[[0.,0.,0.]])
        drive = OpeningDrive(dict(delay_s=.15,speed_m_s=.1,base="base",driver_rad=[0,1],
                                  gap_m=[.08,0],pads=[pad("left"),pad("right")]),.1,["base","left","right"])
        poses = np.zeros((3,7))
        poses[:,6] = 1
        poses[1:,0] = [.023,-.02]
        goals = [.75]*4 + [0.]*4 + [.9]
        native = [drive.target(angle,lambda:poses) for angle in goals]
        self.assertEqual(native[:6],[.75]*6)
        self.assertAlmostEqual((1-native[6])*.08,.048)
        self.assertAlmostEqual((1-native[7])*.08,.058)
        self.assertEqual(native[8],.9)

    def test_wrist_lens_blockage_uses_the_visible_mount_geometry(self):
        from pxr import Usd, UsdGeom
        from r2s_newton.workflows.agibot_camera import housing_coverage
        stage = Usd.Stage.CreateInMemory()
        bracket = UsdGeom.Mesh.Define(stage,"/Wrist/camera_stand/plate")
        bracket.CreatePointsAttr([(-.1,-.1,.02),(.1,-.1,.02),(.1,.1,.02),(-.1,.1,.02)])
        bracket.CreateFaceVertexCountsAttr([3,3])
        bracket.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
        clear = np.eye(4)
        clear[2,3]=.04
        coverage = housing_coverage(stage,"/Wrist",dict(recorded=np.eye(4),vendor=clear),
                                    np.array([[40,0,20],[0,40,20],[0,0,1]]),[40,40])
        self.assertEqual(coverage["recorded"]["blocked_rays"],coverage["recorded"]["sampled_rays"])
        self.assertEqual(coverage["vendor"]["blocked_rays"],0)

    def test_metric_rectangular_table_keeps_its_board_height_and_supports(self):
        from r2s_newton.workflows.droid_tabletop import rectangular_support
        zero = [0,0,0]
        panel = dict(shape="box", size=[.5,.3,.01], offset_m=[0,0,-.01], rotation_rad=zero)
        table = dict(id="table", dynamic=False, position_m=[0,0,.3], rotation_rad=zero, parts=[panel])
        cup = dict(id="cup", dynamic=True, position_m=[0,0,.31], rotation_rad=zero,
                   parts=[dict(shape="cylinder",size=[.01,.01],offset_m=zero,rotation_rad=zero)])
        record = dict(asset="table",reference=table,reference_half_extents_m=[.5,.3],
                      fit_xyz_half_extents_yaw=[.04,.02,.3,.4,.27,.08])
        measured = rectangular_support(dict(table=table,cup=cup),record)
        self.assertEqual(measured["table"]["parts"][0]["size"],[.4,.27,.01])
        self.assertEqual(measured["table"]["parts"][0]["offset_m"][2],-.01)
        self.assertEqual(rectangular_support(measured,record),measured)
        with self.assertRaisesRegex(ValueError,"remove support"):
            rectangular_support(dict(table=table,cup=cup | {"position_m":[-.48,0,.31]}),record)

    def test_egodex_float32_camera_and_grasp_axis(self):
        from pxr import Usd, UsdGeom
        from r2s_newton.workflows.dual_posture import approached
        from r2s_newton.workflows.usd_scene import camera
        intrinsic = np.array([[481,0,315],[0,479,242],[0,0,1]],dtype=np.float32)
        stage = Usd.Stage.CreateInMemory()
        camera(stage,"/Camera",intrinsic,640,480)
        cam = UsdGeom.Camera.Get(stage,"/Camera")
        self.assertAlmostEqual(cam.GetHorizontalApertureOffsetAttr().Get(),5*18/481,places=6)
        poses = np.array([np.eye(4)])
        poses[0,:3,3] = [.4,.1,.8]
        source = {"motion":dict(left=poses, right=poses)}
        tilted = approached(source,1.)["motion"]["left"]
        np.testing.assert_array_equal(tilted[:,:3,1],poses[:,:3,1])
        np.testing.assert_array_equal(tilted[:,:3,3],poses[:,:3,3])
        np.testing.assert_allclose(np.linalg.det(tilted[0,:3,:3]),1.)
        np.testing.assert_array_equal(tilted[0,:3,2],[0,0,-1])

    def test_circle_fit_preserves_support_height_and_other_assets(self):
        from r2s_newton.workflows.droid_tabletop import apply_measurement
        table=dict(id="table",dynamic=False,position_m=[0.,0.,.1],rotation_rad=[0,0,0],
                   parts=[dict(shape="cylinder",size=[.4,.02],offset_m=[0,0,0],rotation_rad=[0,0,0])])
        cup=dict(id="cup",dynamic=True,position_m=[.1,0,.15],rotation_rad=[0,0,0],
                 parts=[dict(shape="cylinder",size=[.02,.03],offset_m=[0,0,0],rotation_rad=[0,0,0])])
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            put(root/"input.json",{})
            put(root/"camera_fits.json",{})
            record=dict(selected=True,source_fingerprint=digest({}),cameras_sha256=digest({}),
                        asset="table",part=0,height=.12,fitted_xy_radius_m=[.15,0,.45])
            put(root/"tabletop-calibration.json",record)
            before=dict(table=table,cup=cup)
            changed=apply_measurement(root,before)
            self.assertEqual(changed["table"]["position_m"],[.15,0,.1])
            self.assertEqual(changed["table"]["parts"][0]["size"],[.45,.02])
            self.assertEqual(changed["cup"],cup)
            self.assertEqual(before["table"]["position_m"],[0.,0.,.1])
            put(root/"tabletop-calibration.json",record|dict(fitted_xy_radius_m=[1.,0,.45]))
            self.assertEqual(apply_measurement(root,before),before)

    def test_preserve_kit_allocation_failure_without_charging_a_scene_repair(self):
        from r2s_newton.workflows.native_failure import runtime_detail,scene_failure
        from r2s_newton.workflows.native_recover import recoverable
        with TemporaryDirectory() as tmp:
            run=Path(tmp)
            out=run/"output"
            reason="Newton did not advance by 0.004166666666666667 s at physics step 2864"
            put(out/"failure.json",{"detail":reason})
            log=run/"replay.log"
            oom="Simulation step error: Failed to allocate 147456 bytes on device 'cuda:0'"
            log.write_text(f"PHYSICS_PROGRESS 2640/3168\n{oom}\nRuntimeError: {reason}\n")
            self.assertTrue(recoverable(runtime_detail(out)))
            self.assertIsNone(scene_failure(out))
            log.write_text(f"{oom}\nPHYSICS_PROGRESS 2640/3168\nRuntimeError: {reason}\n")
            self.assertEqual(runtime_detail(out),reason)
            self.assertFalse(recoverable(runtime_detail(out)))

    def test_ego_horizontal_placement_needs_independent_stationary_observations(self):
        from r2s_newton.workflows.egodex_landmarks import stationary_placement
        dims = np.array([640,480])
        intrinsic = np.array([[600,0,320],[0,600,240],[0,0,1]])
        down = np.diag([1,-1,-1])
        samples = []
        for i,x in enumerate([0.,.11,.055]):
            camera = np.array([x,0.,1.])
            def project(target):
                pixel = intrinsic @ down.T @ (np.array(target)-camera)
                return pixel[:2]/(pixel[2]*dims)
            samples.append((i,camera,down,intrinsic,project([.06,-.01,0]),project([0,0,0])))
        fit = stationary_placement(samples,dims,0)
        np.testing.assert_allclose(fit["shift_xy_m"],[.06,-.01])
        self.assertIsNone(stationary_placement(samples[:2],dims,0))
        # Moving the object in both tracks preserves the pixel improvement. It
        # invalidates the evidence for refining a stationary starting position.
        frame = samples[-1]
        moved = (*frame[:4],frame[4]+[.1,0],frame[5]+[.1,0])
        self.assertIsNone(stationary_placement([*samples[:-1],moved],dims,0))

    def test_numeric_review_ids_bind_exact_original_events_in_order(self):
        from r2s_newton.workflows.pipeline import check_review
        events = ["Pick up cup.", "Set cup down."]
        def review(ids):
            return dict(events=[dict(event_index=i,verdict="uncertain",evidence="Cup occluded.") for i in ids],
                        replacements=[],oracle_adjustment={})
        result = review([0,1])
        check_review(result,events,{},"droid")
        self.assertEqual([r["event"] for r in result["events"]],events)
        for ids in ([0,0],[1,0],[False,1],[0]):
            with self.assertRaises(ValueError):
                check_review(review(ids),events,{},"droid")

    def test_translucent_part_reaches_composed_surface_and_keeps_physics(self):
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
        from r2s_newton.workflows.usd_assets import missing_opacity_bindings, write_asset
        from r2s_newton.workflows.scene import make_body
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            part = dict(shape="sphere",size=[.04],rgb=[.8,.9,.8],density=2400,
                        friction=[.35,.005,.001],offset_m=[0,0,0],rotation_rad=[0,0,0])
            asset = dict(id="lid",dynamic=True,parts=[dict(part,opacity=.22),part],
                         position_m=[0,0,0],rotation_rad=[0,0,0])
            write_asset(folder,asset)
            scene = Usd.Stage.CreateNew(str(folder/"scene.usda"))
            node = UsdGeom.Xform.Define(scene,"/World/Assets/lid")
            node.GetPrim().GetReferences().AddReference("./lid.usda")
            scene.GetRootLayer().Save()
            self.assertEqual(missing_opacity_bindings(folder,{"lid":asset}),[])
            glass = scene.GetPrimAtPath("/World/Assets/lid/part_0")
            self.assertTrue(glass.HasAPI(UsdPhysics.CollisionAPI))
            mat = UsdShade.MaterialBindingAPI(glass).ComputeBoundMaterial("physics")[0]
            self.assertAlmostEqual(UsdPhysics.MaterialAPI(mat).GetStaticFrictionAttr().Get(),.35)
            self.assertAlmostEqual(UsdPhysics.MassAPI(glass).GetDensityAttr().Get(),2400.)
            shell = scene.GetPrimAtPath("/World/Assets/lid/part_1")
            self.assertFalse(UsdShade.MaterialBindingAPI(shell).ComputeBoundMaterial()[0])
            self.assertIn("0.22",make_body(asset).find("geom").get("rgba"))
            with self.assertRaises(ValueError):
                make_body(dict(asset,parts=[dict(part,opacity=2)]))

    def test_repair_history_uses_measured_assets_and_prior_contact(self):
        from r2s_newton.workflows.native_review import previous_trial
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior = root/"round-01"
            put(prior/"solution/asset-specs.json", {"cup": 2, "wall": 3})
            put(prior/"output/source/asset-specs.json", {"cup": 1, "wall": 3})
            pair = {"shapes":["wall","left_arm"], "penetration_m": .08}
            put(prior/"event-audit.json", dict(max_penetration_m=.08, worst_contact=pair,
                checks=[{"issues":[]},{"issues":["contact missing"]}]))
            history = previous_trial(root, 2, {"cup": 2, "wall": 3})
            self.assertEqual(history["changed_assets"], ["cup"])
            self.assertEqual(history["worst_contact"], pair)
            self.assertEqual(history["rows_with_discrepancies"], 1)
            self.assertIsNone(previous_trial(root, 1, {}))

    def test_source_ray_reports_the_first_physical_box_on_the_segment(self):
        from r2s_newton.workflows.asset_sightlines import blocked_source_rays
        def box(x,y):
            part=dict(shape="box",rotation_rad=[0,0,0],offset_m=[0,0,0],size=[.1,.3,.2])
            return dict(dynamic=False,position_m=[x,y,0],rotation_rad=[0,0,0],parts=[part])
        assets={"target":box(.5,0),"behind":box(3,0),"off_axis":box(.4,1),
                "far":box(1.5,0),"front":box(.8,0)}
        row=dict(frame=3,body="target",silhouette_xyz_m=[2,0,0])
        found=blocked_source_rays(assets,[row],{"camera":[0,0,0]})
        self.assertEqual(found[0]["blocking_asset"],"front")
        self.assertEqual(found[0]["entry_xyz_m"],[.7,0,0])
        self.assertEqual(blocked_source_rays({"behind":assets["behind"]},[row],{"camera":[0,0,0]}),[])

    def test_native_pinch_tracking_uses_both_measured_finger_bodies(self):
        from r2s_newton.workflows.egodex_landmarks import native_pinch_tracking
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            put(root/"fit.json",dict(registration_R=np.eye(3).tolist(),registration_t_m=[0,0,0]))
            paths=[f"/World/{s}Franka/panda_{f}finger" for s in ("Left","Right") for f in ("left","right")]
            poses=np.zeros((2,4,7))
            poses[:,:,6]=1
            poses[:,:,1]=[.02,-.02,.01,-.01]
            poses[1,:2,0]=.1
            np.savez(root/"bodies.npz",body_paths=paths,positions_rotations_xyzw=poses,fps=30)
            pinches=np.stack([np.eye(4),np.eye(4)])
            pinches[:,2,3]=.0445
            motion={s:pinches for s in ("left","right")}
            motion.update(left_width=[.04,.04],right_width=[.02,.02])
            points=[dict(hand="left",frame=1)]
            report=native_pinch_tracking(dict(frames=2,fps=30,motion=motion),root/"fit.json",root/"bodies.npz",points)
            self.assertEqual(report["right"]["peak_m"],0.)
            self.assertEqual(points[0]["native_minus_source_pinch_xyz_m"],[.1,0.,0.])
            self.assertEqual(points[0]["native_pad_separation_m"],.04)

    def test_failed_prefix_uses_completed_control_intervals(self):
        from r2s_newton.partial_replay import save_prefix
        from r2s_newton.workflows.native_failure import finite_prefix
        def sample(step):
            return np.full((1,7),step*.02),np.zeros((1,6)),np.array([step]),np.array([0]),np.zeros((1,1,3))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            put(root/"task_spec.json",{"robots":[{"dofs":["joint"],"path":"/Robot","initial":[0]}]})
            save_prefix(root,sample(0),[sample(i) for i in range(1,6)],2,.01,["cup"],
                        np.array([[2],[4],[6]]),{})
            report=finite_prefix(root,root,{"family":"egodex"},[])
            self.assertEqual(report["last_complete_source_frame"],2)
            self.assertAlmostEqual(report["last_finite_time_s"],.05)
            self.assertEqual(report["tracking"]["p95_absolute_joint_error"],{"/Robot/joint":0})
            self.assertEqual(report["object_motion"]["cup"]["first_frame_over_5cm"],1)
            self.assertFalse((root/"physics.json").exists())
            save_prefix(root,sample(0),[],2,.01,["cup"],np.array([[2]]),{})
            initial=finite_prefix(root,root,{"family":"egodex"},[])
            self.assertEqual(initial["last_complete_source_frame"],0)
            self.assertEqual(initial["last_finite_time_s"],0.)
            self.assertEqual(initial["object_motion"],{})

    def test_camera_mount_selection_uses_distinct_heldout_frames(self):
        from r2s_newton.workflows.agibot_camera import visual_fit
        rows=[dict(frame=i,vendor=.045,recorded=.012) for i in range(6)]
        self.assertTrue(visual_fit(rows)[0])
        self.assertFalse(visual_fit([rows[0]]*8)[0])
        self.assertFalse(visual_fit([r|{"recorded":.09} if r["frame"]%2 else r for r in rows])[0])

    def test_numerical_repair_preserves_contact_response_and_source_clock(self):
        from r2s_newton.workflows.native_run import refinement_substeps
        from r2s_newton.contract import contact_time_constant
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for n,substeps in [(1,1),(2,2),(3,4)]:
                folder=root/f"round-{n:02d}"
                put(folder/"solution/task_spec.json",{"solver_substeps":substeps})
                put(folder/"failed-physics.json",{"runtime":"Non-finite GPU state"})
            self.assertEqual([refinement_substeps(root/f"round-{n:02d}") for n in range(1,5)],[1,2,4,4])
            base=dict(physics_hz=240,solver_substeps=1,preset="grasp")
            self.assertEqual(contact_time_constant(base),contact_time_constant(base|{"solver_substeps":4,"grasp_contact_time_s":2/240}))
            with self.assertRaises(ValueError):
                contact_time_constant(base|{"grasp_contact_time_s":.001})

    def test_native_oracle_applies_only_allowed_changes(self):
        from r2s_newton.workflows.native_failure import candidate_edits, merge_adjustment, repair_fields
        proposal = {"replacements": [{"id": "table"}],
                    "oracle_adjustment": {"registration_offset_m": [.02, 0, 0], "jaw_scale": .95, "gamma": 2}}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            round_dir = root / "round-04"
            round_dir.mkdir()
            edited = candidate_edits(proposal, "agibot", root, 4)
            self.assertEqual(edited["replacements"], proposal["replacements"])
            self.assertEqual(edited["oracle_adjustment"], {"jaw_scale": .95})
            receipt, = (round_dir / "ignored-oracle-fields").glob("*.json")
            self.assertEqual(json.loads(receipt.read_text()), {"registration_offset_m": [.02, 0, 0], "gamma": 2})
            edited = candidate_edits(proposal, "egodex", root, 4)
            self.assertEqual(edited["oracle_adjustment"], {"registration_offset_m": [.02, 0, 0], "jaw_scale": .95})
            self.assertEqual(merge_adjustment(edited["oracle_adjustment"], {"jaw_scale": 1}),
                             {"registration_offset_m": [.02, 0, 0]})
            self.assertIn("jaw_scale", repair_fields("droid", root))
            put(root / "refinement-evidence.json", {"lock_recorded_controls": True})
            self.assertIn("oracle_adjustment: {}", repair_fields("droid", root))
            self.assertNotIn("jaw_scale", repair_fields("droid", root))
            self.assertEqual(candidate_edits(proposal, "droid", root, 4)["oracle_adjustment"], {})
            with self.assertRaises(ValueError):
                merge_adjustment({}, {"jaw_scale": 2})

    def test_egodex_visibility_preserves_frozen_intrinsics(self):
        from r2s_newton.workflows.egodex_visibility import camera_rays
        intrinsic = np.array([[600., 0., 320.], [0., 405., 180.], [0., 0., 1.]])
        source = {"width": 640, "height": 360, "motion": {"intrinsic": intrinsic}}
        rays = camera_rays(source, 3, 3)
        self.assertEqual(rays.shape, (9, 3))
        np.testing.assert_allclose(rays[4], [0., 0., -1.], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.)
        np.testing.assert_array_equal(rays, camera_rays(source | {"motion": {"intrinsic": intrinsic[None, ...]}}, 3, 3))

    def test_contact_capacity_uses_prior_trials_only(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for n,peak in [(1,5229),(2,9900)]:
                folder=root/f"round-{n:02d}"
                folder.mkdir()
                (folder/"replay-a.log").write_text(f"Number of Newton contacts ({peak}) exceeded MJWarp limit (4096).")
            self.assertEqual(contact_budget(root/"round-01",4096),4096)
            self.assertEqual(contact_budget(root/"round-02",4096),8192)

    def test_disc_intersection_uses_axial_depth(self):
        zero=[0,0,0]
        def disc(name,z,radius,half,moving):
            part=dict(shape="cylinder",size=[radius,half],offset_m=zero,rotation_rad=zero)
            return dict(id=name,parts=[part],dynamic=moving,position_m=[0,0,z],rotation_rad=zero)
        stove=disc("burner",.140,.064,.0015,False)
        pot=disc("pot",.1405,.083,.0035,True)
        self.assertEqual(initial_support_overlaps({"a":stove,"b":pot})[0]["overlap_m"],.0045)
        pot["position_m"][2]+=.007
        self.assertFalse(initial_support_overlaps({"a":stove,"b":pot}))

    def test_stereo_adjustment_uses_previous_pose_and_preserves_support_height(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            eye=np.array([.5,0,0])
            rot=Rotation.from_euler("x",180,degrees=True).as_matrix()
            q=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]].tolist()
            fits={}
            for x,v in zip((0.,1.),droid.VIEWS[:2]):
                fits[v]=dict(status="fit",pos=[x,0,-1.],quat=q,fovy=90.)
            put(root/"camera_fits.json",fits)
            dims=np.array([320.,180.])
            def pixel(v,xyz):
                rel=rot.T@(xyz-np.array(fits[v]["pos"]))
                return ((np.array([rel[0],-rel[1]])/(-rel[2])*90+dims/2)/dims).tolist()
            measured=eye+[.04,-.015,0]
            real=dict(frame=0,body="ring",hand="right",observations=[dict(view=v,center=pixel(v,measured)) for v in fits])
            sim=dict(frame=0,body="ring",views={v:dict(center=pixel(v,eye)) for v in fits})
            put(root/"source_checks.json",dict(checks=[real]))
            put(root/"round-01/sim-observations.json",dict(rows=[sim]))
            old=dict(position_m=[.50,0,.025],rotation_rad=[0,0,0],dynamic=True,parts=[])
            put(root/"assets/ring.json",old)
            revised=old|dict(position_m=[.51,.01,.027])
            correction=droid.register_start_positions(root,root/"round-01",dict(width=320,height=180),{"ring":revised})
            np.testing.assert_allclose(correction["ring"]["new_xyz_m"],[.54,-.015,.027],atol=1e-4)
            fits[droid.VIEWS[0]]["status"]="heldout_residual"
            put(root/"camera_fits.json",fits)
            self.assertFalse(droid.register_start_positions(root,root/"round-01",dict(width=320,height=180),{"ring":revised}))

    def test_interrupted_astra_index_preserves_per_attempt_charge(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            trial=root/"astra/attempt-01"
            archive=trial/"astra_trajectory"
            put(archive/"0001.request.json",{})
            put(archive/"0001.response.json",dict(usage=dict(input_tokens=10,output_tokens=20),
                output=[dict(type="reasoning",encrypted_content="opaque",summary=[])]))
            put(trial/"action.json",dict(response="0001"))
            rate=dict(input=1,cached_input=.5,output=1)
            row=scene_cost(root,rate,rate)
            attempt=row["attempt_breakdown"][0]
            self.assertAlmostEqual(attempt["cost"],30e-6)
            self.assertAlmostEqual(row["stages"]["astra"]["cny"],attempt["cost"])
            self.assertTrue(attempt["encrypted"])
            self.assertFalse(attempt["summary"])

    def test_same_action_replayed_on_final_scene_only_charges_generation_once(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            final=root/"delivery/solution"
            put(final/"task_spec.json",{})
            put(root/"delivery/manifest.json",dict(status="accepted",independent_replay=True,scene="solution/task_spec.json"))
            usage=dict(input_tokens=15,output_tokens=5)
            original=root/"astra/attempt-01"
            sample=original/"astra_trajectory"
            put(original/"action.json",dict(response="0001"))
            put(sample/"0001.request.json",{})
            put(sample/"0001.response.json",dict(usage=usage))
            put(sample/"index.jsonl",dict(n=1,usage=usage,status=200))
            for name in ("astra","astra-delivery"):
                trial=root/name/"attempt-01"
                put(trial/"usage/one.json",dict(usage=usage,status="completed"))
                put(trial/"result.json",dict(passed=True,execution=True,full_decode=True))
                put(root/name/"status.json",dict(status="passed"))
            put(root/"astra/binding.json",dict(program_sha256="old"))
            put(root/"astra-delivery/binding.json",dict(program_sha256=digest(inventory(final))))
            rate=dict(input=1,cached_input=.5,output=1)
            self.assertEqual(scene_cost(root,rate,rate)["retained"],0)
            from unittest.mock import patch
            with patch("r2s_newton.workflows.native_gallery.qualified",return_value={"status":"accepted"}):
                self.assertEqual(scene_cost(root,rate,rate)["retained"],0)
                put(root/"astra-delivery/attempt-01/output/physics.json", dict(finite=True,steps=240))
                row=scene_cost(root,rate,rate)
            self.assertEqual((row["retained"],row["attempts"]),(1,1))
            self.assertEqual(row["stages"]["astra"]["known"],1)
            self.assertEqual(row["stages"]["rollout_review"]["known"],2)
            self.assertAlmostEqual(row["attempt_breakdown"][0]["cost"],60e-6)

    def test_round_cost_excludes_later_receipts_and_nets_partial_spend(self):
        from r2s_newton.workflows.native_cost import estimate_rounds
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rate = dict(input=1_000_000, cached_input=1_000_000, output=0)
            for number, tokens in [(None, 7), (1, 10), (2, 6), (3, 2), (4, 100)]:
                put(root / f"usage/{number}.json", {
                    "stage": "oracle", "round_index": number, "status": "ok",
                    "usage": {"input_tokens": tokens, "output_tokens": 0},
                })
            for number in (1, 2, 4):
                put(root / f"round-{number:02d}/failed-physics.json", {})
            result = scene_cost(root, rate, rate, through_round=3)
            self.assertEqual(result["stages"]["oracle"]["cny"], 25)
            self.assertEqual(result["completed_rounds"], {1, 2})
            self.assertEqual(estimate_rounds([result], 3), (1, 4))
            result.update(accepted=1, native_round=2)
            self.assertEqual(estimate_rounds([result], 3), (0, 0))

    def test_render_retry_requires_identical_solver_evidence_and_program(self):
        from r2s_newton.render_checkpoint import find_program, restore, seal
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            solution=root/"solution"
            put(solution/"task_spec.json",{"steps":10})
            old=root/"failed-output-1"
            for f in ("robot_trajectory.npz","render_trajectory.npz","scene.usda","assembly.usda"):
                put(old/f,{})
            task=dict(steps=10,settle_steps=0,physics_hz=240,solver_substeps=1,preset="default")
            manifest=dict(key="first",inputs=dict(program=inventory(solution),twin_fingerprint="source",task=task))
            put(root/"compiled-first/manifest.json",manifest)
            seal(old,dict(compiled_key="first",steps=10,solver_samples=10,finite=True))
            # Failed and partial video artifacts are never copied into an evidence retry.
            put(old/"failure.json",{"detail":"RTX renderer temporarily unavailable"})
            (old/"view.mp4").write_bytes(b"partial video")
            program,original=find_program(root,solution,"source")
            self.assertEqual((program,original),(root/"compiled-first",old))
            result=root/"output"
            self.assertEqual(restore(old,result,manifest)["steps"],10)
            self.assertFalse((result/"view.mp4").exists())
            self.assertFalse((result/"physics.json").exists())
            put(old/"robot_trajectory.npz",{"altered":True})
            with self.assertRaisesRegex(ValueError,"changed"):
                restore(old,root/"broken",manifest)
            put(solution/"task_spec.json",{"steps":20})
            self.assertEqual(find_program(root,solution,"source"),(None,None))

    def test_recover_interrupted_capture_only_for_its_frozen_program(self):
        from r2s_newton.workflows.native_recover import interrupted_native_render
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            solution = run / "solution"
            put(solution / "task_spec.json", {"steps": 10})
            adapter = "1234567890abcd"
            put(run / f"compiled-{adapter}/manifest.json", {
                "key": "program",
                "inputs": {"program": inventory(solution), "twin_fingerprint": "source",
                           "adapter_hash": adapter + "rest"},
            })
            put(run / "output/render-checkpoint.json", {"compiled_key": "program"})
            log = run / f"replay-{adapter}.log"
            log.write_text("RENDER_PROGRESS 120/360\nTerminated\nThere was an error running python\n")
            self.assertTrue(interrupted_native_render(run, "source"))
            self.assertFalse(interrupted_native_render(run, "different-source"))
            log.rename(run / "replay-other.log")
            self.assertFalse(interrupted_native_render(run, "source"))
            (run / "replay-other.log").rename(log)
            put(run / "output/physics.json", {})
            self.assertFalse(interrupted_native_render(run, "source"))

    def test_recover_legacy_rejected_edit_requires_measured_round_evidence(self):
        from r2s_newton.workflows.native_recover import rejected_native_edit
        error = "ValueError: next-candidate: invalid model response after 2 attempts: Recorded robot source frame is fixed"
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            put(run / "solution/task_spec.json", {})
            self.assertFalse(rejected_native_edit(run, error))
            put(run / "output/physics.json", {"compiled_key": "program"})
            self.assertTrue(rejected_native_edit(run, error))
            self.assertFalse(rejected_native_edit(run, error.replace("next-candidate", "source_checks")))
            self.assertFalse(rejected_native_edit(run, error.replace("Recorded robot source frame is fixed", "No source-supported edit")))
            runtime = error.replace("next-candidate", "runtime-repair").replace(
                "Recorded robot source frame is fixed", "Invalid oracle calibration keys")
            self.assertFalse(rejected_native_edit(run, runtime))
            put(run / "output/failure.json", {"detail": "Runtime failure"})
            self.assertTrue(rejected_native_edit(run, runtime))

    def test_recover_interrupted_astra_replay_from_paid_response(self):
        from r2s_newton.workflows.native_recover import interrupted_astra_replay
        with TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            put(attempt / "solution/task_spec.json", {})
            log = attempt / "replay.log"
            log.write_text("RENDER_PROGRESS 120/360\nThere was an error running python\nTerminated\n")
            self.assertFalse(interrupted_astra_replay(attempt))
            put(attempt / "action.json", {"response": "0001"})
            response = attempt / "astra_trajectory/0001.response.json"
            put(response, {"status": "failed"})
            self.assertFalse(interrupted_astra_replay(attempt))
            put(response, {"status": "completed"})
            self.assertTrue(interrupted_astra_replay(attempt))
            put(attempt / "output/physics.json", {})
            self.assertFalse(interrupted_astra_replay(attempt))

    def test_g1_inverse_encoder_uses_independent_open_and_closed_endpoints(self):
        from r2s_newton.workflows.agibot_gripper import CLOSED, OPEN, driver_positions
        encoders=np.stack([OPEN-2,OPEN,(OPEN+CLOSED)/2,CLOSED,CLOSED+2])
        np.testing.assert_allclose(driver_positions(encoders),[[1,1],[1,1],[.5,.5],[0,0],[0,0]])
        np.testing.assert_allclose(driver_positions(encoders,.8)[2],[.4,.4])
        with self.assertRaises(ValueError):
            driver_positions([[float("nan"),35]])

    def test_agibot_interval_action_can_keep_driving_against_an_obstacle(self):
        import h5py
        from unittest.mock import patch
        from r2s_newton.workflows.agibot_gripper import OPEN, CLOSED, compare_encoders, measured
        with TemporaryDirectory() as folder:
            root=Path(folder)
            source={"videos":{"head":root/"head.mp4"}}
            with h5py.File(root/"aux_state.h5","w") as file:
                file["state/effector/position"]=np.stack([OPEN,(OPEN+CLOSED)/2,(OPEN+CLOSED)/2])
                file["action/effector/position"]=[[1.,0.],[1.,.5],[0.,1.]]
            with patch("r2s_newton.workflows.agibot_gripper.initial_linkage",return_value={}):
                q,fit,_=measured(None,source,np.zeros((3,4)),.8)
            np.testing.assert_allclose(q[:,-2:],[[1.,1.],[0.,.8],[0.,.4]])
            self.assertEqual(fit["gripper_control_source"],"action/effector/position")
            event=compare_encoders(source,q[:,-2:],[{"frame":2}])["events"][0]
            np.testing.assert_allclose(event["observed"],[.5,.5])
            np.testing.assert_allclose(event["simulated"],[0.,.4])

    def test_agibot_triangulation_requires_consistent_forward_rays(self):
        from r2s_newton.workflows.agibot_landmarks import triangulate
        dimensions = np.array([320, 240])
        intrinsic = np.array([[200, 0, 160], [0, 200, 120], [0, 0, 1]])
        cameras = {}
        observations = {}
        xyz = np.array([0.1, 0.02, 1.0])
        for i, x in enumerate([-.25, 0., .3]):
            pose = np.eye(4)
            pose[0, 3] = x
            cameras[i] = intrinsic, pose
            pixel = intrinsic @ (xyz - pose[:3, 3])
            observations[i] = pixel[:2] / pixel[2] / dimensions
        fit = triangulate(cameras, observations, dimensions)
        np.testing.assert_allclose(fit["silhouette_xyz_m"], xyz)
        self.assertIsNone(triangulate(cameras, {0: observations[0]}, dimensions))
        self.assertIsNone(triangulate(cameras, observations | {1: [1., 0.]}, dimensions))
        reversed_views = {i: [1 - p[0], 1 - p[1]] for i, p in observations.items()}
        self.assertIsNone(triangulate(cameras, reversed_views, dimensions))

    def test_compound_ring_checks_each_lobe_over_the_tray(self):
        zero = [0., 0., 0.]
        tray = dict(id="tray", position_m=[0., .047, .006], rotation_rad=zero, dynamic=False,
                    parts=[dict(shape="box", size=[.15, .128, .006], rotation_rad=zero, offset_m=zero)])
        ring = dict(id="ring", position_m=[0., -.0954, .013], rotation_rad=zero, dynamic=True,
                    parts=[dict(shape="ellipsoid", size=[.012, .015, .013], rotation_rad=zero, offset_m=[0,y,0])
                           for y in [-.034, .034]])
        hit, = initial_support_overlaps(dict(tray=tray, ring=ring))
        self.assertEqual((hit["part"], hit["support"], hit["overlap_m"]), (1, "tray", .012))
        tray["position_m"][1] += .0372
        self.assertFalse(initial_support_overlaps(dict(tray=tray, ring=ring)))

    def test_gravity_compensation_matches_inverse_statics_and_respects_motor_limits(self):
        import mujoco as mj
        from r2s_newton.replay_runtime import ArmGravityCompensation
        model = mj.MjModel.from_xml_string("""<mujoco><worldbody><body><joint name="arm" axis="0 1 0"
            actuatorfrcrange="-2 2"/><geom type="capsule" fromto="0 0 0 1 0 0" size=".04" mass="1"/>
            </body></worldbody></mujoco>""")
        spec = dict(dofs=["arm"], gravity_compensation_dofs=["arm"], stiffnesses=[100.], max_forces=[2.])
        gravity = ArmGravityCompensation(model,["arm"],spec)
        data = mj.MjData(model)
        for angle in (0., 1.4, 2.85):
            data.qpos[:] = angle
            mj.mj_forward(model,data)
            torque = gravity.torque(np.array([angle]))
            np.testing.assert_allclose(torque,np.clip(data.qfrc_bias,-2,2),atol=1e-7)

    def test_gravity_uses_the_joint_names_of_each_robot(self):
        import mujoco as mj
        from r2s_newton.replay_runtime import ArmGravityCompensation
        paths = ["/World/LeftFranka", "/World/RightFranka", "/World/Franka"]
        joints = ["_World_LeftFranka_panda_hand_finger_joint", "_World_RightFranka_panda_hand_finger_joint",
                  "_World_Franka_Joints_finger_joint", "_World_Franka_Joints_outer_finger_joint"]
        links = [f'<body><joint name="{name}" axis="0 1 0" actuatorfrcrange="-8 8"/>'
                 '<geom type="capsule" fromto="0 0 0 1 0 0" size=".04" mass="1"/></body>' for name in joints]
        model = mj.MjModel.from_xml_string("<mujoco><worldbody>"+"".join(links)+"</worldbody></mujoco>")
        for i, path in enumerate(paths):
            spec = dict(path=path, dofs=["finger_joint"], gravity_compensation_dofs=["finger_joint"],
                        stiffnesses=[100.], max_forces=[8.])
            controller = ArmGravityCompensation(model, spec["dofs"], spec)
            self.assertEqual(controller.qpos.tolist(), [model.joint(joints[i]).qposadr[0]])

    def test_astra_final_check_uses_the_executed_attempts_scene(self):
        from r2s_newton.workflows.astra_rollout import final_replay_needed
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            put(root/"delivery/manifest.json",dict(status="accepted"))
            put(root/"delivery/solution/task_spec.json",dict(steps=100))
            new=digest(inventory(root/"delivery/solution"))
            put(root/"astra/binding.json",dict(program_sha256="original"))
            put(root/"astra/status.json",dict(status="passed",attempt=2))
            self.assertTrue(final_replay_needed(root))
            put(root/"astra/attempt-02/scene-binding.json",dict(program_sha256=new))
            self.assertFalse(final_replay_needed(root))

    def test_egodex_contact_uses_tracked_hand_only_when_the_real_annotation_agrees(self):
        from r2s_newton.workflows.egodex_landmarks import contact_landmarks
        frame=np.eye(4)[None,:,:]
        hand=frame.copy()
        hand[0,:3,3]=[0.,0.,1.]
        source=dict(width=320,height=180,motion=dict(camera=frame,right=hand,
                    intrinsic=np.array([[100.,0.,160.],[0.,100.,90.],[0.,0.,1.]])))
        row=dict(frame=0,hand="right",body="cup",
                 observations=[dict(view="ego",pinch_side="right",pinch=[.5,.5])])
        with TemporaryDirectory() as tmp:
            fit=Path(tmp)/"fit.json"
            put(fit,dict(registration_R=np.eye(3).tolist(),registration_t_m=[.3,0.,0.]))
            match,=contact_landmarks(source,[row],fit)
            self.assertEqual(match["observed_pinch_stage_m"],[.3,0.,1.])
            row["observations"][0]["pinch"]=[.05,.05]
            self.assertFalse(contact_landmarks(source,[row],fit))

    def test_source_pinch_distance_uses_the_corresponding_physics_sample(self):
        from r2s_newton.workflows.egodex_landmarks import compare_to_native
        record=[dict(frame=1,body="lid",observed_pinch_stage_m=[0,0,.2])]
        asset=dict(parts=[dict(shape="ellipsoid",size=[.03,.03,.01],rotation_rad=[0.,0.,0.],offset_m=[0.,0.,0.])])
        poses=np.array([[[0,0,0,1,0,0,0]],[[0,0,.15,1,0,0,0]]],dtype=float)
        result,=compare_to_native(record,{"lid":asset},["lid"],poses,2)
        self.assertEqual(result["distance_to_native_solid_m"],.04)
        self.assertEqual(result["pinch_to_native_solid_xyz_m"],[0.,0.,-.04])
