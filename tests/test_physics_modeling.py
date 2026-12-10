from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from r2s_newton.workflows.native_review import hinge_repair_evidence
from r2s_newton.workflows.particle_asset_repair import cloth_geometry_revisions, propose_revision, radial_resize, revision
from r2s_newton.workflows.physics_candidates import diagnostic_score, hinge_review, stage_particle_assets
from r2s_newton.workflows.physics_modeling import validate_asset, validate_observations
from r2s_newton.workflows.scene_particle_setup import configure
from r2s_newton.workflows.usd_assets import asset_bounds, set_hinge_world_frame, set_pose, write_asset
from r2s_newton.contract import digest, read_json, write_json


PART = dict(shape="box", size=[.05, .03, .02], offset_m=[0, 0, 0], rotation_rad=[0, 0, 0], rgb=[.4, .5, .6])


def asset(name, physics, parts=None):
    return dict(id=name, position_m=[.3, .4, .5], rotation_rad=[0, 0, .4], dynamic=True,
                parts=parts or [], physics=physics)


def hinge():
    return asset("lid", dict(kind="hinge", moving_parts=[1], axis=[0, 1, 0],
                             pivot_m=[.03, 0, 0], limits_deg=[0, 100]),
                 [PART, PART | dict(offset_m=[.08, 0, 0], opacity=.4)])


def cloth():
    return asset("cloth", dict(kind="deformable", vertices_m=[[0, 0, 0], [.1, 0, 0], [0, .1, 0]],
                               triangles=[[0, 1, 2]], pins=[0], parameters=dict(
                                   areal_density_kg_m2=.2, stretch=1400, bend=.001, damping=0, particle_radius_m=.002)))


def fluid():
    return asset("water", dict(kind="fluid", container="bottle", receiver="cup",
                               fill_min_m=[0, 0, 0], fill_max_m=[.05, .05, .04],
                               parameters=dict(initial_volume_ml=100, density_kg_m3=1000,
                                               viscosity_pa_s=.001, particle_spacing_m=.01)))


class PhysicsModelingTest(TestCase):
    def test_hinge_initial_projection_precedes_missing_contact_in_repair_routing(self):
        views = ["front", "side"]
        checks = [{"body": "lid", "frame": 0, "hand": "none", "observations": [
            {"view": view, "center": [.5, .5]} for view in views]},
            {"body": "lid", "frame": 2, "hand": "right", "observations": []}]
        measured = [{"views": {"front": {"center": None}, "side": {"center": [.8, .5]}}}, {}]
        roles = {"objects": {"lid": "/lid"}, "fingers": {"right": ["/pad"]}}
        spec = {"physics_hz": 100, "control_stride": 10, "evidence": {
            "contact_sensors": ["/lid"], "contact_filters": ["/pad"]}}
        force = np.zeros((31, 1, 1, 3))
        def report():
            return hinge_repair_evidence("lid", checks, measured, np.array([100, 100]), force, spec, roles)
        self.assertEqual(report()["repair_priority"], "register_initial_link_against_source")
        for view in views:
            measured[0]["views"][view]["center"] = [.5, .5]
        self.assertEqual(report()["repair_priority"], "restore_contact_at_source_event")
        force[20, 0, 0, 0] = 1.
        self.assertIsNone(report()["repair_priority"])

    def test_cloth_geometry_regression_reuses_folded_pose_without_changing_material_rest_mesh(self):
        spec = cloth()
        spec["physics"]["initial_vertices_m"] = [[0,0,0], [.1,0,0], [0,0,.1]]
        fixture = asset("table", {}, [PART])|{"dynamic":False}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"assets").mkdir()
            output = root/"round-01/output/source"
            output.mkdir(parents=True)
            write_json(root/"input.json",{"id":"test"})
            write_json(root/"assets/cloth.json",spec)
            write_json(output/"particle-scene.json",{"particles":[{"name":"cloth"}]})
            decision = propose_revision(root,root,{"round":1,"assessment":{}},{},
                                       ("cloth",{"action":"geometry","frame":0,"view":"source"}))
            key = decision["overrides"]["asset_revisions"]["cloth"]
            repaired = revision(root,"cloth",key)
            self.assertEqual(cloth_geometry_revisions(root,"cloth",[decision]),0)
            self.assertIsNone(propose_revision(root,root,{"round":1,"assessment":{}},decision["overrides"],
                                              ("cloth",{"action":"geometry","frame":0,"view":"source"})))
            configure(root,root,{"cloth":repaired,"table":fixture},["cloth"],{"cloth":"table"},subdivisions=1)
            record, = read_json(root/"particle-scene.json")["particles"]
            self.assertTrue(record["separate_rest_shape"])
            self.assertEqual(len(record["initial_xyz"]),len(record["rest_xyz"]))
            self.assertAlmostEqual(np.ptp(np.array(record["initial_xyz"])[:,2]),.1)
            self.assertAlmostEqual(np.ptp(np.array(record["rest_xyz"])[:,2]),0.)
            self.assertEqual(read_json(root/"assets/cloth.json"),spec)

    def test_folded_cloth_material_binds_to_its_sealed_rest_mesh(self):
        textile = cloth()
        textile["physics"]["initial_vertices_m"] = [[0,0,0],[.1,0,0],[0,0,.1]]
        table = asset("table", {}, [PART]) | {"dynamic":False}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            material = root/"material-candidates"/"reviewed"/"cloth"
            material.mkdir(parents=True)
            write_json(material/"material.json", {"uv_reference":"rest_xyz"})
            proof = material/"source-provenance.json"
            write_json(proof, {"rest_mesh_sha256":digest(textile["physics"]["vertices_m"])})
            for name in ("albedo.png","normal.png","roughness.png"):
                (material/name).write_bytes(b"texture fixture")
            options = {"appearance_candidates":{"cloth":"reviewed"}}
            assets = {"cloth":textile,"table":table}
            configure(root,root,assets,["cloth"],{"cloth":"table"},cloth_discretization=options)
            record, = read_json(root/"particle-scene.json")["particles"]
            self.assertEqual(record["render_uv_reference_xyz"],record["rest_xyz"])
            self.assertNotEqual(record["initial_xyz"],record["rest_xyz"])
            write_json(proof, {"rest_mesh_sha256":"unrelated"})
            with self.assertRaisesRegex(ValueError,"material candidate needs provenance"):
                configure(root,root,assets,["cloth"],{"cloth":"table"},cloth_discretization=options)

    def test_vessel_repair_preserves_seated_height_and_rim_part_order(self):
        cup = asset("cup",{},[PART,dict(shape="capsule",size=[.003,.017],offset_m=[.05,0,.02],
                                       rotation_rad=[np.pi/2,0,0],rgb=[.4,.5,.6])])
        original = asset_bounds(cup)
        patched = radial_resize(cup,1.05,[.003,0.])
        bounds = asset_bounds(patched)
        self.assertEqual([p["shape"] for p in patched["parts"]],["box","capsule"])
        self.assertAlmostEqual(original[0][2],bounds[0][2])
        self.assertGreater(bounds[1][0]-bounds[0][0],original[1][0]-original[0][0])

    def test_full_trace_release_rejects_drop_before_source_window(self):
        from r2s_newton.workflows.native_review import release_evidence

        row = dict(body="lid", release=dict(hand="right", search_from_frame=0, window=[6, 7]))
        roles = dict(objects={"lid": "/Lid"}, fingers={"right": ["/Finger"]})
        force = np.zeros((101, 1, 1, 3))
        force[5:30, 0, 0, 0] = .1
        force[60:70, 0, 0, 0] = .1
        observed = release_evidence(row, force, ["/Lid"], ["/Finger"], roles, 100, 10)
        self.assertEqual(observed["actual_frame"], 3)
        self.assertIn("outside source window", observed["error"])

    def test_composition_maps_world_hinge_frame_and_moving_collision(self):
        spec = hinge()
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_asset(folder, spec)
            stage = Usd.Stage.CreateNew(str(folder/"scene.usda"))
            path = "/World/Assets/lid"
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            prim.GetReferences().AddReference("./lid.usda")
            set_pose(prim, spec["position_m"], spec["rotation_rad"])
            set_hinge_world_frame(stage, path, spec)
            joint = UsdPhysics.RevoluteJoint.Get(stage, path+"/Hinge")
            self.assertTrue(prim.HasAPI(UsdPhysics.ArticulationRootAPI))
            self.assertEqual([str(t) for t in joint.GetBody1Rel().GetTargets()], [path+"/Moving"])
            self.assertEqual([str(t) for t in joint.GetBody0Rel().GetTargets()], [path+"/Base"])
            anchor = UsdPhysics.FixedJoint.Get(stage, path+"/Anchor")
            self.assertFalse(anchor.GetBody0Rel().GetTargets())
            self.assertEqual(joint.GetUpperLimitAttr().Get(), 100)
            self.assertTrue(stage.GetPrimAtPath(path+"/Moving").HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(stage.GetPrimAtPath(path+"/Moving/part_1").HasAPI(UsdPhysics.CollisionAPI))
            self.assertFalse(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI))
            cache = UsdGeom.XformCache()
            moving = stage.GetPrimAtPath(path+"/Moving")
            base = stage.GetPrimAtPath(path+"/Base")
            np.testing.assert_allclose(cache.GetLocalToWorldTransform(moving).Transform(joint.GetLocalPos1Attr().Get()),
                                       cache.GetLocalToWorldTransform(base).Transform(joint.GetLocalPos0Attr().Get()), atol=1e-7)
            np.testing.assert_allclose(anchor.GetLocalPos0Attr().Get(), spec["position_m"], atol=1e-7)

    def test_full_trace_detects_early_overshoot_despite_matching_heldout_angle(self):
        spec = hinge()
        rest = Rotation.from_euler("XYZ", spec["rotation_rad"])
        rotation = rest * Rotation.from_euler("y", [[0], [110], [65]], degrees=True)
        pivot = spec["physics"]["pivot_m"]
        xyz = spec["position_m"] + rest.apply(pivot) - rotation.apply(pivot)
        poses = np.column_stack((xyz, rotation.as_quat()))
        observations = [dict(body="lid", frame=f, view="ego", metric="angle_deg", value=a, tolerance=2, role=role)
                        for f, a, role in [(0, 0, "fit"), (1, 65, "holdout")]]
        validate_observations(observations, {"lid": spec}, {"videos": ["ego"]}, [0, 1])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_json(folder/"path_map.json", {"original_to_newton": {"/Lid": "/MappedLid"}})
            np.savez(folder/"render_trajectory.npz", body_paths=["/MappedLid"],
                     positions_rotations_xyzw=poses[::2, None, :])
            trace = dict(object_names=np.array(["lid"]), object_poses=poses[1:, None, :][:, :, [0, 1, 2, 6, 3, 4, 5]])
            report, issues = hinge_review(folder, {"lid": spec}, dict(objects={"lid": "/Lid"}, control_stride=2),
                                          dict(checks=[{"body": "lid"}], physical=observations), trace)
        self.assertTrue(all(r["passed"] for r in report["lid"]["checks"]))
        self.assertIn("angular limits exceeded", issues[0])

    def test_cloth_rejects_invalid_topology_and_binds_to_stable_landmarks(self):
        spec = cloth()
        validate_asset(spec, "deformable")
        with self.assertRaisesRegex(ValueError, "manifold"):
            validate_asset(spec | {"physics": spec["physics"] | {"triangles": [[0, 1, 2], [2, 1, 0]]}}, "deformable")
        observations = [dict(body="cloth", frame=1, view="ego", metric="landmark_distance_m",
                             value=.2, tolerance=.01, role="holdout", landmarks=[0, 1])]
        validate_observations(observations, {"cloth": spec}, {"videos": ["ego"]}, [1])
        manifest = dict(assets={"cloth": spec}, source_checks=dict(physical=observations))
        with TemporaryDirectory() as temp:
            out = Path(temp)/"cloth.npz"
            positions = np.array([spec["physics"]["vertices_m"]]*2)
            np.savez(out, candidate_digest=digest(manifest), frames=[0, 1], positions_m=positions)
            report = diagnostic_score(manifest, "cloth", out)
        self.assertAlmostEqual(report["first_mismatch"]["measured"], .1)

    def test_liquid_seed_mass_and_compartment_accounting(self):
        spec = fluid()
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_asset(folder, spec)
            stage = Usd.Stage.Open(str(folder/"water.usda"))
            particles = UsdGeom.Points.Get(stage, "/Asset/InitialParticles")
            count = len(particles.GetPointsAttr().Get())
            self.assertAlmostEqual(particles.GetPrim().GetAttribute("r2s:particleMassKg").Get()*count, .1)
            manifest = dict(assets={"water": spec}, source_checks=dict(physical=[]))
            track = folder/"data.npz"
            np.savez(track, frames=[0, 1], candidate_digest=digest(manifest), source_volume_ml=[100, 40],
                     receiver_volume_ml=[0, 50], spill_volume_ml=[0, 4], in_flight_volume_ml=[0, 5])
            report = diagnostic_score(manifest, "water", track)
            self.assertAlmostEqual(report["diagnostics"]["peak_relative_volume_error"], .01)
            self.assertEqual(report["status"], "diagnostic")
            with self.assertRaisesRegex(ValueError, "different asset"):
                diagnostic_score(manifest | {"source_fingerprint": "different"}, "water", track)

    def test_particle_candidate_staged_without_native_solver_or_fake_rigid_body(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root/"source_checks.json", {"checks": []})
            missing = stage_particle_assets(root/"round-01", root, {"cloth": cloth()}, "input")
            self.assertEqual(missing, ["cloth (deformable)"])
            manifests = list(root.glob("round-01/physics-candidates/*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            stage = Usd.Stage.Open(str(manifests[0].with_name("scene.usda")))
            surface = UsdGeom.Mesh.Get(stage, "/World/Assets/cloth/RestSurface")
            self.assertTrue(surface)
            self.assertFalse(surface.GetPrim().HasAPI(UsdPhysics.CollisionAPI))
