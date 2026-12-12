import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

from r2s_newton.workflows import particle_refine, provider
from r2s_newton.workflows.particle_repairs import propose
from r2s_newton.workflows.particle_scene_results import assess
from r2s_newton.workflows.pipeline import generate_assets, read


class ParticleVLMTests(TestCase):
    def test_cloth_geometry_review_samples_rest_and_matched_contacts(self):
        from r2s_newton.workflows.particle_asset_repair import cloth_revision_frames
        from r2s_newton.workflows.sources import sheet

        source = {"frames": 322, "fps": 15}
        checks = [{"body": "cloth", "frame": frame, "hand": hand}
                  for frame, hand in [(175, "none"), (204, "right"), (233, "right"), (321, "none")]]
        assessment = {"mechanisms": {"cloth": {"staged_cloth_checks": {"first_grasp_frame": 213.875}}}}

        frames, contact = cloth_revision_frames(source, checks, "cloth", {"frame": 0}, assessment)

        self.assertEqual(contact, 204)
        self.assertEqual(frames, [0, 201, 204, 207, 214, 233, 321])
        decoded = {frame: np.full((20, 40, 3), 160, dtype=np.uint8) for frame in frames}
        with patch("r2s_newton.workflows.sources.read_video_frames", return_value=decoded):
            review_image = cv2.imdecode(np.frombuffer(sheet("source.mp4", frames), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(review_image.shape, (540, 1080, 3))
        self.assertGreater(review_image[450, 180, 0], 100)
        self.assertLess(review_image[450, 540, 0], 10)

    def test_certified_contact_loss_supplies_one_bounded_probe_when_model_stops(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            replay = root / "round-01/output/source"
            replay.mkdir(parents=True)
            provider.save(replay / "particle-scene.json", {"particles": [{
                "name": "water", "kind": "fluid", "vessels": [{"path": "/World/Assets/cup"}],
                "parameters": {"viscosity_pa_s": .001},
            }]})
            summary = {"round": 1, "assessment": {
                "event_review_status": "completed",
                "mechanisms": {"water": {"max_bottle_lift_m": .002, "vessel_grasp_evidence": {
                    "bilateral_steps_at_acquisition": 12, "bilateral_fraction_during_carry": 0.,
                }}},
            }}
            fault = ("water", {"action": "contact"})
            reply = {"choice": "stop", "value": None, "reason": "Grasp mechanism uncertain"}
            with patch.object(provider, "request", return_value=reply):
                trial = propose(root, summary, {}, [], fault)
                self.assertEqual(trial["overrides"], {"asset_contact_friction_scales": {"cup": 1.12}})
                provider.save(root / "round-01/particle-repair.json", trial)
                self.assertIsNone(propose(root, summary, {}, [], fault))

    def test_contact_repair_can_follow_a_successful_vessel_lift_and_rim_revision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            replay = root / "round-03/output/source"
            replay.mkdir(parents=True)
            provider.save(replay / "particle-scene.json", {"particles": [{
                "name": "water", "kind": "fluid", "vessels": [{"path": "/World/Assets/cup"}],
            }]})
            (root / "round-02").mkdir()
            provider.save(root / "round-02/particle-repair.json", {"change": {
                "choice": "cup.contact_friction_scale", "from": 1., "to": 1.2,
            }})
            contact = {"bilateral_steps_at_acquisition": 52, "bilateral_fraction_during_carry": .88,
                       "after_lift_contact_loss": {"frame": 159, "release_command_observed": False}}
            summary = {"round": 3, "assessment": {"event_review_status": "completed", "mechanisms": {
                "water": {"passed": False, "max_bottle_lift_m": .235, "vessel_grasp_evidence": contact}}}}
            reply = {"choice": "stop", "reason": "No source-measured friction"}
            fault = ("water", {"action": "contact"})
            tuning = {"asset_revisions": {"cup": "new-rim"}}
            with patch.object(provider, "request", return_value=reply):
                trial = propose(root, summary, tuning, [], fault)
                self.assertEqual(trial["overrides"], {"asset_contact_friction_scales": {"cup": 1.12}})
                self.assertEqual(trial["change"]["context"], "new-rim")
                contact["after_lift_contact_loss"]["release_command_observed"] = True
                self.assertIsNone(propose(root, summary, tuning, [], fault))

    def test_point_grip_can_select_finite_pad_repair_only_after_matched_initial_grasp(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            replay = root / "round-03/output/source"
            replay.mkdir(parents=True)
            provider.save(replay / "particle-scene.json", {"particles": [{
                "name": "cloth", "kind": "deformable", "pinch_constraint": True,
            }]})
            staged = {"initial_grasp_passed": True, "pinch_deformation_passed": False}
            summary = {"round": 3, "assessment": {"event_review_status": "completed", "mechanisms": {
                "cloth": {"first_pinch_support": {"vertex_count": 1}, "staged_cloth_checks": staged}}}}
            reply = {"choice": "stop", "reason": "No source-measured cloth coefficients"}
            fault = ("cloth", {"action": "contact"})
            with patch.object(provider, "request", return_value=reply):
                trial = propose(root, summary, {}, [], fault)
                self.assertTrue(trial["overrides"]["cloth_discretization"]["finite_pad_capture"])
                staged["initial_grasp_passed"] = False
                self.assertIsNone(propose(root, summary, {}, [], fault))

    def test_measured_particle_collapse_retains_one_bounded_repair_on_vlm_stop(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            folder=root/"round-01"
            folder.mkdir()
            assessment={"event_review_status":"completed","mechanisms":{"liquid":{
                "particle_spacing":{"passed":False},"passed":False}}}
            with patch.object(provider,"request",return_value={"choice":"stop","reason":"No visual remedy"}):
                repair=propose(root,{"round":1,"assessment":assessment},{},[],None)
                self.assertEqual(repair["overrides"]["fluid_discretization"]["min_separation_ratio"],.85)
                provider.save(folder/"particle-repair.json",repair)
                self.assertIsNone(propose(root,{"round":1,"assessment":assessment},{},[],None))

    def test_video_review_uses_structured_reply_and_reuses_accepted_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            replay = root / "round-01/output"
            (replay / "source").mkdir(parents=True)
            provider.save(root / "plan.json", {"events": ["pick up cup", "pour"]})
            provider.save(replay / "source/particle-scene.json", {"particles": [{"name": "water", "kind": "fluid"}]})
            provider.save(replay / "physics.json", {
                "compiled_key": "replay-1", "finite": True, "contacts_peak": 7,
                "contacts_capacity": 50, "max_penetration_m": 0.001,
            })
            np.savez(replay / "scene-particle-trajectory.npz", water=[], water_vessels=[])
            source = {"videos": {"wrist_left": "real.mp4"}, "frames": 12}
            reply = {
                "events": {"1": {"verdict": "mismatch", "evidence": "No transfer"},
                           "0": {"verdict": "match", "evidence": "Cup acquired"}},
                "first_failure": "pour",
                "materials": {"water": {"verdict": "match", "action": "none", "view": "wrist_left",
                                        "frame": 0, "evidence": "Clear liquid"}},
            }
            with (patch("r2s_newton.workflows.particle_scene_results.liquid_result", return_value={"passed": False}),
                  patch("r2s_newton.workflows.particle_scene_results.sheet", return_value=b"sample"),
                  patch.object(provider, "request", return_value=reply) as request):
                first = assess(root, replay, source, {})
                second = assess(root, replay, source, {})
            self.assertEqual(first, second)
            self.assertEqual(first["event_review_status"], "completed")
            self.assertFalse(first["passed"])
            self.assertEqual([row["index"] for row in first["event_review"]["events"]], [0, 1])
            self.assertEqual(request.call_count, 1)
            schema = request.call_args.kwargs["response_schema"]["properties"]
            self.assertEqual(schema["events"]["required"], ["0", "1"])
            self.assertEqual(schema["materials"]["required"], ["water"])

    def test_material_review_runs_before_asset_generation_and_is_cached(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            provider.save(root / "input.json", {"videos": {"external": "source hash"}})
            source = {"videos": {"external": "example.mp4"}, "frames": 12}
            calls = []

            def request(stage, prompt, images, *, asset=None):
                calls.append(asset)
                if asset is None:
                    return {"assets": [{"id": "fabric", "description": "folded cloth", "kind": "deformable"}],
                            "events": ["one fold"]}
                if asset == "source_material_review":
                    return {"assets": {"fabric": {"profile": "pile_cloth", "appearance": "muted green",
                            "structure": "short pile", "motion": "drapes", "uncertainty": "unknown mass",
                            "evidence": [{"view": "external", "frame": 3, "observation": "matte surface"}]}}}
                self.assertIn("pile_cloth", prompt)
                self.assertIn("short pile", prompt)
                return {"id": asset, "physics": {"kind": "deformable", "parameters": {"particle_radius_m": .002}}}

            with patch("r2s_newton.workflows.physics_modeling.validate_asset"):
                for _ in range(2):
                    generate_assets(root, request, {}, source=source, frames=range(12))
            self.assertEqual(calls, [None, "source_material_review", "fabric"])
            spec = read(root / "assets/fabric.json")
            self.assertEqual(spec["physics"]["parameters"]["stretch"], 2400)
            self.assertEqual(spec["physics"]["parameters"]["particle_radius_m"], .002)
            spec["physics"]["parameters"]["stretch"] = 1700
            provider.save(root / "assets/fabric.json", spec)
            with patch("r2s_newton.workflows.physics_modeling.validate_asset"):
                _, reused = generate_assets(root, request, {}, source=source, frames=range(12))
            self.assertEqual(reused["fabric"]["physics"]["parameters"]["stretch"], 1700)

    def test_cloud_appearance_proposal_creates_a_revision_of_the_sealed_material(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "round-01/output/source"
            material = folder / "materials/cloth"
            material.mkdir(parents=True)
            provider.save(folder / "particle-scene.json", {"particles": [
                {"name": "cloth", "kind": "deformable", "render_material": "materials/cloth"}]})
            provider.save(material / "source-provenance.json", {"rest_fit_sha256": "fit"})
            rgb = np.array([[[18, 18, 18], [110, 210, 140]]], dtype=np.uint8)
            cv2.imwrite(str(material / "albedo.png"), rgb)
            summary = {"round": 1, "assessment": {"event_review_status": "completed"}}
            tuning = {"source_cloth_fit_sha256": "fit"}
            fault = ("cloth", {"action": "appearance"})
            with patch.object(provider, "request", return_value={
                "choice": "cloth.albedo_rgb_gain", "value": [.9, .9, 1], "reason": "source darker",
            }) as request:
                first = propose(root, summary, tuning, [], fault)
                second = propose(root, summary, tuning, [], fault)
            self.assertEqual(first, second)
            self.assertEqual(request.call_count, 1)
            path = root / "material-candidates" / first["overrides"]["cloth_material_candidates"]["cloth"] / "cloth"
            changed = cv2.imread(str(path / "albedo.png"))
            np.testing.assert_array_equal(changed[0, 0], rgb[0, 0])
            np.testing.assert_array_equal(changed[0, 1], [110, 189, 126])
            np.testing.assert_array_equal(cv2.imread(str(material / "albedo.png")), rgb)
            self.assertEqual(read(path / "source-provenance.json")["rest_fit_sha256"], "fit")

    def test_unavailable_cloud_review_pauses_at_same_round(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def execute(job):
                provider.save(root / "rollout-status.json", {"status": "awaiting_vlm", "error": "offline"})
                return None

            with patch.object(particle_refine, "execute", side_effect=execute) as replay:
                self.assertIsNone(particle_refine.run(root, {}, "embodiedgen", 2, 10, None, root))
            self.assertEqual(replay.call_count, 1)
            self.assertEqual(read(root / "iteration-status.json")["round"], 2)

    def test_explicit_codex_provider_exports_normalized_environment(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.toml"
            config.write_text('model_provider = "example"\n[model_providers.example]\n'
                              'base_url = "https://example.com/v1"\nwire_api = "responses"\n'
                              'experimental_bearer_token = "test"\n')
            expected = {"R2S_API_KEY": "test", "R2S_BASE_URL": "https://example.com/v1"}
            self.assertEqual(provider.codex_proxy_environment(config), expected)

    def test_responses_reloads_proxy_and_meters_the_selected_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root/"config.toml"
            def write_token(token):
                config.write_text(
                    'model_provider = "example"\n[model_providers.example]\n'
                    'base_url = "https://example.com/v1"\n'
                    f'experimental_bearer_token = "{token}"\n'
                )

            def response(req, timeout):
                payload = json.loads(req.data)
                self.assertEqual(payload["model"], "gpt-6.2-astra")
                self.assertEqual(payload["reasoning"], {"effort":"medium"})
                self.assertEqual(req.get_header("Authorization"), "Bearer "+expected_token)
                return io.StringIO(json.dumps({
                    "status":"completed", "model":"gpt-6.2-astra",
                    "output":[{"type":"message","content":[{"type":"output_text","text":"{}"}]}],
                }))

            with patch.dict(os.environ, {"R2S_CODEX_CONFIG":str(config)}, clear=True):
                with patch.object(provider.urllib.request, "urlopen", side_effect=response):
                    for expected_token in ("new", "rotated"):
                        write_token(expected_token)
                        self.assertEqual(provider.request(root,"assets","Check asset",{}), {})
            receipts = [read(path) for path in (root/"usage").glob("*.json")]
            self.assertEqual(len(receipts), 2)
            self.assertTrue(all(row["billing_profile"]=="gpt-6.2-astra-medium" for row in receipts))

    def test_quota_denial_skips_in_request_retries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            error = HTTPError("https://example.com/v1/responses",429,"limit",{},
                              io.BytesIO(b'{"error":{"code":"usage_limit_reached"}}'))
            with patch.dict(os.environ, {"R2S_API_KEY":"test","R2S_BASE_URL":"https://example.com/v1"}, clear=True):
                with patch.object(provider.urllib.request, "urlopen", side_effect=error) as send:
                    with self.assertRaises(HTTPError):
                        provider.request(root,"assets","Check asset",{})
                    self.assertEqual(send.call_count, 1)
            receipt, = (root/"usage").glob("*.json")
            self.assertEqual(read(receipt)["provider_code"], "usage_limit_reached")

    def test_swept_support_diagnosis_excludes_overhanging_cloth(self):
        import numpy as np
        from r2s_newton.workflows.particle_scene_results import cloth_support_crossings
        record = dict(support_bounds=[[-1,-1,-.1],[1,1,0]],parameters={"particle_radius_m":.003})
        points = np.array([[[0,0,.005],[1.1,0,.005]],[[0,0,.003],[1.1,0,-.02]],
                           [[0,0,-.012],[.9,0,-.03]]])
        self.assertTrue(cloth_support_crossings(points[:2],record)["passed"])
        report = cloth_support_crossings(points,record)
        self.assertEqual(report["first_crossing_frame"],2)
        self.assertAlmostEqual(report["max_depth_below_top_m"],.012)

    def test_rim_repair_uses_acquisition_event_before_liquid_fault(self):
        from r2s_newton.workflows.particle_repairs import parameter_options
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"output/source"
            source.mkdir(parents=True)
            provider.save(source/"particle-scene.json",{"particles":[{
                "name":"water","kind":"fluid","vessels":[{"path":"/World/Assets/cup"}],
                "parameters":{"viscosity_pa_s":.001}}]})
            contact = dict(source_frames=[12,24,36],after_acquisition_contact_loss={"release_command_observed":False})
            metrics = {"water":{"passed":False,"max_bottle_lift_m":.12,"terminal_receiver_ml":0,
                                "vessel_grasp_evidence":contact}}
            fault = ("water",{"frame":24,"action":"contact"})
            def options(events):
                return parameter_options(root,{},fault,allow_physics=True,mechanisms=metrics,contact_mismatches=events)
            self.assertIn("cup.initial_xy_offset_m",options({("cup",12)}))
            self.assertNotIn("cup.initial_xy_offset_m",options({("other",12),("cup",24)}))
            self.assertNotIn("water.viscosity_pa_s",options({("cup",12)}))
            contact["after_acquisition_contact_loss"]["release_command_observed"] = True
            self.assertNotIn("cup.initial_xy_offset_m",options({("cup",12)}))

    def test_probe_capture_requires_matching_scene_and_live_controls(self):
        import numpy as np
        from r2s_newton.workflows.particle_scene_results import compare_cloth_probe
        with TemporaryDirectory() as directory:
            root = Path(directory)
            points = np.zeros((8,4,3))
            for name,key,fixed in (("matched","same",False),("fixed","same",True),("prior","other",False)):
                output = root/"probes"/name/"output"
                output.mkdir(parents=True)
                provider.save(output/"diagnostic.json",{"compiled_key":key,"fixed_vessels":fixed})
                provider.save(output/"scene-particle-physics.json",{"assets":{"towel":{
                    "contact_pinch_events":[{"action":"pinch","step":12}]}}})
                moved = points[:6].copy()
                moved[2:,:,0] = .004
                np.savez(output/"scene-particle-trajectory.npz",towel=moved)
            row, = compare_cloth_probe(root,"same","towel",points,[],4)
            self.assertEqual(row["probe"],"matched")
            self.assertEqual(row["first_vertex_p95_delta_over_2mm_frame"],2)
            self.assertEqual(row["probe_first_grip_frame"],3)
            self.assertFalse(row["capture_presence_agrees"])

    def test_cup_pad_geometry_separates_depth_below_lip_from_inside_wall(self):
        import numpy as np
        from r2s_newton.workflows.particle_scene_results import rim_pad_depth
        vessel = {"z_m":[0,.08],"r_m":[.025,.04],"local_floor_m":-.04}
        pad = np.array([[.052,0,.018],[.025,0,.036],[.010,0,.041]])
        metrics = rim_pad_depth(pad,vessel)
        self.assertAlmostEqual(metrics["deepest_inside_cavity_m"],.004)
        self.assertAlmostEqual(metrics["deepest_below_rim_m"],.022)
        self.assertIsNone(rim_pad_depth(pad+np.array([.1,0,0]),vessel)["deepest_inside_cavity_m"])

    def test_inside_outside_pinch_mismatch_defers_friction_candidate(self):
        from r2s_newton.workflows.particle_repairs import parameter_options
        with TemporaryDirectory() as directory:
            source = Path(directory)/"output/source"
            source.mkdir(parents=True)
            provider.save(source/"particle-scene.json",{"particles":[{
                "name":"water","kind":"fluid","vessels":[{"path":"/World/Assets/cup"}]}]})
            measure = {"passed":False,"max_bottle_lift_m":.13,"rim_relative_pads":[{"frame":90}],
                       "source_vessel_grasp":{"mode":"inside_outside_wall"},
                       "vessel_grasp_evidence":{"source_frames":[90,136,226],"bilateral_steps_at_acquisition":20,
                         "after_acquisition_contact_loss":{"frame":159,"release_command_observed":False}}}
            def options(mismatches):
                return parameter_options(Path(directory),{},("water",{"action":"contact","frame":136}),
                                         allow_physics=False,mechanisms={"water":measure},contact_mismatches=mismatches)
            self.assertIn("cup.initial_xy_offset_m",options({("cup",90)}))
            self.assertNotIn("cup.contact_friction_scale",options({("cup",90)}))
            self.assertIn("cup.contact_friction_scale",options(set()))
