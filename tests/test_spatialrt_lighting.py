import tempfile
import unittest
from pathlib import Path

import numpy as np

from r2s_newton.spatialrt_cache import capsule_issue
from r2s_newton.spatialrt_review import errors, translucent_regions


class RenderContractTests(unittest.TestCase):
    def test_old_or_coarse_capsule_is_not_reused_automatically(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scene.npz"
            for metadata in ({}, {"probe_spacing_m": 0.09}, {"probe_spacing_m": float("nan")}):
                np.savez(p, compiled_key="scene", **metadata)
                self.assertIsNotNone(capsule_issue(p, "scene"))
            np.savez(p, compiled_key="scene", probe_spacing_m=0.025)
            self.assertIsNone(capsule_issue(p, "scene"))
            self.assertIsNotNone(capsule_issue(p, "other"))

    def test_small_occlusion_edge_error_is_visible_in_the_report(self):
        ref = np.zeros((48, 64, 3), np.uint8)
        ref[:8, :8] = 255
        measured = errors(ref, np.zeros_like(ref))
        self.assertGreater(measured["worst_tile_rgb"], 200)
        self.assertGreater(measured["edge_rgb"], 100)
        self.assertLess(measured["mean_rgb"], 10)

    def test_material_region_follows_world_pose_and_camera(self):
        vertices = np.array([[-0.5,-0.5,0],[0.5,-0.5,0],[0,0.5,0]])
        pose = np.array([[0,0,-2,0,0,0,1]], dtype=float)
        camera = np.eye(4)
        def region():
            return translucent_regions({"glass": (0, vertices)}, pose, camera, (50,50,32,32), (64,64))["glass"]
        first = region()
        pose[0,0] = 0.5
        self.assertGreater(np.nonzero(region())[1].mean(), np.nonzero(first)[1].mean())
        camera[0,3] = 0.5
        np.testing.assert_array_equal(region(), first)


class DynamicRayTests(unittest.TestCase):
    def setUp(self):
        try:
            from r2s_newton import spatialrt_lighting
        except ModuleNotFoundError as exc:
            if exc.name == "warp":
                self.skipTest("Warp runtime required")
            raise
        self.lighting = spatialrt_lighting

    def render(self, triangles, opacity, lights, *, background=1.0, wall=0.0, environment=0):
        # The middle pixel looks along +X. Its opaque receiver is at x=10 cm.
        wp = self.lighting.wp
        device = "cpu"
        points = np.asarray(triangles, np.float32).reshape(-1, 3)
        mesh = wp.Mesh(wp.array(points, dtype=wp.vec3, device=device),
                       wp.array(np.arange(len(points)), dtype=int, device=device))
        image = wp.array(np.ones((1, 1, 4), np.float16) * [background, background, background, 0.1],
                         dtype=wp.float16, device=device)
        covered = np.flatnonzero((np.asarray(opacity) > 0) & (np.asarray(opacity) < 1))
        glass = mesh
        if len(covered):
            faces = np.arange(len(points)).reshape(-1, 3)[covered].flatten()
            glass = wp.Mesh(mesh.points, wp.array(faces, dtype=int, device=device))
        glass_alpha = wp.array(np.asarray(opacity)[covered], dtype=float, device=device)
        opacity = wp.array(opacity, dtype=float, device=device)
        colors = wp.array(np.tile([wall, wall, wall, 0.4], (len(points), 1)), dtype=wp.vec4, device=device)
        dirs = wp.array(lights, dtype=wp.vec3, device=device)
        weights = wp.array([0.75] * len(lights), dtype=float, device=device)
        radii = wp.zeros(len(lights), dtype=float, device=device)
        wp.launch(self.lighting._composite, (1, 1),
                  [mesh.id, opacity, glass.id, glass_alpha, wp.ones(len(triangles), dtype=float, device=device), colors, wp.zeros(len(points), dtype=wp.vec3, device=device),
                   wp.array(np.full((6,2,2,3), environment, dtype=np.uint8), dtype=wp.uint8, device=device), wp.vec3(0.0), wp.vec3(1,0,0), wp.vec3(0,1,0),
                   wp.vec3(0,0,1), 1.0, dirs, weights, radii, int(bool(len(covered))), image, image], device=device)
        return float(image.numpy()[0, 0, 0])

    def test_rough_transmission_blurs_background_but_excludes_near_occluders(self):
        wp = self.lighting.wp
        from r2s_newton.spatialrt_lighting import _rough_transmission

        @wp.kernel
        def sample(image: wp.array3d(dtype=wp.float16), out: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            out[i] = _rough_transmission(image, 4.5, 4.5, float(i)*3.0, 10.0, wp.vec3(0.0))

        image = np.zeros((9, 9, 4), dtype=np.float16)
        image[:, :, 3] = .5
        image[4, 4, 0] = 1
        image[2:4, :, 1] = 1
        image[2:4, :, 3] = .04
        output = wp.zeros(2, dtype=wp.vec3, device="cpu")
        wp.launch(sample, 2, [wp.array(image, dtype=wp.float16, device="cpu"), output], device="cpu")
        smooth, rough = output.numpy()
        self.assertEqual(smooth[0], 1)
        self.assertTrue(0 < rough[0] < smooth[0])
        self.assertEqual(rough[1], 0)

    def test_lit_surface_is_visible_against_black_even_without_reflection(self):
        face = [[(3,-1,-1), (3,1,-1), (3,0,1)]]
        # IOR=1 removes Fresnel reflection and the environment supplies diffuse light.
        for alpha in (0.25, 0.75):
            with self.subTest(alpha=alpha):
                self.assertAlmostEqual(self.render(face, [alpha], [], wall=1, background=0, environment=255),
                                       alpha, places=3)

    def test_two_translucent_walls_and_hidden_wall(self):
        faces = [[(x,-1,-1), (x,1,-1), (x,0,1)] for x in [3, 7, 13]]
        self.assertAlmostEqual(self.render(faces, [0.5]*3, []), 0.25, places=3)

    def test_near_clipped_opaque_link_does_not_hide_translucent_walls(self):
        faces = [[(x,-1,-1), (x,1,-1), (x,0,1)] for x in [0.1, 3, 7]]
        self.assertAlmostEqual(self.render(faces, [1, 0.5, 0.5], []), 0.25, places=3)

    def test_a_moving_occluder_moves_its_cast_shadow(self):
        above = np.array([[(8,-2,3), (12,-2,3), (10,2,3)]])
        self.assertLess(self.render(above, [1], [(0,0,1)]), 0.55)
        self.assertEqual(self.render(above + [0,8,0], [1], [(0,0,1)]), 1)
