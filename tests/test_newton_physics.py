from enum import IntEnum
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from r2s_newton.audit_usd_for_newton import FLT_MAX, break_thresholds
from r2s_newton.contract import read_spec, solver_substeps, write_json
from r2s_newton.replay import solver_readback
from r2s_newton.replay_runtime import recorded_body_indices, restore_body_poses
from r2s_newton.render import capture_trajectory
from r2s_newton.render_checkpoint import restore, seal_diagnostic
from r2s_newton.scene import assemble


class BreakThresholdTests(unittest.TestCase):
    def test_scaled_float32_max_pair_is_unbreakable(self):
        force, torque = struct.unpack("ff", struct.pack("ff", FLT_MAX * 0.01, FLT_MAX * 0.01**2))
        self.assertEqual(break_thresholds(force, torque), (None, None))
        self.assertEqual(break_thresholds(force, 1.2), (force, 1.2))
        self.assertEqual(break_thresholds(FLT_MAX, 1.2), (None, 1.2))
        self.assertEqual(break_thresholds(1.2, math.inf), (1.2, None))
        with self.assertRaises(ValueError):
            break_thresholds(math.nan, 1.2)

    def test_assembly_applies_weld_schema_only_to_selected_joints(self):
        try:
            from pxr import Sdf, Usd, UsdPhysics
        except ImportError:
            self.skipTest("OpenUSD is required to inspect the assembly")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = Usd.Stage.CreateNew(str(root / "scene.usda"))
            source.DefinePrim("/World", "Xform")
            for name in ("Ordinary", "Breakable", "Excluded", "Disabled"):
                joint = UsdPhysics.FixedJoint.Define(source, f"/World/{name}")
                joint.CreateBody0Rel().SetTargets([Sdf.Path("/World/Left")])
                joint.CreateBody1Rel().SetTargets([Sdf.Path("/World/Right")])
                joint.CreateBreakForceAttr(FLT_MAX * 0.01 if name == "Ordinary" else 1.2)
                joint.CreateBreakTorqueAttr(FLT_MAX * 0.01**2 if name == "Ordinary" else FLT_MAX)
                if name == "Excluded":
                    joint.GetBreakForceAttr().Set(FLT_MAX)
                    joint.CreateExcludeFromArticulationAttr(True)
                if name == "Disabled":
                    joint.CreateJointEnabledAttr(False)
            source.GetRootLayer().Save()
            output = root / "assembly.usda"
            _, mapping = assemble(root / "scene.usda", output)
            specs = {spec["newton_path"]: spec for spec in mapping["fixed_welds"]}
            self.assertEqual(set(specs), {"/World/Breakable", "/World/Excluded"})
            self.assertIsNone(specs["/World/Excluded"]["break_force"])
            assembled = Usd.Stage.Open(str(output))
            for name in ("Breakable", "Excluded", "Ordinary", "Disabled"):
                path = f"/World/{name}"
                schemas = assembled.GetPrimAtPath(path).GetMetadata("apiSchemas")
                applied = schemas.GetAppliedItems() if schemas else []
                self.assertEqual("MjcEqualityWeldAPI" in applied, path in specs)


class GraspSlidingTests(unittest.TestCase):
    def test_preset_and_substep_floor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("scene.usda", "run.py"):
                (root / name).touch()
            task = root / "task_spec.json"
            fixture = dict(physics_hz=300, render_fps=25, objects={"a": "/A"}, cameras={"a": "/Camera"})
            for preset, requested, expected in (("default", 1, 1), ("grasp", 1, 1),
                                                  ("grasp-sliding", 1, 2), ("grasp-sliding", 3, 3)):
                with self.subTest(preset=preset, requested=requested):
                    write_json(task, dict(fixture, preset=preset, solver_substeps=requested))
                    self.assertEqual(solver_substeps(read_spec(root)), expected)

    def test_readback_checks_dimension_frequency_and_solref(self):
        class Cone(IntEnum):
            mjCONE_ELLIPTIC = 1

        def tensor(values):
            return SimpleNamespace(numpy=lambda: np.asarray(values))

        mujoco = SimpleNamespace(mjtCone=Cone)
        newton = SimpleNamespace(ShapeFlags=SimpleNamespace(COLLIDE_SHAPES=1))
        gpu = SimpleNamespace(geom_solref=tensor([[[2 / 480, 1]]]), geom_condim=tensor([3]),
                              opt=SimpleNamespace(impratio_invsqrt=tensor([0.1]), cone=1))
        runtime = SimpleNamespace(model=SimpleNamespace(device=SimpleNamespace(is_cuda=True),
                                                      shape_flags=tensor([1]), shape_label=["/A"]),
                                  solver=SimpleNamespace(use_mujoco_cpu=False, mjw_model=gpu,
                                                         mjc_geom_to_newton_shape=tensor([[0]])),
                                  cfg=SimpleNamespace(num_substeps=2))
        spec = dict(preset="grasp-sliding", physics_hz=240, default_contact_2dt=False)
        with patch.dict("sys.modules", {"newton": newton, "mujoco": mujoco}):
            self.assertEqual(solver_readback(runtime, ["/A"], spec, 2 / 480)["condim"], [3])
            gpu.geom_condim = tensor([4])
            with self.assertRaisesRegex(RuntimeError, "dimension"):
                solver_readback(runtime, ["/A"], spec, 2 / 480)
            gpu.geom_condim = tensor([3])
            runtime.cfg.num_substeps = 1
            with self.assertRaisesRegex(RuntimeError, "480 Hz"):
                solver_readback(runtime, ["/A"], spec, 2 / 240)
            runtime.cfg.num_substeps = 2
            gpu.geom_solref = tensor([[[2 / 240, 1]]])
            with self.assertRaisesRegex(RuntimeError, "solref"):
                solver_readback(runtime, ["/A"], spec, 2 / 480)


class RecordedRenderTests(unittest.TestCase):
    def test_diagnostic_checkpoint_cannot_be_restored_as_a_full_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source", root / "output"
            source.mkdir()
            output.mkdir()
            task = dict(preset="default", steps=48, settle_steps=0, control_stride=16,
                        solver_substeps=1, render_initial=True, render_fps=15, physics_hz=240)
            manifest = dict(key="probe",inputs={"task":task})
            metrics = dict(compiled_key="probe", diagnostic_frames=3, finite=True, render_fps=15,
                           steps=32, solver_samples=32)
            write_json(source / "diagnostic.json",metrics)
            for name in ("assembly.usda","scene.usda","render_trajectory.npz","robot_trajectory.npz"):
                (source / name).touch()
            seal_diagnostic(source,manifest)
            with self.assertRaisesRegex(ValueError,"rendered separately"):
                restore(source,output,manifest)
            self.assertEqual(restore(source,output,manifest,diagnostic=True),metrics)
            self.assertFalse((output / "physics.json").exists())

    def test_solver_clock_at_long_episode_boundary_requires_a_complete_tick(self):
        from r2s_newton.replay_runtime import clock_advanced
        dt=1/240
        before=np.float32(64.)
        increment=np.float32(dt/4)
        after=before
        for _ in range(4):
            after=np.float32(after+increment)
        self.assertFalse(np.isclose(after-before,dt,rtol=.001,atol=1e-6))
        self.assertTrue(clock_advanced(before,after,dt,4))
        self.assertFalse(clock_advanced(before,before,dt,4))
        self.assertFalse(clock_advanced(before,after-increment,dt,4))

    def test_capture_trajectory_restores_poses_and_renders_in_label_order(self):
        original = np.arange(14, dtype=float).reshape(2, 7)
        transforms = original.copy()
        body_q = SimpleNamespace(numpy=transforms.copy, assign=lambda values: np.copyto(transforms, values))
        runtime = SimpleNamespace(model=SimpleNamespace(body_label=["/Base", "/Drawer"]),
                                  state_0=SimpleNamespace(body_q=body_q), simulation_step_count=7,
                                  update_fabric_attrs=unittest.mock.Mock())
        frames = {"external": []}
        poses = np.arange(28, dtype=float).reshape(2, 2, 7)

        def make_capture(stage, actual_runtime, cameras, read_state, *, rt_subframes):
            self.assertEqual(rt_subframes, 8)
            self.assertIs(actual_runtime, runtime)

            def capture():
                np.testing.assert_array_equal(read_state(), np.r_[42, transforms.ravel()])
                frames["external"].append(transforms.copy())

            return capture, frames

        with patch.dict(os.environ), patch("r2s_newton.render.make_capture", side_effect=make_capture):
            os.environ.pop("R2S_RT_SUBFRAMES", None)
            result = capture_trajectory(None, runtime, {}, lambda: np.array([42]),
                                        ["/Drawer", "/Base"], poses)
        self.assertIs(result, frames)
        np.testing.assert_array_equal(frames["external"], poses[:, [1, 0]])
        np.testing.assert_array_equal(transforms, original)
        runtime.update_fabric_attrs.assert_called_once_with()

    def test_capture_trajectory_restores_poses_if_solver_advances(self):
        original = np.arange(7, dtype=float).reshape(1, 7)
        transforms = original.copy()
        body_q = SimpleNamespace(numpy=transforms.copy, assign=lambda values: np.copyto(transforms, values))
        runtime = SimpleNamespace(model=SimpleNamespace(body_label=["/Drawer"]),
                                  state_0=SimpleNamespace(body_q=body_q), simulation_step_count=7,
                                  update_fabric_attrs=unittest.mock.Mock())

        def capture():
            runtime.simulation_step_count += 1

        with patch("r2s_newton.render.make_capture", return_value=(capture, {})):
            with self.assertRaisesRegex(RuntimeError, "Solver advanced"):
                capture_trajectory(None, runtime, {}, lambda: np.array([42]),
                                   ["/Drawer"], np.zeros((1, 1, 7)))
        np.testing.assert_array_equal(transforms, original)
        runtime.update_fabric_attrs.assert_called_once_with()

    def test_passive_body_poses_are_restored_in_model_label_order(self):
        transforms = np.zeros((3, 7))
        body_q = SimpleNamespace(numpy=transforms.copy, assign=lambda values: np.copyto(transforms, values))
        runtime = SimpleNamespace(model=SimpleNamespace(body_label=["/Drawer", "/Base", "/Handle"]),
                                  state_0=SimpleNamespace(body_q=body_q))
        indices = recorded_body_indices(runtime, ["/Handle", "/Drawer"])
        restore_body_poses(runtime, indices, [[2, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]])
        np.testing.assert_array_equal(transforms[:, 0], [1, 0, 2])
