"""Run trusted replay inside Isaac Sim with a read-only compiled delivery."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter
import traceback

from .contract import (CONTACT_PRESETS, SLIDING_MIN_SOLVER_HZ, Blocked, checked_compiled,
                       read_json, solver_substeps, write_json)


def collision_prims(stage, Usd, UsdGeom, UsdPhysics, editable):
    paths = [p.GetPath() for p in stage.Traverse(Usd.TraverseInstanceProxies())
             if p.IsA(UsdGeom.Gprim) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    for path in paths:
        if editable:
            for prefix in path.GetPrefixes():
                prim = stage.GetPrimAtPath(prefix)
                if prim.IsInstance() and not prim.SetInstanceable(False):
                    raise RuntimeError(f"Cannot open collision instance {prefix}")
        prim = stage.GetPrimAtPath(path)
        if editable and prim.IsInstanceProxy():
            raise RuntimeError(f"Collision still an instance proxy: {path}")
        yield prim


def solver_readback(runtime, expected, spec, timeconst):
    import mujoco
    import newton
    import numpy as np

    solver = runtime.solver
    if not runtime.model.device.is_cuda or solver.use_mujoco_cpu:
        raise RuntimeError("Newton SolverMuJoCo did not initialize on CUDA")
    gpu = solver.mjw_model
    shape_ids = solver.mjc_geom_to_newton_shape.numpy()
    flags = runtime.model.shape_flags.numpy()
    collisions = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    valid = (shape_ids >= 0) & (shape_ids < len(flags))
    mask = np.zeros(shape_ids.shape, dtype=bool)
    mask[valid] = collisions[shape_ids[valid]]
    mapped = set(map(int, shape_ids[mask]))
    labels = [str(runtime.model.shape_label[index]) for index in sorted(mapped)]
    if not mapped or set(np.flatnonzero(collisions)) - mapped:
        raise RuntimeError("GPU geom map does not cover all imported Newton colliders")
    missing = sorted(path for path in expected if not any(label == path for label in labels))
    if missing:
        raise RuntimeError(f"USD collision paths missing from GPU geom map: {missing}")
    solref = gpu.geom_solref.numpy()[mask]
    condim = gpu.geom_condim.numpy()[np.any(mask, axis=0)]
    ratio = float(gpu.opt.impratio_invsqrt.numpy()[0]) ** -2
    cone = mujoco.mjtCone(int(gpu.opt.cone))
    dimension = CONTACT_PRESETS[spec["preset"]]
    grasp = dimension is not None
    if not np.isclose(ratio, 100 if grasp else 1) or not np.isfinite(solref).all():
        raise RuntimeError("GPU solver readback differs from the preset")
    if grasp and (cone != mujoco.mjtCone.mjCONE_ELLIPTIC or not np.all(condim == dimension)):
        raise RuntimeError("GPU grasp cone or contact dimension differs from the preset")
    if spec["preset"] == "grasp-sliding":
        actual_hz = spec["physics_hz"] * runtime.cfg.num_substeps
        if actual_hz < SLIDING_MIN_SOLVER_HZ or not np.isclose(timeconst, 2 / actual_hz):
            raise RuntimeError("GPU grasp-sliding requires at least 480 Hz and twice the actual solver substep")
    if (grasp or spec["default_contact_2dt"]) and not np.allclose(solref, [timeconst, 1]):
        raise RuntimeError("GPU solref differs from twice the actual solver substep")
    return dict(device=str(runtime.model.device), colliders=len(mapped), paths=labels,
                cone=cone.name, impratio=ratio, condim=np.unique(condim).tolist(),
                solref=np.unique(solref, axis=0).tolist())


def robot_targets(view, spec, mapping, source, controls, *, solver_model=None, servo_evidence=None,
                  body_labels=(), read_poses=None, online=None):
    import numpy as np
    import warp as wp

    views = []
    compensation = {}
    openings = {}
    names = []
    for robot in spec["robots"]:
        art = view.create_articulation_view(mapping.get(robot["path"], robot["path"]))
        if art.count != 1:
            raise RuntimeError(f"Expected one articulation: {robot['path']}")
        joints = list(robot["dofs"])
        actual = [path.rsplit("/", 1)[-1] for path in art.dof_paths[0]]
        if (len(set(joints)) != len(joints) or not set(joints) <= set(actual)
                or (not robot.get("passive_linkage") and sorted(joints) != sorted(actual))):
            raise RuntimeError(f"Articulation DOFs differ: {actual} versus {joints}")
        active = [index for index,name in enumerate(actual) if name in joints]
        order = [len(names) + joints.index(actual[index]) for index in active]
        if online is not None:
            limits = art.get_dof_limits().numpy()[0]
            online.register(robot, [art.dof_paths[0][actual.index(j)] for j in joints],
                            limits[[actual.index(j) for j in joints]])
        views.append((art, active, order, len(actual)))
        if robot.get("gravity_compensation_dofs"):
            from r2s_newton.replay_runtime import ArmGravityCompensation
            compensation[id(art)] = ArmGravityCompensation(solver_model,actual,robot)
        if "opening_drive" in robot:
            from r2s_newton.opening_drive import OpeningDrive
            config = robot["opening_drive"]
            index = actual.index(config["driver"])
            openings[id(art)] = (index, order[active.index(index)],
                                 OpeningDrive(config,spec["control_stride"]/spec["physics_hz"],body_labels))
        index = wp.array([0], dtype=wp.uint32, device="cuda:0")
        for field, method in (("initial", "positions"), ("stiffnesses", "stiffnesses"),
                              ("dampings", "dampings"), ("max_forces", "max_forces")):
            if field in robot:
                values = np.asarray(robot[field], dtype=np.float32)
                if values.shape != (len(joints),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid robot {field}: {robot['path']}")
                if len(active) != len(actual):
                    ordered = getattr(art, f"get_dof_{method}")().numpy().copy()
                    ordered[0, active] = values[[joints.index(actual[i]) for i in active]]
                    if field=="initial" and robot.get("passive_initial"):
                        passive=robot["passive_initial"]
                        if set(passive)-set(actual) or set(passive).intersection(joints):
                            raise ValueError("Passive initial joints disagree with the native articulation")
                        for joint,value in passive.items():
                            if not np.isfinite(value):
                                raise ValueError(f"Nonfinite passive joint pose for {joint}")
                            ordered[0,actual.index(joint)]=value
                else:
                    ordered = values[[joints.index(name) for name in actual]][None, :]
                measured = wp.array(ordered, dtype=wp.float32, device="cuda:0")
                getattr(art, f"set_dof_{method}")(measured, index)
                if field == "initial" and (spec["initial_state"] or spec["evidence"].get("record_all_bodies")):
                    art.set_dof_velocities(wp.zeros_like(measured), index)
                    art.set_dof_position_targets(measured, index)
        names.extend(joints)
    shape = (spec["steps"] // spec["control_stride"], len(names))
    if online is not None:
        values = np.zeros(shape)
    else:
        controls = controls or (source / spec["controls"] if spec["controls"] else None)
        if controls is None and views:
            raise Blocked("Robot controls are required")
        if controls is None:
            return (lambda step: None), (lambda: (np.empty(0), np.empty(0))), np.empty((0, 0))
        if controls.suffix == ".npz":
            with np.load(controls, allow_pickle=False) as archive:
                values = archive["controls"]
        else:
            values = np.asarray(read_json(controls), dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Controls must be a finite array of shape {shape}")
    indices = wp.array([0], dtype=wp.uint32, device="cuda:0")

    if compensation:
        servo_evidence["gravity_feedforward_nm"] = np.zeros_like(values)
    if compensation or openings:
        servo_evidence["motor_position_targets"] = values.copy()

    def apply(step):
        for art, active, order, size in views:
            if len(active) == size:
                desired = values[step, order][None, :]
            else:
                desired = art.get_dof_position_targets().numpy().copy()
                desired[0, active] = values[step, order]
            if id(art) in openings:
                joint, column, opening = openings[id(art)]
                desired[0,joint] = opening.target(values[step,column],read_poses)
                servo_evidence["motor_position_targets"][step,column] = desired[0,joint]
            gravity = compensation.get(id(art))
            if gravity is not None:
                torque = gravity.torque(art.get_dof_positions().numpy()[0])
                desired[0,gravity.selected] += torque / gravity.stiffness
                columns = [order[active.index(i)] for i in gravity.selected]
                servo_evidence["gravity_feedforward_nm"][step,columns] = torque
                servo_evidence["motor_position_targets"][step,columns] = desired[0,gravity.selected]
            targets = wp.array(desired, dtype=wp.float32, device="cuda:0")
            art.set_dof_position_targets(targets, indices)

    def joints():
        def measure(field):
            result = np.empty(len(names), dtype=np.float32)
            for art, active, order, _ in views:
                result[order] = getattr(art, f"get_dof_{field}")().numpy().reshape(-1)[active]
            return result
        return measure("positions"), measure("velocities")

    return apply, joints, values


def restore_initial_state(stage, source, mapping):
    from pxr import Gf, Usd, UsdPhysics

    authored = Usd.Stage.Open(str(source), load=Usd.Stage.LoadAll)
    for prim in authored.Traverse():
        attrs = prim.GetAuthoredAttributes()
        if not attrs:
            continue
        path = str(prim.GetPath())
        target = stage.GetPrimAtPath(mapping.get(path, path))
        if not target or not target.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Initial state target is not a rigid body: {path}")
        for attr in attrs:
            target.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
        body = UsdPhysics.RigidBodyAPI(target)
        body.CreateVelocityAttr().Set(Gf.Vec3f(0))
        body.CreateAngularVelocityAttr().Set(Gf.Vec3f(0))


def replay(compiled, output, controls, render_from=None, *, online=None, diagnostic_frames=None,
           vessel_reference=None, render_diagnostic_from=None, cloth_appearance=None,
           full_cloth_boundary=False, render_external_cloth=None, visual_optics=None, render_scale=1):
    manifest = checked_compiled(compiled)
    spec = manifest["inputs"]["task"]
    deferred = os.environ.get("R2S_DEFER_CAPTURE") == "1"
    total_steps = spec["steps"]
    if sum(v is not None for v in (render_from,render_diagnostic_from,render_external_cloth))>1:
        raise ValueError("Choose one recorded render input")
    if (render_diagnostic_from is not None or render_external_cloth is not None) and any(
            v is not None for v in (render_from,online,diagnostic_frames)):
        raise ValueError("Diagnostic rendering is a separate read-only mode")
    if full_cloth_boundary and (any(v is not None for v in
            (online, diagnostic_frames, vessel_reference, render_from, render_diagnostic_from, render_external_cloth))
            or not spec["render_initial"] or not spec["evidence"].get("record_all_bodies")):
        raise ValueError("Full cloth boundary capture requires an offline source-clocked rigid recording")
    if type(render_scale) is not int or render_scale < 1 or (render_scale != 1 and render_from is None):
        raise ValueError("An integer raster scale above one requires a sealed full-episode checkpoint")
    if visual_optics is not None and render_from is None:
        raise ValueError("Optical comparison requires a sealed full-episode render checkpoint")
    if cloth_appearance is not None and render_diagnostic_from is None:
        raise ValueError("A cloth appearance override requires a recorded diagnostic")
    if diagnostic_frames is not None:
        if online is not None or render_from is not None or not spec["render_initial"] or diagnostic_frames < 2:
            raise ValueError("Diagnostics require an offline source-aligned replay with an initial frame")
        total_steps = (diagnostic_frames-1) * (spec["physics_hz"] // spec["render_fps"])
        if not 0 < total_steps < spec["steps"] or total_steps % spec["control_stride"]:
            raise ValueError("Diagnostic frame must end on an original control boundary within the episode")
    if vessel_reference is not None and diagnostic_frames is None:
        raise ValueError("A fixed vessel trajectory may only be used for a short diagnostic")
    if os.environ.get("PXR_WORK_THREAD_LIMIT") != "1":
        raise Blocked("PXR_WORK_THREAD_LIMIT must be 1")
    from isaacsim import SimulationApp

    print("PXR_WORK_THREAD_LIMIT=1; starting Kit with physics CUDA device index 0", flush=True)
    app = SimulationApp({"headless": True, "fast_shutdown": True, "renderer": "RayTracedLighting",
                         "anti_aliasing": 3, "width": 800, "height": 600,
                         "multi_gpu": False, "disable_viewport_updates": diagnostic_frames is not None or full_cloth_boundary,
                         "limit_cpu_threads": 8,
                         "extra_args": ["--portable-root", os.environ.get("R2S_KIT_CACHE", "/tmp/kit"),
                                        "--/physics/cudaDevice=0", "--/crashreporter/enable=false",
                                        "--enable", "isaacsim.physics.newton",
                                        "--enable", "isaacsim.physics.newton.tensors"]})
    import isaacsim.physics.newton as extension
    import carb
    import newton
    from isaacsim.core.simulation_manager import SimulationManager as sim
    from isaacsim.core.simulation_manager.impl.mjc_scene import NewtonMjcScene
    import numpy as np
    import omni.physics.tensors as tensors
    import omni.timeline
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Work
    import warp as wp
    from . import render

    if Work.GetConcurrencyLimit() != 1:
        raise RuntimeError(f"Expected USD_CONCURRENCY=1, got {Work.GetConcurrencyLimit()}")
    print("USD_CONCURRENCY=1", flush=True)
    settings = carb.settings.get_settings()
    settings.set_int("/rtx/post/aa/op", 3)
    settings.set_int("/rtx/post/dlss/execMode", 2)
    if sim.get_active_physics_engine() != "newton" and not sim.switch_physics_engine("newton"):
        raise RuntimeError("Newton extension could not be selected")
    context = omni.usd.get_context()
    if not context.open_stage(str(compiled / "assembly.usda")):
        raise Blocked("Cannot open compiled USD scene")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    path_map = read_json(compiled / "path_map.json")
    mapping = path_map["original_to_newton"]
    if spec["initial_state"]:
        restore_initial_state(stage, compiled / "source" / spec["initial_state"], mapping)
    dt = 1 / spec["physics_hz"]
    substeps = solver_substeps(spec)
    from .contract import contact_time_constant
    timeconst = contact_time_constant(spec)
    dimension = CONTACT_PRESETS[spec["preset"]]
    grasp = dimension is not None
    override = grasp or spec["default_contact_2dt"]
    instance_collisions = [str(prim.GetPath()) for prim in
                           collision_prims(stage, Usd, UsdGeom, UsdPhysics, False)
                           if prim.IsInstanceProxy()]
    expected = []
    for prim in collision_prims(stage, Usd, UsdGeom, UsdPhysics, override):
        expected.append(str(prim.GetPath()))
        if grasp:
            prim.CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(dimension)
        if override:
            for name, value in (("kd", 2 / timeconst), ("ke", (1 / timeconst) ** 2)):
                prim.CreateAttribute(f"newton:contact_{name}", Sdf.ValueTypeNames.Float).Set(value)
    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise ValueError("Declare exactly one USD physics scene")
    scene = NewtonMjcScene(scenes[0])
    scene.set_dt(dt)
    scene.set_solver("newton")
    scene.set_integrator("implicitfast")
    scene.set_iterations(100)
    scene.set_tolerance(1e-8)
    for _ in range(5):
        app.update()
    print("SCENE_WARMUP_UPDATES=5; setting Newton device cuda:0", flush=True)
    sim.set_device("cuda:0")
    runtime = extension.acquire_stage()
    # The Python readback hook needs one call per CUDA solver step.
    runtime.cfg.use_cuda_graph = False
    runtime.cfg.num_substeps = substeps
    if spec.get("contact_generation")=="solver_native":
        runtime.cfg.solver_cfg.use_mujoco_contacts = True
    runtime.cfg.solver_cfg.nconmax = spec["nconmax"]
    runtime.cfg.solver_cfg.njmax = 4 * spec["nconmax"]
    runtime.cfg.solver_cfg.impratio = 100.0 if grasp else 1.0
    if grasp:
        runtime.cfg.solver_cfg.cone = "elliptic"
    initialize = runtime.initialize_newton

    def initialize_with_contacts(device):
        initialize(device)
        if not runtime.initialized or runtime.model is None:
            return
        capacity = int(runtime.solver.mjw_data.naconmax)
        sorted_contacts = spec.get("contact_generation") in ("newton_sorted", "newton_ordered_transfer")
        if runtime.contacts.rigid_contact_max < capacity or sorted_contacts:
            pipeline = newton.CollisionPipeline(runtime.model, broad_phase="explicit",
                        rigid_contact_max=max(runtime.contacts.rigid_contact_max,capacity), deterministic=sorted_contacts)
            runtime.contacts = runtime.model.contacts(collision_pipeline=pipeline)
        if spec.get("contact_generation") == "newton_ordered_transfer":
            from .contact_transfer import install
            install(runtime.solver)

    # Kit may rebuild the model when attaching the stage during timeline playback.
    runtime.initialize_newton = initialize_with_contacts
    welds = None
    weld_specs = path_map.get("fixed_welds", [])
    if weld_specs:
        from .breakable_welds import BreakableWelds

        build_solver = runtime._get_solver

        def build_with_welds(model, config):
            nonlocal welds
            solver = build_solver(model, config)
            welds = BreakableWelds(solver, weld_specs, solver_dt=dt / runtime.cfg.num_substeps,
                                  meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                                  kilograms_per_unit=UsdPhysics.GetStageKilogramsPerUnit(stage))
            welds.install()
            return solver

        runtime._get_solver = build_with_welds
    omni.timeline.get_timeline_interface().play()
    app.update()
    if not runtime.initialized:
        raise RuntimeError("Newton could not initialize during timeline playback")
    if weld_specs and welds is None:
        raise RuntimeError("Newton did not initialize the compiled weld constraints")
    if runtime.cfg.num_substeps != substeps or not np.isclose(sim.get_physics_dt(), dt):
        raise RuntimeError("Runtime step size differs from the compiled task")
    readback = solver_readback(runtime, expected, spec, timeconst)
    from .replay_runtime import check_joint_mechanics, clock_advanced
    if spec.get("contact_generation")=="solver_native":
        if not runtime.solver._use_mujoco_contacts:
            raise RuntimeError("Requested solver-native contact generator is inactive")
        readback["contact_generation"] = "Newton SolverMuJoCo native GPU contacts"
    elif spec.get("contact_generation") in ("newton_sorted", "newton_ordered_transfer"):
        if runtime.solver._use_mujoco_contacts or not runtime.model._collision_pipeline.deterministic:
            raise RuntimeError("Requested sorted Newton contact generation is inactive")
        readback["contact_generation"] = "Newton deterministic contact ordering"
        if spec["contact_generation"] == "newton_ordered_transfer":
            readback["ordered_transfer"] = runtime.solver._r2s_transfer_readback
    for robot in spec["robots"]:
        if robot.get("joint_mechanics"):
            readback.setdefault("joint_mechanics",{})[robot["path"]]=check_joint_mechanics(runtime.solver,robot)
    readback.update(instance_proxy_paths=instance_collisions, preset=spec["preset"],
                    solver_dt_s=dt / substeps, stage_cuda_graph=runtime.cfg.use_cuda_graph)
    print("GPU_SOLVER_READBACK=" + json.dumps(readback, sort_keys=True), flush=True)
    data = runtime.solver.mjw_data
    capacity = int(data.naconmax)
    contact_capacity = runtime.contacts.rigid_contact_max
    if contact_capacity < capacity:
        raise RuntimeError(f"GPU collision buffer has {contact_capacity} slots, solver requires {capacity}")
    print(f"GPU_CONTACT_CAPACITY solver={capacity} collision={contact_capacity}", flush=True)
    view = tensors.create_simulation_view("warp", stage_id=-1, backend="newton")
    view.set_subspace_roots("/")
    paths = [mapping.get(path, path) for path in spec["objects"].values()]
    objects = view.create_rigid_body_view(paths)
    order = [list(objects.prim_paths).index(path) for path in paths]
    servo_evidence = {}
    online_options = {"online": online} if online is not None else {}
    apply, joints, commands = robot_targets(view, spec, mapping, compiled / "source", controls,
                                            solver_model=runtime.solver.mj_model,servo_evidence=servo_evidence,
                                            body_labels=list(map(str,runtime.model.body_label)),
                                            read_poses=lambda:runtime.state_0.body_q.numpy(), **online_options)
    if spec["evidence"].get("record_all_bodies") and any("initial" in robot for robot in spec["robots"]):
        # The tensor setter changes joint_q only. Compose link poses before recording frame zero
        # and before collision detection for the first servo step.
        initial = runtime.state_0
        newton.eval_fk(runtime.model, initial.joint_q, initial.joint_qd, initial)
        wp.synchronize_device("cuda:0")
    evidence = spec["evidence"]
    particle_config = None
    if evidence.get("particle_scene"):
        particle_config = read_json(compiled/"source"/evidence["particle_scene"])
    names = list(spec["objects"])
    filters = [mapping.get(path, path) for path in evidence.get("contact_filters", [])]
    sensors = [view.create_rigid_contact_view(mapping.get(path, path), filter_patterns=filters,
                                              max_contact_data_count=4096)
               for path in evidence.get("contact_sensors", [])]
    if any(sensor.sensor_count != 1 or sensor.filter_count != len(filters) for sensor in sensors):
        raise RuntimeError("Contact view count differs from the evidence specification")

    def samples():
        poses = objects.get_transforms().numpy()[order]
        velocities = objects.get_velocities().numpy()[order]
        contacts = [sensor.get_contact_force_matrix(dt=dt).numpy()[0] for sensor in sensors]
        q, qd = joints()
        return poses, velocities, q, qd, np.asarray(contacts)

    def state():
        return np.concatenate([getattr(data, name).numpy().ravel()
                               for name in ("qpos", "qvel", "time")])

    camera_tracks = {}
    if evidence.get("camera_trajectory"):
        from .contract import relative_file
        with np.load(relative_file(compiled / "source", evidence["camera_trajectory"]), allow_pickle=False) as tracks:
            camera_tracks = {name: tracks[name] for name in tracks.files}

    cameras = {name: (path, width * render_scale, height * render_scale)
               for name, (path, width, height) in spec["cameras"].items()}

    def render_recording(labels, poses, *, one_at_a_time=False, particle_trace=None, views=None):
        update_particles = None
        if particle_config:
            from .scene_particles import render_particles
            update_particles = render_particles(stage,particle_config,particle_trace or output/"scene-particle-trajectory.npz",len(poses),
                                                material_root=compiled/"source",material_override=cloth_appearance)
        kwargs = {"update_scene":update_particles} if update_particles else {}
        if "render_rt_subframes" in spec:
            kwargs["rt_subframes"] = spec["render_rt_subframes"]
        if one_at_a_time:
            videos = []
            for name in views or cameras:
                camera_spec = cameras[name]
                track = {name: camera_tracks[name]} if name in camera_tracks else {}
                videos.extend(render.write_trajectory_videos(stage, runtime, {name: camera_spec}, state, labels,
                                                             poses, track, output, spec["render_fps"],**kwargs))
            return videos
        tracks = {name: track[:len(poses)] for name, track in camera_tracks.items()} if online else camera_tracks
        return render.write_trajectory_videos(stage, runtime, cameras, state, labels,
                                              poses, tracks, output, spec["render_fps"],**kwargs)

    if render_external_cloth is not None:
        from .cloth_capture import verify_external_capture
        receipt = verify_external_capture(render_external_cloth,manifest)
        if not particle_config or any(row["kind"]!="deformable" for row in particle_config["particles"]):
            raise ValueError("External cloth rendering requires a cloth-only scene")
        with np.load(render_external_cloth/"render_trajectory.npz",allow_pickle=False) as archive:
            poses=archive["positions_rotations_xyzw"]
            labels=archive["body_paths"].tolist()
            if poses.shape!=(receipt["frames"],len(labels),7) or not np.isfinite(poses).all() or float(archive["fps"])!=receipt["fps"]:
                raise ValueError("External cloth robot trace does not match the video clock")
        videos=render_recording(labels,poses,one_at_a_time=True,
                                particle_trace=render_external_cloth/"scene-particle-trajectory.npz",
                                views=receipt["views"])
        write_json(output/"external-cloth-render.json",receipt | {"videos":videos})
        return

    if render_from is not None or render_diagnostic_from is not None:
        from .render_checkpoint import restore
        diagnostic_capture = render_diagnostic_from is not None
        metrics = restore(render_diagnostic_from or render_from, output, manifest, diagnostic=diagnostic_capture)
        with np.load(output / "render_trajectory.npz", allow_pickle=False) as records:
            poses = records["positions_rotations_xyzw"]
            labels = records["body_paths"].tolist()
            stride = spec["physics_hz"] // spec["render_fps"]
            frames = (1 + spec["steps"] // stride if spec["render_initial"]
                      else (spec["steps"] + stride - 1) // stride)
            if diagnostic_capture:
                frames = metrics["diagnostic_frames"]
                camera_tracks = {name:track[:frames] for name,track in camera_tracks.items()}
            if (poses.shape != (frames, len(labels), 7) or not np.isfinite(poses).all()
                    or float(records["fps"]) != spec["render_fps"]):
                raise ValueError("Invalid recorded state or render clock")
            if deferred:
                if diagnostic_capture:
                    write_json(output / "solver-metrics.json", metrics)
                return
            if visual_optics is not None or render_scale != 1:
                edits = {}
                if visual_optics is not None:
                    from .visual_optics import apply_reviewed_optics
                    edits = read_json(visual_optics)
                    apply_reviewed_optics(stage, edits)
                videos = render_recording(labels, poses)
                write_json(output / "visual-replay.json", {"source_compiled_key": manifest["key"],
                           "optical_edits": edits, "render_scale": render_scale,
                           "rt_subframes": render.final_rt_subframes(spec.get("render_rt_subframes")),
                           "frames": frames, "videos": videos})
                return
            videos = render_recording(labels, poses, one_at_a_time=True)
        report = "diagnostic-render.json" if diagnostic_capture else "physics.json"
        write_json(output / report, dict(metrics, renderer="rtx", ngx_quality=True,
                   rt_subframes=render.final_rt_subframes(spec.get("render_rt_subframes")),
                   rendering_state_unchanged=True, videos=videos, resumed_render=True))
        print("Recovered all RTX views from verified Newton states", flush=True)
        return

    timings, solver_timings, rows = [], [], []
    peak, penetration, samples_read = 0, 0.0, 0
    worst_contact = {}
    first_excess_contact = {}
    geom_shapes = runtime.solver.mjc_geom_to_newton_shape.numpy().reshape(-1)
    shape_names = runtime.model.shape_label
    from .asset_contacts import AssetContacts
    authored = compiled / "source" / "asset-specs.json"
    asset_contacts = AssetContacts(read_json(authored), mapping, shape_names, geom_shapes) if authored.is_file() else None
    solver_step = runtime.solver.step

    def measure_solver_step(*args, **kwargs):
        nonlocal peak, penetration, samples_read
        called_dt=kwargs.get("dt",args[-1] if args else None)
        if called_dt is None or not np.isclose(float(called_dt),dt/substeps,atol=1e-9,rtol=1e-6):
            raise RuntimeError(f"Newton solver received an unexpected substep duration {called_dt}")
        start = perf_counter()
        solver_step(*args, **kwargs)
        wp.synchronize_device("cuda:0")
        solver_timings.append(1000 * (perf_counter() - start))
        count = int(data.nacon.numpy()[0])
        if count < 0:
            raise RuntimeError(f"Invalid GPU contact count {count}")
        peak = max(peak, count)
        dist = data.contact.dist.numpy()[:min(count, capacity)]
        if not np.isfinite(dist).all() or not np.isfinite(state()).all():
            raise RuntimeError(f"Non-finite GPU state at solver substep {samples_read}")
        if asset_contacts is not None and count:
            pairs = data.contact.geom.numpy()[:len(dist)]
            asset_contacts.add(samples_read - spec["settle_steps"]*substeps, pairs, dist)
        depth = -float(dist.min(initial=0))
        if depth > penetration:
            penetration = depth
            row = int(dist.argmin())
            pair = data.contact.geom.numpy()[row]
            labels = []
            for geom in pair:
                shape = int(geom_shapes[geom]) if 0 <= geom < len(geom_shapes) else -1
                labels.append(str(shape_names[shape]) if 0 <= shape < len(shape_names) else None)
            worst_contact.update(substep=samples_read, penetration_m=depth, shapes=labels)
            if not first_excess_contact and depth > spec.get("max_penetration_m",.01):
                first_excess_contact.update(worst_contact)
        samples_read += 1

    stride = spec["physics_hz"] // spec["render_fps"]
    body_labels = tuple(runtime.model.body_label)
    render_poses = []
    runtime.solver.step = measure_solver_step
    boundary = None
    particles = None
    if particle_config:
        from .scene_particles import ParticleScene
        review_cloth_contact=any((asset.get("cloth_validation") or {}).get(key)
                                 for asset in particle_config["particles"]
                                 for key in ("manipulation_review","pad_retreat_review"))
        particles = ParticleScene(particle_config,runtime,mapping,dt,evidence["contact_filters"],
                                  capture_cloth_boundary=diagnostic_frames is not None or full_cloth_boundary or review_cloth_contact,
                                  boundaries_only=full_cloth_boundary)
        if vessel_reference is not None:
            particles.set_reference(vessel_reference,dt,total_steps)
        print("PARTICLE_SOLVERS_READY",flush=True)
    elif full_cloth_boundary or vessel_reference is not None:
        raise ValueError("Cloth boundary and fixed-vessel diagnostics require a coupled scene")
    elif diagnostic_frames is not None and not evidence.get("record_all_bodies"):
        raise ValueError("Rigid diagnostics require recorded body poses")
    if online is not None:
        refresh_particles = None
        if particles:
            from .scene_particles import live_particle_renderer
            refresh_particles = live_particle_renderer(stage, particle_config, particles, compiled / "source")
        observe = online.capture(stage, runtime, spec["cameras"], state, camera_tracks, stride, refresh_particles)

    def checkpoint(step):
        if boundary is None or not evidence.get("record_all_bodies"):
            return
        last = rows[-1] if rows else boundary
        poses = last[0]
        joint_values = last[2]
        detail = dict(physics_step=step, contacts_peak=peak, contacts_capacity=capacity,
                      worst_contact=worst_contact, object_xyz_m=dict(zip(names,poses[:,:3].tolist())))
        # Both hands can have identically named joints. Keep an ordered qualified copy for diagnostics.
        detail["joint_positions"] = {robot["path"]+"/"+name:float(value)
            for (robot,name),value in zip(((r,j) for r in spec["robots"] for j in r["dofs"]),joint_values)}
        detail["first_contact_over_penetration_limit"] = first_excess_contact
        write_json(output/"last-finite-state.json", detail)
        if render_poses and spec["render_initial"]:
            np.savez_compressed(output/"partial-initial-bodies.npz",body_paths=list(map(str,body_labels)),
                                positions_rotations_xyzw=np.asarray(render_poses[:1]))
        from .partial_replay import save_prefix
        save_prefix(output,boundary,rows,spec["control_stride"],dt,names,commands,servo_evidence)

    for step in range(-spec["settle_steps"], total_steps):
        if step == 0:
            if welds is not None:
                welds.mark_control_start(spec["control_stride"], substeps)
            boundary = samples()
            if spec["render_initial"]:
                render_poses.append(runtime.state_0.body_q.numpy().copy())
                if particles:
                    particles.sample(runtime)
        if step >= 0 and step % spec["control_stride"] == 0:
            index = step // spec["control_stride"]
            if online is not None:
                action = online.boundary(index, joints, observe)
                if action is None:
                    break
                commands[index] = action
            apply(index)
        wp.synchronize_device("cuda:0")
        previous_time = data.time.numpy()[0]
        previous_samples = samples_read
        start = perf_counter()
        try:
            sim.step()
        except RuntimeError:
            checkpoint(step-1)
            raise
        wp.synchronize_device("cuda:0")
        timings.append(1000 * (perf_counter() - start))
        current_time = data.time.numpy()[0]
        if samples_read - previous_samples != substeps or not clock_advanced(previous_time,current_time,dt,substeps):
            checkpoint(step-1)
            raise RuntimeError(f"Newton did not advance by {dt} s at physics step {step}. "
                               f"Solver clock {float(previous_time)} to {float(current_time)}. "
                               f"Observed {samples_read-previous_samples} of {substeps} solver substeps")
        row = samples()
        if not all(np.isfinite(array).all() for array in row):
            checkpoint(step-1)
            raise RuntimeError(f"Non-finite GPU state at physics step {step}")
        if particles:
            particles.advance(runtime,step)
        if step >= 0:
            rows.append(row)
            if (step + int(spec["render_initial"])) % stride == 0:
                render_poses.append(runtime.state_0.body_q.numpy().copy())
                if particles:
                    particles.sample(runtime,step)
        if (step + 1) % 240 == 0 or step + 1 == total_steps:
            print(f"PHYSICS_PROGRESS {samples_read // substeps}/{spec['settle_steps'] + total_steps}", flush=True)
            if particles:
                particles.progress(output)
    if online is not None:
        executed = len(rows) // spec["control_stride"]
        if len(rows) == spec["steps"]:
            online.boundary(executed, joints, observe, final=True)
        observe.close()
        if len(render_poses) < 2:
            return
        commands = commands[:executed]
        servo_evidence = {name: values[:executed] for name, values in servo_evidence.items()}
    if diagnostic_frames is not None:
        executed = (len(rows)+spec["control_stride"]-1)//spec["control_stride"]
        commands = commands[:executed]
        servo_evidence = {name: values[:executed] for name, values in servo_evidence.items()}
    expected_steps = (len(rows) if online is not None else total_steps) + spec["settle_steps"]
    if samples_read != expected_steps * substeps:
        raise RuntimeError(f"Expected {expected_steps * substeps} solver samples, got {samples_read}")
    if welds is not None:
        welds.write_report(output / "weld_breaks.json", cuda_graph_used=runtime.graph is not None)
    if deferred or evidence.get("record_all_bodies"):
        np.savez_compressed(output / "render_trajectory.npz", body_paths=list(map(str, body_labels)),
                            positions_rotations_xyzw=render_poses, fps=spec["render_fps"])
    particle_measurements = particles.save(output) if particles and not full_cloth_boundary else None

    poses, velocities, q, qd, contacts = map(np.stack, zip(boundary, *rows))
    poses = poses[..., [0, 1, 2, 6, 3, 4, 5]]
    times = np.arange(len(poses)) * dt
    selection = slice(None, None, spec["control_stride"])
    tracks = dict(object_names=names, time=times, timestamps=times[selection], q=q, qd=qd,
                  joint_position=q[selection], joint_velocity=qd[selection], controls=commands,
                  object_poses=poses[1:], object_velocities=velocities[1:])
    tracks.update(servo_evidence)
    for field, params in evidence.get("pose_fields", {}).items():
        indices = [names.index(name) for name in params["objects"]]
        selected = poses[:, indices, :3] if params["component"] == "position" else poses[:, indices, 3:]
        tracks[field] = selected[:, 0] if params.get("single", False) else selected
    if sensors:
        tracks[evidence.get("contact_field", "contact_forces")] = contacts
    source = compiled / "source"
    binding_files = evidence.get("binding_files", [])
    if binding_files:
        for filename in binding_files:
            shutil.copyfile(source / filename, output / filename)
        write_json(output / "source_hashes.json", {name: manifest["inputs"]["program"][name] for name in binding_files})
    shutil.copytree(source, output / "source")
    for name in ("assembly.usda", "audit.json", "path_map.json"):
        shutil.copyfile(compiled / name, output / name)
    shutil.copyfile(compiled / "assembly.usda", output / "scene.usda")
    np.savez_compressed(output / "robot_trajectory.npz", **tracks)
    if asset_contacts is not None:
        asset_contacts.save(output, spec["physics_hz"], substeps)
    solver_metrics=dict(
        compiled_key=manifest["key"], usd_concurrency=1, finite=True,
        pxr_work_thread_limit=1, scene_warmup_updates=5, physics_hz=spec["physics_hz"],
        render_fps=spec["render_fps"], render_stride_steps=stride,
        steps=expected_steps, solver_samples=samples_read,
        contacts_peak=peak, contacts_capacity=capacity, collision_buffer_capacity=contact_capacity,
        max_penetration_m=penetration, worst_contact=worst_contact, first_contact_over_penetration_limit=first_excess_contact, median_ms=float(np.median(timings)),
        p95_ms=float(np.percentile(timings, 95)), solver_substep_median_ms=float(np.median(solver_timings)),
        solver_substep_p95_ms=float(np.percentile(solver_timings, 95)), solver=readback)
    if full_cloth_boundary:
        frames=1 + total_steps//stride
        if len(render_poses)!=frames:
            raise ValueError("Full cloth boundary and source rendering clock differ")
        particles.cloth_boundary.save(output,spec,expected_steps,manifest["key"])
        write_json(output/"full-cloth-boundary.json",dict(solver_metrics, source_frames=frames,
                    kind="rigid_boundary_only"))
        return
    if diagnostic_frames is not None:
        if len(render_poses) != diagnostic_frames:
            raise ValueError("Diagnostic output and requested clock differ")
        if particles and particles.cloth_boundary is not None:
            particles.cloth_boundary.save(output,spec,expected_steps,manifest["key"])
        write_json(output / "diagnostic.json", dict(solver_metrics, scene_particles=particle_measurements,
                   diagnostic_frames=diagnostic_frames, fixed_vessels=vessel_reference is not None))
        print("Source-aligned short diagnostic complete",flush=True)
        return
    if particles and particles.cloth_boundary is not None:
        particles.cloth_boundary.save(output,spec,expected_steps,manifest["key"])
        write_json(output/"full-cloth-boundary.json",dict(solver_metrics,source_frames=len(render_poses),
                   kind="coupled_cloth_boundary"))
    # Keep measured physics when RTX fails or a shared GPU loses memory before the final readback.
    if deferred or evidence.get("record_all_bodies"):
        from .render_checkpoint import seal
        if particle_measurements:
            solver_metrics["scene_particles"] = particle_measurements
        seal(output, solver_metrics)
    if deferred:
        return
    videos = render_recording(body_labels, render_poses)
    if samples_read != expected_steps * substeps:
        raise RuntimeError("Solver advanced while rendering the recorded trajectory")
    write_json(output / "physics.json", dict(solver_metrics, renderer="rtx", ngx_quality=True,
                                             rendering_state_unchanged=True, videos=videos))
    print("Newton replay evidence written", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiled", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--render-from", type=Path)
    parser.add_argument("--render-scale", type=int, default=1, help="Integer raster scale for a sealed recording")
    parser.add_argument("--visual-optics", type=Path, help="Replay a sealed trajectory with session-only material edits")
    parser.add_argument("--render-diagnostic-from",type=Path)
    parser.add_argument("--cloth-appearance",type=Path)
    parser.add_argument("--diagnostic-frames", type=int)
    parser.add_argument("--vessel-reference", type=Path)
    parser.add_argument("--full-cloth-boundary",action="store_true")
    parser.add_argument("--render-external-cloth",type=Path)
    args = parser.parse_args()
    code = 0
    try:
        replay(**vars(args))
    except Exception as error:
        code = 2 if isinstance(error, Blocked) else 1
        status = "BLOCKED" if code == 2 else "FAILED"
        traceback.print_exc()
        write_json(args.output / "failure.json", {"status": status, "detail": str(error)})
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        # Bypass Kit's exit handlers after the evidence and subprocesses are closed.
        os._exit(code)


if __name__ == "__main__":
    main()
