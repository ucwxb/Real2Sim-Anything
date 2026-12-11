"""Replay recorded rigid-body controls with Newton Steel and its USD-bound cameras."""
import argparse
import json
import shutil
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class RobotDrives:
    def __init__(self, builder, robots):
        import newton

        self.controls = []
        self.gravity_joints = []
        parents = dict(zip(builder.joint_child, builder.joint_parent))
        for robot in robots:
            if robot.get("opening_drive"):
                raise ValueError("This position replay requires joint-space controls")
            names = robot["dofs"]
            lookup = {label.split("/")[-1]: i for i, label in enumerate(builder.joint_label)
                      if label.startswith(robot["path"].rstrip("/") + "/")}
            mechanics = robot.get("joint_mechanics", {})
            for name, reference in mechanics.get("joints", {}).items():
                dof = builder.joint_qd_start[lookup[name]]
                actual = [builder.joint_armature[dof], builder.joint_damping[dof]]
                if not np.allclose(actual, reference):
                    raise ValueError(f"Imported inertia or passive damping differs for {name}: {actual}")
            for name, relation in mechanics.get("followers", {}).items():
                follower = lookup[name]
                if (builder.joint_mimic_joint[follower] != lookup[relation["driver"]]
                        or not np.allclose(builder.joint_mimic_coeffs[follower], [0., relation["slope"]])):
                    raise ValueError(f"Imported gripper linkage differs for {name}")
            for name, value in robot.get("passive_initial", {}).items():
                builder.joint_q[builder.joint_q_start[lookup[name]]] = value
            for column, name in enumerate(names):
                joint = lookup[name]
                if builder.joint_type[joint] not in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
                    raise ValueError(f"Expected a scalar robot drive at {name}")
                q = builder.joint_q_start[joint]
                dof = builder.joint_qd_start[joint]
                builder.joint_q[q] = robot["initial"][column]
                builder.joint_target_ke[dof] = robot["stiffnesses"][column]
                builder.joint_target_kd[dof] = robot["dampings"][column]
                builder.joint_target_mode[dof] = newton.JointTargetMode.POSITION
                if "max_forces" in robot:
                    builder.joint_effort_limit[dof] = robot["max_forces"][column]
                self.controls.append((joint, dof))
                if name in robot.get("gravity_compensation_dofs", []):
                    if builder.joint_type[joint] != newton.JointType.REVOLUTE:
                        raise ValueError("Gravity compensation currently requires a revolute drive")
                    descendants = []
                    for body in builder.joint_child:
                        ancestor = body
                        while ancestor >= 0 and ancestor != builder.joint_child[joint]:
                            ancestor = parents.get(ancestor, -1)
                        if ancestor >= 0:
                            descendants.append(body)
                    self.gravity_joints.append((joint, dof, descendants))
        self.parents = np.asarray(builder.joint_parent)
        self.frames = np.asarray(builder.joint_X_p)
        self.axes = np.asarray(builder.joint_axis)
        self.mass = np.asarray(builder.body_mass)
        self.com = np.asarray(builder.body_com)

    def apply(self, state, model, control, targets):
        target = control.joint_target_q.numpy()
        starts = model.joint_target_q_start.numpy()
        for (joint, _), value in zip(self.controls, targets, strict=True):
            target[starts[joint]] = value
        if self.gravity_joints:
            poses = state.body_q.numpy()
            rotations = Rotation.from_quat(poses[:, 3:])
            centers = rotations.apply(self.com) + poses[:, :3]
            forces = self.mass[:, None] * model.gravity.numpy()[0]
            gains = model.joint_target_ke.numpy()
            for joint, dof, descendants in self.gravity_joints:
                parent = self.parents[joint]
                frame = self.frames[joint]
                axis = Rotation.from_quat(frame[3:]).apply(self.axes[dof])
                anchor = frame[:3]
                if parent >= 0:
                    axis = rotations[parent].apply(axis)
                    anchor = poses[parent, :3] + rotations[parent].apply(anchor)
                torque = np.cross(centers[descendants] - anchor, forces[descendants]).sum(axis=0)
                target[starts[joint]] -= torque @ axis / gains[dof]
        control.joint_target_q.assign(target)


def render_views(model, poses, particles, config, spec, output):
    import newton
    from newton.sensors import SensorCamera
    from PIL import Image

    if particles:
        # A separate display model keeps visual markers out of the rigid solve.
        display = newton.ModelBuilder()
        display.add_usd(str(config / "scene.usda"), collapse_fixed_joints=False)
        for record, *_ in particles.records:
            name = record["name"]
            radius = record["parameters"]["particle_spacing_m"] * .45
            for position in particles.frames[name][0]:
                display.add_particle(tuple(position), (0., 0., 0.), mass=0., radius=radius)
        display_model = display.finalize(device=model.device)
        if list(display_model.body_label) != list(model.body_label):
            raise ValueError("Render model body paths differ from physics")
        model = display_model
    state = model.state()
    for label, (path, w, h) in spec["cameras"].items():
        camera = SensorCamera(model, cameras=path, width=w, height=h)
        camera.create_default_light()
        color = camera.allocate_image_color()
        movie = output / (label + ".mp4")
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                "-pixel_format", "rgba", "-video_size", f"{w}x{h}", "-framerate",
                str(spec["render_fps"]), "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            try:
                for index, frame in enumerate(poses):
                    state.body_q.assign(frame)
                    model.bvh_refit_shapes(state)
                    if particles:
                        points = np.concatenate([frames[index] for frames in particles.frames.values()])
                        state.particle_q.assign(points)
                        model.bvh_refit_particles(state)
                    camera.update(state, color_image=color)
                    pixels = color.numpy().view(np.uint8).reshape(h, w, 4)
                    encoder.stdin.write(pixels.tobytes())
                Image.fromarray(pixels[:, :, :3]).save(output / (label + ".png"))
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Failed to encode {movie}")


class ContactForces:
    def __init__(self, model, spec):
        bodies = list(model.body_label)
        import warp as wp
        self.wp = wp
        self.shape_bodies = model.shape_body
        evidence = spec["evidence"]
        sensors = evidence.get("contact_sensors", [])
        filters = evidence.get("contact_filters", [])
        self.names = [next(name for name, value in spec["objects"].items() if value == path)
                      for path in sensors]
        self.indices = []
        for paths in (sensors, filters):
            lookup = np.full(len(bodies), -1, dtype=np.int32)
            for i, path in enumerate(paths):
                lookup[bodies.index(path)] = i
            self.indices.append(wp.array(lookup, dtype=int, device=model.device))
        self.data = wp.zeros((spec["steps"]+1, len(sensors), len(filters)), dtype=wp.vec3, device=model.device)

    def sample(self, contacts, observables, weight, tick):
        from .steel_forces import accumulate_pair_forces
        if not self.names or not self.data.shape[2]:
            return
        self.wp.launch(accumulate_pair_forces, dim=contacts.rigid_contact_max,
                       inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0,
                               contacts.rigid_contact_shape1, self.shape_bodies, *self.indices,
                               observables.contact_f, weight, tick, self.data], device=self.data.device)



def replay(source, output, device="cpu", frames=None, *, sensor_capture=True):
    import newton
    import warp as wp
    from .contract import digest, inventory, read_spec, relative_file, solver_substeps
    from .scene_particles import ParticleScene

    spec = read_spec(source)
    if spec["settle_steps"]:
        raise ValueError("Steel replay requires an explicit recorded starting pose")
    evidence = spec.get("evidence", {})
    for feature in ("camera_trajectory", "breakable_welds"):
        if evidence.get(feature) or spec.get(feature):
            raise ValueError(f"Steel rigid replay does not support {feature}")
    if spec.get("initial_state"):
        raise ValueError("This replay reads the initial body poses authored in the USD")
    controls = relative_file(source, spec["controls"])
    if controls.suffix == ".npz":
        with np.load(controls, allow_pickle=False) as archive:
            commands = archive["controls"]
    else:
        commands = np.asarray(json.loads(controls.read_text()), dtype=float)
    stride = spec["control_stride"]
    expected = (spec["steps"] // stride, sum(len(robot["dofs"]) for robot in spec["robots"]))
    if spec["steps"] % stride or commands.shape != expected or not np.isfinite(commands).all():
        raise ValueError(f"Expected finite recorded controls of shape {expected}")
    if frames is not None and not 1 <= frames <= len(commands):
        raise ValueError("frames must be within the recorded trajectory")
    if frames:
        commands = commands[:frames]
    output.mkdir(parents=True, exist_ok=False)
    wp.set_device(device)
    builder = newton.ModelBuilder()
    # Contact detection distances are in metres. Keep authored per-shape gaps;
    # use a millimetre fallback for the gripper and tabletop assets.
    builder.rigid_gap = .001
    builder.add_usd(str(source / "scene.usda"), collapse_fixed_joints=False)
    drives = RobotDrives(builder, spec["robots"])
    model = builder.finalize(device=device)
    rows = min(8192, 2 * spec["nconmax"])
    solver = newton.solvers.SolverSteel(model, articulation_constraint_max=rows, free_body_constraint_max=rows)
    state, next_state, control = model.state(), model.state(), model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    forces = ContactForces(model, spec)
    observables = solver.observables(kinds={newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
    subdivisions = solver_substeps(spec)
    dt = 1 / spec["physics_hz"]
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    if spec["render_fps"] * stride != spec["physics_hz"]:
        raise ValueError("Camera and control sampling rates must match for this replay")
    particle_scene = None
    runtime = SimpleNamespace(model=model, state_0=state)
    if evidence.get("particle_scene"):
        config = json.loads(relative_file(source, evidence["particle_scene"]).read_text())
        if any(row["kind"] != "fluid" or row["solver"] != "pbf" for row in config["particles"]):
            raise ValueError("Steel particle replay supports PBF liquid")
        particle_scene = ParticleScene(config, runtime, {}, 1 / spec["physics_hz"], [])
        particle_scene.sample(runtime)
    positions = np.asarray([builder.joint_q_start[joint] for joint, _ in drives.controls], dtype=int)
    velocities = np.asarray([dof for _, dof in drives.controls], dtype=int)
    q_samples = [state.joint_q.numpy()[positions]]
    qd_samples = [state.joint_qd.numpy()[velocities]]
    poses = [state.body_q.numpy()]
    for index, command in enumerate(commands):
        drives.apply(state, model, control, command)
        for substep in range(stride):
            for _ in range(subdivisions):
                pipeline.collide(state, contacts)
                solver.step(state, next_state, control, contacts, dt / subdivisions, observables=observables)
                state, next_state = next_state, state
                forces.sample(contacts, observables, 1 / subdivisions, index * stride + substep + 1)
            if particle_scene:
                runtime.state_0 = state
                particle_scene.advance(runtime, index * stride + substep)
        solver.check_constraint_capacity()
        current = state.body_q.numpy()
        if not np.isfinite(current).all():
            raise ValueError(f"Nonfinite transform at control frame {index}")
        poses.append(current)
        q_samples.append(state.joint_q.numpy()[positions])
        qd_samples.append(state.joint_qd.numpy()[velocities])
        if particle_scene:
            particle_scene.sample(runtime)
    np.savez_compressed(output / "render_trajectory.npz", body_paths=model.body_label,
                        positions_rotations_xyzw=poses, fps=spec["render_fps"])
    measured_forces = forces.data.numpy()[:len(commands) * stride + 1]
    times = np.arange(len(measured_forces)) * dt
    np.savez_compressed(output / "robot_trajectory.npz", time=times, timestamps=times[::stride],
                        contact_forces=measured_forces, object_names=forces.names, controls=commands,
                        joint_position=q_samples, joint_velocity=qd_samples)
    (output / "source").mkdir()
    shutil.copyfile(source / "task_spec.json", output / "source/task_spec.json")
    if particle_scene:
        particle_scene.save(output)
    if sensor_capture:
        render_views(model, poses, particle_scene, source, spec, output)
    receipt = dict(solver="newton-steel", renderer="newton-sensor-camera" if sensor_capture else None,
                   source_digest=digest(inventory(source)), device=device,
                   physics_steps=len(commands) * stride, solver_substeps=subdivisions, recorded_control_frames=len(commands),
                   total_control_frames=expected[0], cameras=list(spec["cameras"]),
                   coupled_joints=(int(np.count_nonzero(model.joint_mimic_joint.numpy() >= 0))
                                   if model.joint_mimic_joint is not None else 0))
    (output / "native_replay.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frames", type=int, help="Limit the number of recorded controls")
    args = parser.parse_args()
    print(json.dumps(replay(args.solution, args.out, args.device, args.frames), indent=2))


if __name__ == "__main__":
    main()
