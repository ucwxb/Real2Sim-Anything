"""Run paired Newton particle diagnostics in the pinned Isaac Sim container."""
import argparse
from pathlib import Path

import newton
import numpy as np
import warp as wp


def cloth(data):
    vertices = data["cloth_vertices"]
    faces = data["cloth_faces"]
    parameters = data["parameters"]
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.add_cloth_mesh(wp.vec3(0),wp.quat_identity(),1.,wp.vec3(0),vertices.tolist(),faces.flatten().tolist(),
                           density=float(parameters[0]),tri_ke=float(parameters[1]),tri_ka=float(parameters[1]),
                           tri_kd=float(parameters[3]),edge_ke=float(parameters[2]),particle_radius=float(parameters[4]))
    corner = int(data["corner"].item())
    builder.particle_mass[corner] = 0.
    builder.color(include_bending=True)
    model = builder.finalize()
    model.soft_contact_ke = 1.e3
    model.soft_contact_kd = 1.
    model.soft_contact_mu = .45
    solver = newton.solvers.SolverVBD(model,iterations=8,particle_enable_self_contact=True,
                                      particle_self_contact_radius=float(parameters[4]),
                                      particle_self_contact_margin=float(parameters[4]*2.5))
    contacts = model.contacts()
    control = model.control()
    state,next_state = model.state(),model.state()
    samples = [state.particle_q.numpy()]
    for step in range(240):
        state.clear_forces()
        model.collide(state,contacts)
        solver.step(state,next_state,control,contacts,1/240)
        state,next_state = next_state,state
        xyz = state.particle_q.numpy()
        time = (step+1)/240
        lift = .08*np.sin(np.pi*min(1,time/.80))**2
        xyz[corner] = vertices[corner]+[.65*lift,0,lift]
        state.particle_q.assign(xyz)
        if (step+1)%8==0:
            samples.append(xyz)
    return {"positions":np.asarray(samples),"faces":faces,"corner":corner,"fps":30}


def fluid(data):
    solver_type = newton.solvers.SolverImplicitMPM
    builder = newton.ModelBuilder()
    solver_type.register_custom_attributes(builder)
    parameters = data["parameters"]
    spacing,density,viscosity = map(float,parameters)
    voxel = float(data["voxel_size"].item()) if "voxel_size" in data else 2*spacing
    location = data["vessel_location"]
    walls = builder.add_body(xform=wp.transform(wp.vec3(*location),wp.quat_identity()),is_kinematic=True)
    source = newton.Mesh(data["source_vertices"],data["source_faces"].flatten(),
                         compute_inertia=False,is_solid=True)
    receiver = newton.Mesh(data["receiver_vertices"],data["receiver_faces"].flatten(),
                           compute_inertia=False,is_solid=True)
    no_friction = newton.ModelBuilder.ShapeConfig(mu=.04,margin=.65*voxel)
    builder.add_shape_mesh(body=walls,mesh=source,cfg=no_friction)
    builder.add_shape_mesh(body=-1,mesh=receiver,cfg=no_friction)
    builder.add_ground_plane(cfg=no_friction)
    for particle in data["seed"]:
        builder.add_particle(wp.vec3(*particle),wp.vec3(0),spacing**3*density,radius=.45*spacing)
    model = builder.finalize()
    model.mpm.viscosity.fill_(viscosity)
    model.mpm.tensile_yield_ratio.fill_(0.)
    model.mpm.friction.fill_(0.)
    config = solver_type.Config(voxel_size=voxel,max_iterations=80,tolerance=1.e-5)
    solver = solver_type(model,config)
    state,next_state = model.state(),model.state()
    trace = [state.particle_q.numpy()]
    poses = [state.body_q.numpy()[walls]]
    dt = 1/240
    for step in range(288):
        time = step*dt
        progress = np.clip((time-.25)/.43,0,1)
        angle = np.deg2rad(125.)*(3*progress**2-2*progress**3)
        speed = np.deg2rad(125.)*6*progress*(1-progress)/.43
        rotation = wp.quat_from_axis_angle(wp.vec3(0,1,0),float(angle))
        row = np.array([*location,*rotation],dtype=np.float32)
        for state_target in (state,next_state):
            transforms = state_target.body_q.numpy()
            transforms[walls] = row
            state_target.body_q.assign(transforms)
            velocities = state_target.body_qd.numpy()
            velocities[walls,4] = speed
            state_target.body_qd.assign(velocities)
        solver.step(state,next_state,None,None,dt)
        state,next_state = next_state,state
        solver.project_outside(state,state,dt,gap=2*voxel)
        if (step+1)%8==0:
            trace.append(state.particle_q.numpy())
            poses.append(row)
    return {"positions":np.asarray(trace),"vessel_poses":np.asarray(poses),"fps":30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("deformable","fluid"))
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    simulate = cloth if args.kind=="deformable" else fluid
    for arm in ("procedural","embodiedgen","reviewed"):
        data = args.folder/f"{arm}.npz"
        if not data.is_file():
            continue
        final = args.folder/f"{arm}-trace.npz"
        if final.is_file():
            continue
        with np.load(data,allow_pickle=False) as source:
            trace = simulate(source)
        if not np.isfinite(trace["positions"]).all():
            raise ValueError(f"{arm} particle diagnostic produced non-finite positions")
        np.savez_compressed(final,**trace)


if __name__=="__main__":
    main()
