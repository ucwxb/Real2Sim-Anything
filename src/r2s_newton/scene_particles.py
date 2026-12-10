"""Advance nonrigid bodies against the actual Newton replay poses and record them for RTX."""
from pathlib import Path

import numpy as np

from .contract import read_json, write_json
from .soft_contact_order import order_soft_contacts


def transform(wp, row):
    return wp.transform(wp.vec3(*row[:3]),wp.quat(*row[3:]))


class ParticleScene:
    def __init__(self, config, runtime, path_map, dt, fingers, *, capture_cloth_boundary=False,
                 boundaries_only=False):
        import newton
        import warp as wp

        self.wp = wp
        self.dt = dt
        self.records = []
        self.frames = {}
        self.vessel_poses = {}
        self.rates = {}
        self.pinches = {}
        self.strain_limits = {}
        self.held_material_limits = {}
        self.swept_supports = {}
        self.strain_after_pinch = set()
        self.reference = {}
        self.cloth_boundary = None
        if boundaries_only and (not capture_cloth_boundary or any(row["kind"]!="deformable" for row in config["particles"])):
            raise ValueError("A cloth-only boundary recording requires deformable assets")
        if capture_cloth_boundary and any(row["kind"]=="deformable" for row in config["particles"]):
            from .cloth_boundary import ClothBoundary
            self.cloth_boundary = ClothBoundary()
        rigid = runtime.model
        initial = runtime.state_0.body_q.numpy()
        labels = list(map(str,rigid.body_label))
        indices = {label:index for index,label in enumerate(labels)}
        self.step_index = 0
        for record in config["particles"]:
            builder = newton.ModelBuilder()
            params = record["parameters"]
            interval = int(record.get("physics_stride",2))
            if interval<1:
                raise ValueError("Particle physics stride must be positive")
            self.rates[record["name"]] = interval
            linked = {}
            if record["kind"]=="deformable":
                boundary, name = self.cloth_boundary,record["name"]
                radius = params["particle_radius_m"]
                filters = {path_map.get(path,path) for path in fingers}
                transforms = rigid.shape_transform.numpy()
                scales = rigid.shape_scale.numpy()
                shape_bodies = rigid.shape_body.numpy()
                shape_types = rigid.shape_type.numpy()
                physical_shapes = (rigid.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
                pads = {}
                for index,label in enumerate(rigid.shape_label):
                    body = int(shape_bodies[index])
                    # A rendered finger and its collision proxy often occupy the same
                    # volume. Exporting both doubles its cloth contact and traction.
                    if body<0 or labels[body] not in filters or not physical_shapes[index]:
                        continue
                    if body not in linked:
                        linked[body] = builder.add_body(xform=transform(wp,initial[body]),is_kinematic=True)
                    cfg = newton.ModelBuilder.ShapeConfig(mu=1.05,margin=radius*.4,has_shape_collision=False)
                    xform = transform(wp,transforms[index])
                    scale = scales[index]
                    geo_type = int(shape_types[index])
                    if geo_type in (int(newton.GeoType.MESH),int(newton.GeoType.CONVEX_MESH)):
                        shape = rigid.shape_source[index]
                        # Mesh.finalize() replaces its Warp allocation. The rigid model retains the original pointer.
                        mesh = newton.Mesh(shape.vertices,shape.indices,compute_inertia=False,is_solid=shape.is_solid)
                        shape_index = builder.add_shape_mesh(linked[body],xform=xform,mesh=mesh,
                                               scale=wp.vec3(*scale),cfg=cfg)
                        if boundary is not None:
                            boundary.mesh(name,body,transforms[index],shape.vertices*scale,shape.indices,"pad")
                        if record.get("pinch_constraint"):
                            points = np.unique(shape.vertices*scale,axis=0)
                            pad = [tuple(wp.transform_point(xform,wp.vec3(*point))) for point in points]
                            pads.setdefault(body,[]).append((shape_index,pad))
                    elif geo_type==int(newton.GeoType.BOX):
                        builder.add_shape_box(linked[body],xform=xform,hx=scale[0],hy=scale[1],hz=scale[2],cfg=cfg)
                        if boundary is not None:
                            boundary.box(name,body,transforms[index],scale,"pad")
                if len(linked)!=len(filters):
                    raise ValueError("Cloth needs the physical collider on each gripper pad")
                low,high = np.asarray(record["support_bounds"])
                support_mu=float(record.get("support_friction",.55))
                if not np.isfinite(support_mu) or not 0.<=support_mu<=1.5:
                    raise ValueError("Invalid cloth-to-support friction")
                size = (high-low)/2
                center = (high+low)/2
                orientation = wp.quat_identity()
                support_box = record.get("support_box")
                if support_box is not None:
                    center,size = support_box["center_m"],support_box["half_size_m"]
                    orientation = wp.quat_from_axis_angle(wp.vec3(0.,0.,1.),float(np.radians(support_box["yaw_deg"])))
                builder.add_shape_box(-1,xform=wp.transform(wp.vec3(*center),orientation),
                                      hx=size[0],hy=size[1],hz=size[2],
                                      cfg=newton.ModelBuilder.ShapeConfig(mu=support_mu,has_shape_collision=False))
                if boundary is not None:
                    boundary.box(name,-1,[*center,*orientation],size,"support")
                for box in record.get("contact_boxes",()):
                    builder.add_shape_box(-1,xform=wp.transform(wp.vec3(*box["center_m"]),wp.quat(*box["orientation_xyzw"])),
                                          hx=box["half_size_m"][0],hy=box["half_size_m"][1],hz=box["half_size_m"][2],
                                          cfg=newton.ModelBuilder.ShapeConfig(mu=.55,has_shape_collision=False))
                    if boundary is not None:
                        boundary.box(name,-1,[*box["center_m"],*box["orientation_xyzw"]],box["half_size_m"],"obstacle")
                if boundaries_only:
                    continue
                rest = record["rest_xyz"] if record.get("separate_rest_shape") else record["initial_xyz"]
                builder.add_cloth_mesh(wp.vec3(0),wp.quat_identity(),1.,wp.vec3(0),rest,
                                       np.asarray(record["faces"]).flatten().tolist(),density=params["areal_density_kg_m2"],
                                       tri_ke=params["stretch"],tri_ka=params["stretch"],tri_kd=params["damping"],
                                       edge_ke=params["bend"],particle_radius=radius)
                if record.get("separate_rest_shape"):
                    reset_xyz = np.asarray(record["initial_xyz"],dtype=float)
                    if reset_xyz.shape != (len(builder.particle_q),3) or not np.isfinite(reset_xyz).all():
                        raise ValueError("Initial cloth shape must match the compiled material topology")
                    builder.particle_q[:] = [wp.vec3(*point) for point in reset_xyz]
                if record.get("flat_bending_rest"):
                    builder.edge_rest_angle[:]=[0.]*len(builder.edge_rest_angle)
                if "bend_multiplier_by_vertex" in record:
                    multiplier=np.asarray(record["bend_multiplier_by_vertex"])
                    if (multiplier.shape!=(len(record["initial_xyz"]),) or not np.isfinite(multiplier).all()
                            or np.any(multiplier<1.) or np.any(multiplier>8.)):
                        raise ValueError("Invalid seam bending reinforcement")
                    edge_scale=multiplier[np.asarray(builder.edge_indices,dtype=int)[:,2:4]].min(1)
                    builder.edge_bending_properties[:]=[(float(scale*ke),kd)
                          for scale,(ke,kd) in zip(edge_scale,builder.edge_bending_properties,strict=True)]
                if "particle_radii_m" in record:
                    radii=np.asarray(record["particle_radii_m"])
                    if (radii.shape!=(len(record["initial_xyz"]),) or not np.isfinite(radii).all()
                            or np.any(radii<radius) or np.any(radii>2*radius)):
                        raise ValueError("Invalid calibrated cloth hem collision envelope")
                    builder.particle_radius[:]=radii.tolist()
                for index in record["pins"]:
                    builder.particle_mass[index] = 0.
                builder.color(include_bending=True)
                model = builder.finalize()
                if record.get("swept_support_contact"):
                    yaw = np.radians(support_box["yaw_deg"]) if support_box else 0.
                    self.swept_supports[name] = (wp.clone(model.particle_q),wp.vec3(*center),
                                                 wp.vec3(*size),float(yaw))
                model.soft_contact_mu = .85
                model.soft_contact_ke = 3.e3 if record.get("pinch_constraint") else 1.e3
                model.soft_contact_kd = 1.
                solver = newton.solvers.SolverVBD(model,iterations=record.get("iterations",8),
                           integrate_with_external_rigid_solver=True,
                           particle_enable_self_contact=True,
                           particle_self_contact_radius=radius,particle_self_contact_margin=2.5*radius)
                if "strain_limit" in record:
                    from .cloth_strain import EdgeStrainLimit
                    self.strain_limits[record["name"]] = EdgeStrainLimit(record, model.device)
                if "held_path_strain_limit" in record:
                    from .cloth_strain import HeldMaterialLimit
                    if not record.get("pinch_constraint"):
                        raise ValueError("A held material limit requires a live pinch")
                    self.held_material_limits[name]=HeldMaterialLimit(record,model)
                if record.get("strain_after_first_pinch"):
                    if not record.get("pinch_constraint") or record["name"] not in self.strain_limits:
                        raise ValueError("Delayed cloth strain projection needs a pinch and a strain limit")
                    self.strain_after_pinch.add(record["name"])
                contacts = model.contacts()
                control = model.control()
                if record.get("pinch_constraint"):
                    from .cloth_grasp import ClothPatch, ClothPinch, SupportClearance
                    if len(pads)!=2:
                        raise ValueError("Cloth pinch requires both physical pad meshes")
                    patch = None
                    if "pinch_patch_span_m" in record:
                        patch = ClothPatch(rest,record["faces"],record["pinch_patch_span_m"],
                                           record.get("pinch_patch_clip_min_fraction"),
                                           expand_connected=record.get("pinch_expand_connected", False))
                    compliance=record.get("pinch_compliance")
                    table=None
                    if compliance is not None and "max_support_target_correction_m" in compliance:
                        if support_box is None:
                            raise ValueError("Support-aware pinch requires a calibrated support box")
                        table=SupportClearance(center,size,support_box["yaw_deg"],compliance["max_support_target_correction_m"])
                    self.pinches[record["name"]] = ClothPinch(wp,model,pads,radius*record.get("pinch_radius_scale",1.),
                                                             patch,compliance,table,record.get("finite_pad_capture",False))
            else:
                spacing = params["particle_spacing_m"]
                voxel = float(record.get("voxel_size_m",2*spacing))
                use_mpm = record.get("solver","implicit_mpm")=="implicit_mpm"
                if use_mpm:
                    newton.solvers.SolverImplicitMPM.register_custom_attributes(builder)
                vessel_origins = []
                meshes,wall_indices = [],[]
                for item in record["vessels"]:
                    path = path_map.get(item["path"],item["path"])
                    body = indices.get(path)
                    pose = initial[body] if body is not None else np.asarray(item["template_pose"],dtype=np.float32)
                    linked_body = -1
                    mesh_points = item["points"]
                    if body is not None:
                        linked[body] = linked_body = builder.add_body(xform=transform(wp,pose),is_kinematic=True)
                    else:
                        # A fixed vessel may be imported without a rigid body row.
                        world = transform(wp,pose)
                        mesh_points = [tuple(wp.transform_point(world,wp.vec3(*p))) for p in mesh_points]
                    vessel_origins.append(body)
                    mesh = newton.Mesh(mesh_points,np.asarray(item["faces"],dtype=np.int32).flatten(),
                                       compute_inertia=False,is_solid=True)
                    builder.add_shape_mesh(linked_body,mesh=mesh,cfg=newton.ModelBuilder.ShapeConfig(mu=.04,margin=.65*voxel))
                    meshes.append(mesh)
                    wall_indices.append(linked_body)
                if vessel_origins[0] is None:
                    raise ValueError("Liquid must be seeded inside a live source vessel")
                record["rigid_vessel_indices"] = vessel_origins
                source = transform(wp,initial[vessel_origins[0]])
                for point in record["initial_local_xyz"]:
                    builder.add_particle(wp.transform_point(source,wp.vec3(*point)),wp.vec3(0),
                                         spacing**3*params["density_kg_m3"],radius=.45*spacing)
                floor = record.get("floor_z_m",-.2)
                builder.add_ground_plane(height=floor,cfg=newton.ModelBuilder.ShapeConfig(mu=.12,margin=.65*voxel))
                model = builder.finalize()
                if use_mpm:
                    model.mpm.viscosity.fill_(params["viscosity_pa_s"])
                    model.mpm.tensile_yield_ratio.fill_(0.)
                    model.mpm.friction.fill_(0.)
                    solver = newton.solvers.SolverImplicitMPM(model,newton.solvers.SolverImplicitMPM.Config(
                        voxel_size=voxel,max_iterations=144,tolerance=1.e-6,air_drag=.03,
                        strain_basis=record.get("strain_basis","P0"),collider_velocity_mode="forward"))
                else:
                    from .liquid_pressure import LiquidPressure
                    if record["solver"]!="pbf":
                        raise ValueError("Unknown scene liquid solver")
                    solver = LiquidPressure(model,meshes,wall_indices,spacing,floor,params["viscosity_pa_s"],
                                            params["density_kg_m3"],record.get("collider_skin_scale",.43),
                                            record.get("min_separation_ratio",0.))
                contacts,control = None,None
            self.records.append((record,model,solver,contacts,control,linked,[model.state(),model.state()]))
            self.frames[record["name"]] = []
            if record["kind"]=="fluid":
                self.vessel_poses[record["name"]] = []
        if self.cloth_boundary is not None:
            self.cloth_boundary.sample(initial)

    def set_reference(self, path, dt, required_steps):
        if len(self.vessel_poses) != 1:
            raise ValueError("A fixed trajectory probe needs one liquid asset")
        with np.load(path,allow_pickle=False) as tracks:
            names = list(map(str,tracks["object_names"]))
            time = tracks["time"]
            if len(time)<required_steps+1 or not np.allclose(time[:required_steps+1],np.arange(required_steps+1)*dt):
                raise ValueError("Fixed vessel trajectory has a mismatched physics clock")
            for record,*_ in self.records:
                if record["kind"] != "fluid":
                    continue
                for body,vessel in zip(record["rigid_vessel_indices"],record["vessels"],strict=True):
                    if body is None:
                        continue
                    name = vessel["path"].split("/")[-1]
                    i = names.index(name)
                    poses = tracks["object_poses"][:required_steps,i][:,[0,1,2,4,5,6,3]]
                    speeds = tracks["object_velocities"][:required_steps,i]
                    if poses.shape!=(required_steps,7) or speeds.shape!=(required_steps,6) or not (
                            np.isfinite(poses).all() and np.isfinite(speeds).all()):
                        raise ValueError("Invalid fixed vessel trajectory")
                    self.reference[body] = poses,speeds

    def apply_reference(self, rigid_q, rigid_qd, step):
        if step is not None and step >= 0:
            for body,(poses,speeds) in self.reference.items():
                rigid_q[body] = poses[step]
                if rigid_qd is not None:
                    rigid_qd[body] = speeds[step]

    def advance(self, runtime, step=None):
        self.step_index += 1
        rigid_q = None
        if self.cloth_boundary is not None:
            rigid_q = runtime.state_0.body_q.numpy()
            self.cloth_boundary.sample(rigid_q)
        if not self.records:
            return
        if all(self.step_index%rate for rate in self.rates.values()):
            return
        if rigid_q is None:
            rigid_q = runtime.state_0.body_q.numpy()
        rigid_qd = runtime.state_0.body_qd.numpy()
        self.apply_reference(rigid_q,rigid_qd,step)
        for record,model,solver,contacts,control,links,states in self.records:
            interval = self.rates[record["name"]]
            if self.step_index%interval:
                continue
            particle_dt = self.dt*interval
            state,next_state = states
            q = np.asarray([rigid_q[k] for k in links],dtype=np.float32)
            qd = np.asarray([rigid_qd[k] for k in links],dtype=np.float32)
            state.clear_forces()
            next_state.body_q.assign(q)
            next_state.body_qd.assign(qd)
            if contacts is not None:
                # VBD takes old and new rigid poses. Query the current collider positions while retaining the old poses for friction.
                body_q, body_qd = state.body_q, state.body_qd
                state.body_q, state.body_qd = next_state.body_q, next_state.body_qd
                model.collide(state,contacts)
                state.body_q, state.body_qd = body_q, body_qd
                if record.get("order_soft_contacts"):
                    order_soft_contacts(contacts)
                pinch = self.pinches.get(record["name"])
                if pinch is not None:
                    pinch.update(state,contacts,rigid_q,self.step_index,particle_dt)
            else:
                state.body_q.assign(q)
                state.body_qd.assign(qd)
            solver.step(state,next_state,control,contacts,particle_dt)
            name = record["name"]
            if grip:=self.pinches.get(name):
                grip.project(next_state,particle_dt)
            strain = self.strain_limits.get(name)
            if strain is not None and (name not in self.strain_after_pinch or self.pinches[name].events):
                strain.apply(next_state,model.particle_inv_mass)
            if name in self.held_material_limits:
                self.held_material_limits[name].apply(next_state,self.pinches[name].indices)
            if name in self.swept_supports:
                from .cloth_strain import prevent_table_crossing
                previous,center,half,yaw = self.swept_supports[name]
                self.wp.launch(prevent_table_crossing,model.particle_count,inputs=[
                    previous,next_state.particle_q,next_state.particle_qd,model.particle_inv_mass,
                    model.particle_radius,center,half,yaw],device=model.device)
            if record["kind"]=="fluid" and record.get("solver","implicit_mpm")=="implicit_mpm":
                solver.project_outside(next_state,next_state,particle_dt,gap=4*record["parameters"]["particle_spacing_m"])
            states.reverse()
        if self.step_index==2:
            self.wp.synchronize_device(runtime.model.device)
            print("PARTICLE_FIRST_STEP_FINITE",flush=True)

    def sample(self, runtime, step=None):
        for record,_,_,_,_,_,states in self.records:
            name = record["name"]
            points = states[0].particle_q.numpy()
            if not np.isfinite(points).all():
                raise ValueError(f"Non-finite scene particle state for {name}")
            self.frames[name].append(points)
            if name in self.vessel_poses:
                poses = runtime.state_0.body_q.numpy()
                self.apply_reference(poses,None,step)
                self.vessel_poses[name].append([poses[idx] if idx is not None else item["template_pose"]
                         for idx,item in zip(record["rigid_vessel_indices"],record["vessels"])])

    def save(self, folder):
        trace = {name:np.asarray(values) for name,values in self.frames.items()}
        np.savez_compressed(folder/"scene-particle-trajectory.npz",**trace,
                            **{name+"_vessels":np.asarray(values) for name,values in self.vessel_poses.items()})
        measurements = {}
        for record,*_ in self.records:
            name = record["name"]
            xyz = trace[name]
            measurements[name] = {"frames":len(xyz),"particles":xyz.shape[1],"kind":record["kind"],
                                  "particle_rate_hz":round(1/(self.rates[name]*self.dt)),
                                  "min_z_m":float(xyz[:,:,2].min()),"max_z_m":float(xyz[:,:,2].max()),
                                  "initial_center_m":xyz[0].mean(0).tolist(),"final_center_m":xyz[-1].mean(0).tolist()}
            if name in self.pinches:
                measurements[name]["contact_pinch_events"] = self.pinches[name].events
                if self.pinches[name].finite_pad:
                    measurements[name]["rejected_pad_capture"]=self.pinches[name].rejected_capture
        write_json(folder/"scene-particle-physics.json",{"coupling":"rigid_kinematic_boundary_to_particles","assets":measurements})
        return measurements

    def progress(self, folder):
        current = {}
        for record,*_ in self.records:
            name = record["name"]
            points = self.frames[name]
            if not points:
                continue
            start,latest = points[0],points[-1]
            current[name] = {"frames":len(points),"current_centroid_m":latest.mean(0).tolist(),
                             "max_height_since_reset_m":float(np.max(np.asarray(points)[:,:,2])-start[:,2].max()),
                             "current_extent_m":np.ptp(latest,axis=0).tolist()}
            if name in self.pinches:
                current[name]["contact_pinch_events"] = self.pinches[name].events
                if self.pinches[name].finite_pad:
                    current[name]["rejected_pad_capture"]=self.pinches[name].rejected_capture
        write_json(folder/"scene-particle-progress.json",current)


def particle_geometry(stage, config, counts, *, material_root=None, material_override=None):
    from pxr import UsdGeom

    attributes = {}
    for row in config["particles"]:
        name = row["name"]
        point_count = counts[name]
        path = "/World/SceneParticles/"+name
        if row["kind"]=="deformable":
            geom = UsdGeom.Mesh.Define(stage,path)
            faces = np.asarray(row["faces"],dtype=np.int32)
            if (point_count!=len(row["initial_xyz"]) or faces.ndim!=2 or faces.shape[1]!=3
                    or not len(faces) or (faces<0).any() or (faces>=point_count).any()):
                raise ValueError(f"Cloth topology does not match the rendered trajectory for {name}")
            geom.CreateFaceVertexCountsAttr([3]*len(faces))
            geom.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
            geom.CreateDoubleSidedAttr(True)
            geom.CreateSubdivisionSchemeAttr("none")
            directory = None
            if material_override:
                if Path(name).name!=name:
                    raise ValueError("Invalid cloth name in material comparison")
                directory = material_override/name
            elif material_root and row.get("render_material"):
                relative = Path(row["render_material"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Cloth material must be packaged with the compiled scene")
                directory = material_root/relative
            if directory is not None and directory.is_dir():
                from .cloth_material import bind_terry
                reference=np.asarray(row.get("render_uv_reference_xyz",row["initial_xyz"]),dtype=float)
                if reference.shape!=(point_count,3) or not np.isfinite(reference).all():
                    raise ValueError(f"Cloth UV reference does not match rendered vertices for {name}")
                bind_terry(stage,geom,reference,directory)
            elif row.get("render_material") and not material_override:
                raise ValueError(f"Missing bound cloth material for {name}")
        else:
            geom = UsdGeom.Points.Define(stage,path)
            geom.CreateWidthsAttr([float(row["parameters"]["particle_spacing_m"])*1.6]*point_count)
            geom.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([.72])
        if "vertex_rgb" in row:
            if len(row["vertex_rgb"])!=point_count:
                raise ValueError(f"Expected one display color per rendered vertex for {name}")
            geom.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(row["vertex_rgb"])
        else:
            geom.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([row["color"]])
        attributes[name] = geom.CreatePointsAttr()
    return attributes


def update_points(attribute, points):
    from pxr import Vt
    attribute.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32)))


def live_particle_renderer(stage, config, particles, material_root):
    # Solvers swap their state buffers on advance. Read the current buffer at each observation.
    states = {row["name"]: states for row, *_, states in particles.records}
    counts = {name: len(pair[0].particle_q) for name, pair in states.items()}
    attributes = particle_geometry(stage, config, counts, material_root=material_root)

    def refresh():
        for name, pair in states.items():
            points = pair[0].particle_q.numpy()
            if not np.isfinite(points).all():
                raise ValueError(f"Non-finite live particle state for {name}")
            update_points(attributes[name], points)
    return refresh


def render_particles(stage, config, trajectory, expected_frames, *, material_root=None, material_override=None):
    with np.load(trajectory, allow_pickle=False) as states:
        tracks = {row["name"]: states[row["name"]] for row in config["particles"]}
    for name, points in tracks.items():
        if points.ndim != 3 or points.shape[2] != 3 or len(points) != expected_frames or not np.isfinite(points).all():
            raise ValueError(f"Incomplete rendered particle trajectory for {name}")
    attributes = particle_geometry(stage, config, {name: points.shape[1] for name, points in tracks.items()},
                                   material_root=material_root, material_override=material_override)

    def set_frame(index):
        for name, points in tracks.items():
            update_points(attributes[name], points[index])
    return set_frame
