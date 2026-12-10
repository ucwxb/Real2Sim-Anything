"""A sub-mesh pinch constraint activated by contact between the recorded jaws."""
from collections import defaultdict

import numpy as np


def clipped_area_fraction(face, axis, midpoint, half_gap, footprint=None):
    """Area inside the pad slab and, when supplied, the common finite pad footprint."""
    polygon=list(face)
    planes=[(axis,midpoint+half_gap),(-axis,half_gap-midpoint)]
    if footprint is not None:
        tangents,low,high=footprint
        for vector,minimum,maximum in zip(tangents,low,high):
            planes.extend(((vector,maximum),(-vector,-minimum)))
    for vector,limit in planes:
        if not polygon:
            return 0.
        clipped=[]
        for a,b in zip(polygon,polygon[1:]+polygon[:1]):
            da=limit-a@vector
            db=limit-b@vector
            if da>=0.:
                clipped.append(a)
            if (da>=0.)!=(db>=0.):
                clipped.append(a+(b-a)*da/(da-db))
        polygon=clipped
    if len(polygon)<3:
        return 0.
    polygon = np.asarray(polygon)
    area = np.linalg.norm(np.cross(polygon[1:-1]-polygon[0],polygon[2:]-polygon[0]),axis=1).sum()
    total = np.linalg.norm(np.cross(face[1]-face[0],face[2]-face[0]))
    return 0. if total<=1.e-10 else min(1.,float(area/total))


def shared_pad_footprint(vertices, axis, tangent, face_depth, margin):
    """Approximate the overlapping tangent-plane bounds of the two inward pad faces."""
    tangent=tangent-axis*(tangent@axis)
    if np.linalg.norm(tangent)<1.e-8:
        tangent=np.eye(3)[np.argmin(np.abs(axis))]
        tangent=tangent-axis*(tangent@axis)
    tangent=tangent/np.linalg.norm(tangent)
    vectors=np.stack((tangent,np.cross(axis,tangent)))
    ranges=[]
    for sign,pad in zip((1.,-1.),vertices):
        normal=sign*(pad@axis)
        near=pad[normal<=normal.min()+face_depth]
        if len(near)<3:
            return None
        local=near@vectors.T
        ranges.append((local.min(0),local.max(0)))
    low=np.maximum(ranges[0][0],ranges[1][0])
    high=np.minimum(ranges[0][1],ranges[1][1])
    if np.any(high<=low):
        return None
    return vectors,low-margin,high+margin


def nearest_held_material_paths(rest, faces, held):
    """Rest-edge distance to a held vertex, including across a continuous folded sheet."""
    from heapq import heapify, heappop, heappush
    edges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    neighbors=[[] for _ in rest]
    for (a,b),length in zip(edges,lengths,strict=True):
        neighbors[a].append((b,length))
        neighbors[b].append((a,length))
    distance=np.full(len(rest),np.inf)
    anchor=np.full(len(rest),-1,dtype=np.int32)
    distance[held]=0.
    anchor[held]=held
    queue=[(0.,int(v)) for v in held]
    heapify(queue)
    while queue:
        d,i=heappop(queue)
        if d>distance[i]:
            continue
        for j,length in neighbors[i]:
            trial=d+length
            if trial<distance[j]:
                distance[j]=trial
                anchor[j]=anchor[i]
                heappush(queue,(trial,j))
    return anchor,distance


class ClothPatch:
    """A finite pad-sized patch on one connected part of the rest surface."""

    def __init__(self, rest, faces, span, clip_fraction=None, *, expand_connected=False):
        self.rest = np.asarray(rest)
        self.span = float(span)
        if not np.isfinite(self.span) or self.span <= 0:
            raise ValueError("Cloth pinch patch span must be positive")
        if clip_fraction is not None and not .15<=float(clip_fraction)<=1.:
            raise ValueError("Cloth pinch clip fraction must be between .15 and 1")
        self.clip_fraction = clip_fraction
        self.faces = np.asarray(faces)
        area = np.cross(self.rest[self.faces[:,1]]-self.rest[self.faces[:,0]],
                        self.rest[self.faces[:,2]]-self.rest[self.faces[:,0]])
        self.area = np.linalg.norm(area,axis=-1)*.5
        self.incident = [[] for _ in rest]
        for index,face in enumerate(self.faces):
            for v in face:
                self.incident[v].append(index)
        self.incident = [np.asarray(row,dtype=np.intp) for row in self.incident]
        self.face_neighbors = None
        if expand_connected:
            incident_edges = defaultdict(list)
            for index, (a, b, c) in enumerate(self.faces):
                for edge in ((a, b), (b, c), (c, a)):
                    incident_edges[tuple(sorted(edge))].append(index)
            self.face_neighbors = [set() for _ in self.faces]
            for neighbors in incident_edges.values():
                # A non-manifold junction is not evidence of a continuous held layer.
                if len(neighbors) == 2:
                    left, right = neighbors
                    self.face_neighbors[left].add(right)
                    self.face_neighbors[right].add(left)

    def select(self, q, seeds, axis, jaw_midpoint, half_gap, footprint=None):
        # Neighboring vertices approximate the small surface between sampled contacts.
        # Restrict both rest and deformed separations so neither another folded layer
        # nor a long, already stretched edge can be picked up by proximity alone.
        expand = self.face_neighbors is not None and footprint is not None
        best_indices,best_area,best_overlap=None,0.,0.
        fractions={}  # A shared triangle has the same pad intersection for every seed in this contact.
        for seed in seeds:
            if expand:
                near = ((np.linalg.norm(q-q[seed], axis=-1)<=self.span)
                        & (np.linalg.norm(self.rest-self.rest[seed], axis=-1)<=self.span))
                rows = np.flatnonzero(near[self.faces].all(axis=1))
            else:
                rows = self.incident[seed]
                delta = q[self.faces[rows]]-q[seed]
                rest_delta = self.rest[self.faces[rows]]-self.rest[seed]
                rows = rows[(np.linalg.norm(delta,axis=-1)<=self.span).all(1)
                            & (np.linalg.norm(rest_delta,axis=-1)<=self.span).all(1)]
            faces = self.faces[rows]
            valid = self.area[rows]>1.e-10
            if self.clip_fraction is None and footprint is None:
                valid &= (np.abs((q[faces]-jaw_midpoint)@axis)<=half_gap).all(1)
            else:
                # The virtual support vertices need not all lie in the slab when
                # a finite part of the interpolated face is between both jaws.
                minimum=1. if self.clip_fraction is None else self.clip_fraction
                for i in rows[valid]:
                    if i not in fractions:
                        fractions[i]=clipped_area_fraction(q[self.faces[i]],axis,jaw_midpoint,half_gap,footprint)
                valid[valid]=[fractions[i]>=minimum-1.e-9 for i in rows[valid]]
            if not valid.any():
                continue
            selected = rows[valid]
            if expand:
                start = np.intersect1d(selected, self.incident[seed])
                if not len(start):
                    continue
                allowed = set(selected)
                pending=set(start.tolist())
                while pending:
                    frontier={min(pending)}
                    connected=set(frontier)
                    while frontier:
                        neighbors=set().union(*(self.face_neighbors[i] for i in frontier))
                        frontier=(neighbors & allowed)-connected
                        connected.update(frontier)
                    pending-=connected
                    component=sorted(connected)
                    overlap=sum(self.area[i]*fractions[i] for i in component)
                    if overlap>best_overlap:
                        best_indices=np.unique(self.faces[component])
                        best_area=float(self.area[component].sum())
                        best_overlap=overlap
            else:
                return np.unique(self.faces[selected]),float(self.area[selected].sum())
        return best_indices,best_area


def limited_grip_force(position, velocity, target, target_velocity, mass, dt, stiffness, damping, limit):
    """Implicit spring step with a finite total grip force, shared by patch mass."""
    weight=mass/mass.sum()
    delta_v=target_velocity-velocity
    force=(stiffness*(target-position+dt*delta_v)+damping*delta_v)*weight[:,None]
    force/=1.+dt*(damping+dt*stiffness)/mass.sum()
    lengths=np.linalg.norm(force,axis=1)
    return force*np.minimum(1.,limit*weight/np.maximum(lengths,1.e-12))[:,None]


def limited_patch_traction(position, velocity, target, target_velocity, mass, stiffness, damping, limit):
    """Apply the pad's total traction to the captured surface before the VBD solve."""
    weight=mass/mass.sum()
    force=(stiffness*(target-position)+damping*(target_velocity-velocity))*weight[:,None]
    total=float(np.linalg.norm(force,axis=1).sum())
    return force*min(1.,limit/max(total,1.e-12))


class SupportClearance:
    """Respect the same impenetrable top that collides with the simulated cloth, within its footprint."""

    def __init__(self, center, half_size, yaw_degrees, limit):
        self.center=np.asarray(center,dtype=float)
        self.half=np.asarray(half_size,dtype=float)
        yaw=float(np.deg2rad(yaw_degrees))
        self.xy=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        self.limit=float(limit)
        if (self.center.shape!=(3,) or self.half.shape!=(3,) or not np.isfinite(self.center).all()
                or not np.isfinite(self.half).all() or np.any(self.half<=0.) or not np.isfinite(yaw)
                or not 0.<self.limit<=.012):
            raise ValueError("Cloth pinch needs a calibrated support and a bounded contact correction")

    def compatible_target(self, target, radii):
        local=(target[:,:2]-self.center[:2])@self.xy
        above_support=(np.abs(local)<=self.half[:2]).all(1)
        correction=np.maximum(0.,self.center[2]+self.half[2]+radii-target[:,2])*above_support
        depth=float(correction.max(initial=0.))
        if depth>self.limit:
            return None,depth
        if depth==0.:
            return target,depth
        out=target.copy()
        out[:,2]+=correction
        return out,depth


class ClothPinch:
    def __init__(self, wp, model, pads, radius, patch=None, compliance=None, support=None, finite_pad=False):
        self.wp = wp
        self.model = model
        self.pads = [(body,[shape for shape,_ in shapes],np.concatenate([v for _,v in shapes]))
                     for body,shapes in pads.items()]
        self.radius = radius
        self.patch = patch
        self.mass = model.particle_mass.numpy()
        self.inverse = model.particle_inv_mass.numpy()
        self.indices = None
        self.local_points = None
        self.events = []
        self.compliance = compliance
        self.previous_target = None
        self.target = None
        self.peak_force_n = 0.
        self.peak_slip_m = 0.
        self.support = support
        self.finite_pad = finite_pad
        self.rejected_capture = None
        if finite_pad and patch is None:
            raise ValueError("A finite pad footprint requires a surface patch")
        self.support_depth_m = 0.
        self.radii = model.particle_radius.numpy() if support is not None else None
        self.response = "implicit_spring"
        if support is not None and compliance is None:
            raise ValueError("Support-aware targets require a compliant pinch")
        if compliance is not None:
            if (patch is None or not 0.<compliance["stiffness_n_m"]<=1000.
                    or not 0.<=compliance["damping_n_s_m"]<=5.
                    or not 0.<compliance["max_force_n"]<=5.
                    or not .003<=compliance["max_slip_m"]<=.04):
                raise ValueError("A compliant cloth grip requires a bounded bilateral force on a finite patch")
            self.response=compliance.get("response","projection" if "position_relaxation" in compliance else "implicit_spring")
            if self.response not in {"projection","implicit_spring","patch_traction"}:
                raise ValueError("Unknown cloth grip response")
            if self.response=="projection" and not (
                    0.<compliance["position_relaxation"]<1. and
                    0.<compliance["max_position_correction_m"]<=.004):
                raise ValueError("Invalid bounded cloth contact projection")

    def release(self, step, gap, reason):
        event={"step":step,"action":"release","pad_gap_m":float(gap),"reason":reason}
        if self.compliance is not None:
            event.update(peak_grip_force_n=self.peak_force_n,peak_centroid_slip_m=self.peak_slip_m)
            if self.support is not None:
                event["max_support_target_correction_m"]=self.support_depth_m
        else:
            self.model.particle_mass.assign(self.mass)
            self.model.particle_inv_mass.assign(self.inverse)
        self.events.append(event)
        self.indices = None
        self.previous_target = None
        self.target = None

    def update(self, state, contacts, rigid_poses, step, dt):
        wp = self.wp
        shape_ids = []
        transforms = []
        vertices = []
        first_basis=None
        for body,ids,points in self.pads:
            row = rigid_poses[body]
            pose = wp.transform(wp.vec3(*row[:3]),wp.quat(*row[3:]))
            transforms.append(pose)
            shape_ids.append(ids)
            basis = np.asarray([wp.transform_vector(pose,wp.vec3(*axis)) for axis in np.eye(3)])
            if first_basis is None:
                first_basis=basis
            vertices.append(points @ basis+row[:3])
        axis = vertices[0].mean(0)-vertices[1].mean(0)
        axis /= np.linalg.norm(axis)
        left,right = [v @ axis for v in vertices]
        gap = left.min()-right.max()

        if self.indices is not None and gap > 4*self.radius:
            self.release(step,gap,"jaws_opened")
            return

        if self.indices is None:
            if gap>2*self.radius:
                return
            count = min(int(contacts.soft_contact_count.numpy()[0]),len(contacts.soft_contact_particle))
            shape = contacts.soft_contact_shape.numpy()[:count]
            particle = contacts.soft_contact_particle.numpy()[:count]
            rows = [np.unique(particle[np.isin(shape,ids)]) for ids in shape_ids]
            if not all(len(r) for r in rows):
                return
            q = state.particle_q.numpy()
            near = np.unique(np.concatenate(rows))
            projected = q[near] @ axis
            select = (projected >= right.max()-self.radius) & (projected <= left.min()+self.radius)
            near = near[select]
            if not len(near):
                return
            # Contact vertices on opposing pads may differ for a discretized sheet.
            # Retain only neighboring vertices on the same physical contact patch.
            d0 = np.linalg.norm(q[near,None]-q[rows[0]],axis=2).min(1)
            d1 = np.linalg.norm(q[near,None]-q[rows[1]],axis=2).min(1)
            compatible = (d0<=2*self.radius) & (d1<=2*self.radius)
            near = near[compatible]
            if not len(near):
                return
            seeds = near[np.argsort((d0+d1)[compatible],kind="stable")]
            event = {}
            if self.patch is None:
                self.indices = seeds[:3]
            else:
                mid = (right.max()+left.min())*.5
                half_gap=max(0.,gap)*.5+2*self.radius
                footprint=None
                if self.finite_pad:
                    footprint=shared_pad_footprint(vertices,axis,first_basis[2],self.radius, self.radius)
                if not self.finite_pad or footprint is not None:
                    self.indices,area=self.patch.select(q,seeds,axis,mid,half_gap,footprint)
                if self.indices is None:
                    if self.finite_pad and self.rejected_capture is None:
                        slab,_=self.patch.select(q,seeds,axis,mid,half_gap)
                        if slab is not None:
                            self.rejected_capture={"step":step,"pad_gap_m":float(gap),
                                                   "slab_only_vertices":slab.tolist()}
                    return
                event = {"rest_patch_area_m2":area,"seed_vertices":seeds.tolist()}
                if footprint is not None:
                    event["shared_pad_footprint_m"]=(footprint[2]-footprint[1]-2*self.radius).tolist()
            event["centroid_world_m"] = q[self.indices].mean(0).tolist()
            if self.compliance is not None:
                self.local_points = [[wp.transform_point(wp.transform_inverse(pose),wp.vec3(*v))
                                     for v in q[self.indices]] for pose in transforms]
                if not np.all(self.mass[self.indices]>0.):
                    raise ValueError("Compliant cloth grip cannot attach an already pinned vertex")
                self.peak_force_n=0.
                self.peak_slip_m=0.
                self.support_depth_m=0.
                event["mode"]="compliant_bilateral"
                event["response"]=self.response
                event["patch_mass_kg"]=float(self.mass[self.indices].sum())
            else:
                inverse = wp.transform_inverse(transforms[0])
                self.local_points = [wp.transform_point(inverse,wp.vec3(*v)) for v in q[self.indices]]
                mass,inverse_mass = self.mass.copy(),self.inverse.copy()
                mass[self.indices] = 0
                inverse_mass[self.indices] = 0
                self.model.particle_mass.assign(mass)
                self.model.particle_inv_mass.assign(inverse_mass)
            self.events.append({"step":step,"action":"pinch","pad_gap_m":float(gap),
                                "vertices":self.indices.tolist(),**event})

        q = state.particle_q.numpy()
        qd = state.particle_qd.numpy()
        if self.compliance is not None:
            target=np.mean([[wp.transform_point(pose,point) for point in points]
                            for pose,points in zip(transforms,self.local_points)],axis=0)
            grip=self.compliance
            if self.support is not None:
                target,depth=self.support.compatible_target(target,self.radii[self.indices])
                self.support_depth_m=max(self.support_depth_m,depth)
                if target is None:
                    self.release(step,gap,"support_conflict")
                    return
            slip=float(np.linalg.norm((target-q[self.indices]).mean(0)))
            self.peak_slip_m=max(self.peak_slip_m,slip)
            if slip>grip["max_slip_m"]:
                self.release(step,gap,"slipped_out")
                return
            tv=np.zeros_like(target) if self.previous_target is None else (target-self.previous_target)/dt
            self.previous_target=target
            if self.response=="projection":
                self.target=target
                return
            args=(q[self.indices],qd[self.indices],target,tv,self.mass[self.indices])
            params=(grip["stiffness_n_m"],grip["damping_n_s_m"],grip["max_force_n"])
            if self.response=="patch_traction":
                force=limited_patch_traction(*args,*params)
            else:
                force=limited_grip_force(*args,dt,*params)
            self.peak_force_n=max(self.peak_force_n,float(np.linalg.norm(force,axis=1).sum()))
            external=state.particle_f.numpy()
            external[self.indices]+=force
            state.particle_f.assign(external)
            return
        target = np.asarray([wp.transform_point(transforms[0],point) for point in self.local_points])
        qd[self.indices] = (target-q[self.indices])/dt
        q[self.indices] = target
        state.particle_q.assign(q)
        state.particle_qd.assign(qd)

    def project(self,state,dt):
        """Bounded post-solve correction; the moving patch retains its solver mass."""
        if self.target is None or self.indices is None:
            return
        grip=self.compliance
        mass=self.mass[self.indices]
        q=state.particle_q.numpy()
        qd=state.particle_qd.numpy()
        delta=(self.target-q[self.indices])*grip["position_relaxation"]
        limit=min(grip["max_position_correction_m"],grip["max_force_n"]*dt**2/mass.sum())
        delta*=np.minimum(1.,limit/np.maximum(np.linalg.norm(delta,axis=1),1.e-12))[:,None]
        q[self.indices]+=delta
        qd[self.indices]+=delta/dt
        self.peak_force_n=max(self.peak_force_n,float(np.sum(mass*np.linalg.norm(delta,axis=1))/dt**2))
        state.particle_q.assign(q)
        state.particle_qd.assign(qd)
