"""Unilateral edge limit applied after VBD. Each batch is free of write conflicts."""
import numpy as np
import warp as wp


def edge_batches(faces):
    edges = np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    used, groups = {}, []
    for index, (a,b) in enumerate(edges):
        colors = used.get(a,set()) | used.get(b,set())
        color = next(i for i in range(len(groups)+1) if i not in colors)
        if color == len(groups):
            groups.append([])
        groups[color].append(index)
        used.setdefault(a,set()).add(color)
        used.setdefault(b,set()).add(color)
    return edges, groups


@wp.kernel
def limit_edges(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3), inv: wp.array(dtype=float),
                edges: wp.array(dtype=wp.vec2i), lengths: wp.array(dtype=float), indices: wp.array(dtype=int),
                limit: float, max_move: float, strength: float):
    e = indices[wp.tid()]
    p = edges[e]
    a,b = p[0],p[1]
    total = inv[a]+inv[b]
    delta = q[b]-q[a]
    distance = wp.length(delta)
    excess = distance-lengths[e]*(1.0+limit)
    if total > 0.0 and excess > 0.0:
        direction = delta/distance
        w_a,w_b = inv[a]/total,inv[b]/total
        shift = direction*wp.min(excess*strength,max_move)
        q[a] = q[a]+shift*w_a
        q[b] = q[b]-shift*w_b
        # Remove separating velocity; do not introduce a kick from the position projection.
        speed = wp.dot(qd[b]-qd[a],direction)
        if speed > 0.0:
            change = direction*(speed*strength)
            qd[a] = qd[a]+change*w_a
            qd[b] = qd[b]-change*w_b


class EdgeStrainLimit:
    def __init__(self, record, device):
        limit = record['strain_limit']
        passes = record.get('strain_passes',2)
        if not .04 <= limit <= .25 or type(passes) is not int or not 1 <= passes <= 5:
            raise ValueError('Invalid cloth strain limit or projection passes')
        self.limit, self.passes, self.device = limit,passes,device
        vertices = np.asarray(record['rest_xyz'] if record.get('separate_rest_shape')
                              else record['initial_xyz'], dtype=np.float32)
        edges, colors = edge_batches(np.asarray(record['faces'],dtype=np.int32))
        lengths = np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
        if not np.all(np.isfinite(lengths) & (lengths>1.e-6)):
            raise ValueError('Degenerate edge in cloth rest mesh')
        self.edges = wp.array(edges,dtype=wp.vec2i,device=device)
        self.lengths = wp.array(lengths,dtype=float,device=device)
        self.groups = [wp.array(group,dtype=int,device=device) for group in colors]
        self.max_move = .5*record['parameters']['particle_radius_m']

    def apply(self, state, inverse_mass):
        for i in range(self.passes):
            for group in self.groups if i%2==0 else reversed(self.groups):
                wp.launch(limit_edges,len(group),inputs=[state.particle_q,state.particle_qd,inverse_mass,
                    self.edges,self.lengths,group,self.limit,self.max_move,.85],device=self.device)


@wp.kernel
def limit_material_path(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3),
                        inv: wp.array(dtype=float), anchors: wp.array(dtype=int),
                        bounds: wp.array(dtype=float), max_move: float):
    i=wp.tid()
    a=anchors[i]
    if a<0 or a==i or inv[i]<=0.0:
        return
    diff=q[i]-q[a]
    distance=wp.length(diff)
    excess=distance-bounds[i]
    if excess>0.0:
        normal=diff/distance
        q[i]=q[i]-normal*wp.min(excess,max_move)
        speed=wp.dot(qd[i]-qd[a],normal)
        qd[i]=qd[i]-normal*wp.max(0.0,speed)


class HeldMaterialLimit:
    def __init__(self,record,model):
        from .cloth_grasp import nearest_held_material_paths

        slack=record["held_path_strain_limit"]
        if not .04<=slack<=.25 or not record.get("finite_pad_capture") or record.get("pinch_compliance"):
            raise ValueError("Held material limits require a finite, kinematic contact and a bounded strain allowance")
        self.paths=nearest_held_material_paths
        self.rest=np.asarray(record["rest_xyz"] if record.get("separate_rest_shape") else record["initial_xyz"])
        self.faces=np.asarray(record["faces"])
        self.factor=1.+slack
        self.max_move=.5*record["parameters"]["particle_radius_m"]
        self.model=model
        self.held=None

    def apply(self,state,indices):
        if indices is None:
            self.held=None
            return
        if self.held is not indices:
            anchors,lengths=self.paths(self.rest,self.faces,indices)
            self.anchors=wp.array(anchors,dtype=int,device=self.model.device)
            self.bounds=wp.array((lengths*self.factor).astype(np.float32),dtype=float,device=self.model.device)
            self.held=indices
        wp.launch(limit_material_path,len(self.rest),inputs=[state.particle_q,state.particle_qd,
            self.model.particle_inv_mass,self.anchors,self.bounds,self.max_move],device=self.model.device)


@wp.kernel
def prevent_table_crossing(previous: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3),
                           qd: wp.array(dtype=wp.vec3), inv_mass: wp.array(dtype=float),
                           radii: wp.array(dtype=float), center: wp.vec3, half: wp.vec3, yaw: float):
    i = wp.tid()
    x = q[i]
    old = previous[i]
    plane = center[2]+half[2]+radii[i]
    if inv_mass[i] > 0.0 and old[2] >= plane-0.00001 and x[2] < plane:
        # Intersect the swept path with the finite top face. Free edges can drape off it.
        fraction = wp.clamp((old[2]-plane)/wp.max(old[2]-x[2],0.0000001),0.0,1.0)
        hit = old + fraction*(x-old)-center
        u = wp.cos(yaw)*hit[0]+wp.sin(yaw)*hit[1]
        v = -wp.sin(yaw)*hit[0]+wp.cos(yaw)*hit[1]
        if wp.abs(u) <= half[0] and wp.abs(v) <= half[1]:
            x = wp.vec3(x[0],x[1],plane)
            velocity = qd[i]
            qd[i] = wp.vec3(velocity[0],velocity[1],wp.max(0.0,velocity[2]))
            q[i] = x
    previous[i] = x
