"""Equal-mass position-based liquid density constraints on Newton's moving walls."""
import math

import warp as wp


@wp.func
def weight(distance: float, h: float):
    x = wp.max(0.0,1.0-distance*distance/(h*h))
    return x*x*x


@wp.func
def gradient(delta: wp.vec3, h: float):
    x = wp.max(0.0,1.0-wp.dot(delta,delta)/(h*h))
    return (-6.0*x*x/(h*h))*delta


@wp.kernel
def predict(points: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3), dt: float,
            output: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    output[i] = points[i]+dt*velocity[i]+wp.vec3(0.0,0.0,-9.81*dt*dt)


@wp.kernel
def density_multipliers(grid: wp.uint64, positions: wp.array(dtype=wp.vec3), h: float,
                        normalization: float, output: wp.array(dtype=float)):
    i = wp.tid()
    point = positions[i]
    density = float(0.0)
    total_grad = wp.vec3(0.0)
    norm = float(0.0)
    neighbors = wp.hash_grid_query(grid,point,h)
    for j in neighbors:
        delta = point-positions[j]
        density += normalization*weight(wp.length(delta),h)
        grad = normalization*gradient(delta,h)
        total_grad += grad
        norm += wp.dot(grad,grad)
    output[i] = -wp.max(0.0,density-1.0)/(norm+wp.dot(total_grad,total_grad)+25.0)


@wp.kernel
def shape_density(grid: wp.uint64, positions: wp.array(dtype=wp.vec3), multipliers: wp.array(dtype=float),
                  h: float, normalization: float, separation: float, output: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    point = positions[i]
    delta = wp.vec3(0.0)
    separation_delta=wp.vec3(0.0)
    overlap_count=float(0.0)
    neighbors = wp.hash_grid_query(grid,point,h)
    for j in neighbors:
        if i!=j:
            distance = point-positions[j]
            if separation>0.0:
                length=wp.length(distance)
                if length<separation:
                    direction=distance/wp.max(length,1.e-8)
                    if length<=1.e-8:
                        # A collapsed pair has zero density gradient. Choose one symmetric pair axis.
                        rng=wp.rand_init(wp.min(i,j),wp.max(i,j))
                        direction=wp.normalize(wp.vec3(wp.randf(rng)-0.5,wp.randf(rng)-0.5,wp.randf(rng)-0.5))
                        if i>j:
                            direction=-direction
                    separation_delta+=0.5*(separation-length)*direction
                    overlap_count+=1.0
            ratio = weight(wp.length(distance),h)/weight(0.30*h,h)
            correction = -0.001*h*h*ratio*ratio*ratio*ratio
            delta += normalization*(multipliers[i]+multipliers[j]+correction)*gradient(distance,h)
    delta+=separation_delta/wp.max(1.0,overlap_count)
    output[i] = point+delta*wp.min(1.0,0.18*h/wp.max(wp.length(delta),1.e-9))


@wp.kernel
def collide(points: wp.array(dtype=wp.vec3), previous: wp.array(dtype=wp.vec3),
            poses: wp.array(dtype=wp.transform), meshes: wp.array(dtype=wp.uint64),
            bodies: wp.array(dtype=int), shell_count: int, floor: float, skin: float, sweep: bool,
            output: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    point = points[i]
    for k in range(shell_count):
        pose = wp.transform_identity()
        if bodies[k]>=0:
            pose = poses[bodies[k]]
        inverse = wp.transform_inverse(pose)
        local = wp.transform_point(inverse,point)
        if sweep:
            start = wp.transform_point(inverse,previous[i])
            delta = local-start
            travel = wp.length(delta)
            if travel>1.e-7:
                ray = wp.mesh_query_ray(meshes[k],start,delta/travel,travel)
                if ray.result and wp.dot(ray.normal,delta)<0.0:
                    local = start+delta*(ray.t/travel)+skin*ray.normal
        query = wp.mesh_query_point_sign_normal(meshes[k],local,skin*5.0)
        if query.result:
            surface = wp.mesh_eval_position(meshes[k],query.face,query.u,query.v)
            delta = local-surface
            distance = wp.length(delta)
            if distance>1.e-7 and query.sign*distance<skin:
                local = surface+(skin*query.sign/distance)*delta
        point = wp.transform_point(pose,local)
    point[2] = wp.max(point[2],floor+skin)
    output[i] = point


@wp.kernel
def update_velocity(positions: wp.array(dtype=wp.vec3), previous: wp.array(dtype=wp.vec3),
                    dt: float, output: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    output[i] = (positions[i]-previous[i])/dt


@wp.kernel
def smooth_velocity(grid: wp.uint64, positions: wp.array(dtype=wp.vec3), raw: wp.array(dtype=wp.vec3),
                    h: float, coefficient: float, output: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    neighbors = wp.hash_grid_query(grid,positions[i],h)
    total = float(0.0)
    blended = wp.vec3(0.0)
    for j in neighbors:
        w = weight(wp.length(positions[i]-positions[j]),h)
        total += w
        blended += w*raw[j]
    output[i] = (1.0-coefficient)*raw[i]+(coefficient/wp.max(total,1.e-9))*blended


class LiquidPressure:
    """PBF density projection adapted from Macklin and Müller, SIGGRAPH 2013."""
    def __init__(self, model, meshes, bodies, spacing, floor, viscosity, density, skin_scale, min_separation_ratio=0.):
        self.device = model.device
        self.count = model.particle_count
        self.floor = floor
        self.skin = skin_scale*spacing
        if not 0.<=min_separation_ratio<=1.:
            raise ValueError("Invalid minimum liquid particle separation")
        self.separation=min_separation_ratio*spacing
        self.h = 2.05*spacing
        self.normalization = 315*spacing**3/(64*math.pi*self.h**3)
        self.kinematic_viscosity = viscosity/density
        self.shells = wp.array([mesh.mesh.id for mesh in meshes],dtype=wp.uint64,device=self.device)
        self.bodies = wp.array(bodies,dtype=int,device=self.device)
        self.grid = wp.HashGrid(48,48,48,device=self.device)
        self.multiplier = wp.empty(self.count,dtype=wp.float32,device=self.device)
        self.guess = wp.empty(self.count,dtype=wp.vec3,device=self.device)
        self.delta = wp.empty_like(self.guess)
        self.raw_velocity = wp.empty_like(self.guess)

    def step(self, state, next_state, control, contacts, dt):
        def run(kernel, inputs, output):
            wp.launch(kernel,dim=self.count,inputs=inputs,outputs=[output],device=self.device)

        def project(points, output, sweep):
            run(collide,[points,state.particle_q,next_state.body_q,self.shells,self.bodies,len(self.bodies),
                         self.floor,self.skin,sweep],output)

        run(predict,[state.particle_q,state.particle_qd,dt],self.delta)
        project(self.delta,self.guess,True)
        for _ in range(5):
            self.grid.build(self.guess,self.h)
            run(density_multipliers,[self.grid.id,self.guess,self.h,self.normalization],self.multiplier)
            run(shape_density,[self.grid.id,self.guess,self.multiplier,self.h,self.normalization,self.separation],self.delta)
            project(self.delta,self.guess,False)
        wp.copy(next_state.particle_q,self.guess)
        run(update_velocity,[self.guess,state.particle_q,dt],self.raw_velocity)
        self.grid.build(self.guess,self.h)
        viscosity = min(.2,4*dt*self.kinematic_viscosity/(self.h*self.h)+.018)
        run(smooth_velocity,[self.grid.id,self.guess,self.raw_velocity,self.h,viscosity],next_state.particle_qd)
