"""Reduce native contact forces to the sensor-body and finger pairs of a task."""
import warp as wp


@wp.kernel
def accumulate_pair_forces(count: wp.array[int], first: wp.array[int], second: wp.array[int],
                           bodies: wp.array[int], sensor_ids: wp.array[int], finger_ids: wp.array[int],
                           forces: wp.array[wp.spatial_vector], weight: float, tick: int,
                           out: wp.array3d[wp.vec3]):
    index = wp.tid()
    if index < count[0]:
        first_body = bodies[first[index]]
        second_body = bodies[second[index]]
        if first_body >= 0 and second_body >= 0:
            a = sensor_ids[first_body]
            b = finger_ids[second_body]
            force = wp.spatial_top(forces[index]) * weight
            if a >= 0 and b >= 0:
                wp.atomic_add(out, tick, a, b, -force)
            a = sensor_ids[second_body]
            b = finger_ids[first_body]
            if a >= 0 and b >= 0:
                wp.atomic_add(out, tick, a, b, force)
