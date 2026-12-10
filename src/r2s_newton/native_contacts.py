"""Measure signed contact separation directly from Newton collision geometry."""
import numpy as np


def world_points(points, body_ids, body_poses):
    world = points.copy()
    dynamic = body_ids >= 0
    pose = body_poses[body_ids[dynamic]]
    vectors = points[dynamic]
    twice_cross = 2 * np.cross(pose[:, 3:6], vectors)
    world[dynamic] = (pose[:, :3] + vectors + pose[:, 6:7] * twice_cross
                      + np.cross(pose[:, 3:6], twice_cross))
    return world


def contact_rows(contacts, shape_bodies, poses):
    count = int(contacts.rigid_contact_count.numpy()[0])
    if not 0 <= count < contacts.rigid_contact_max:
        raise ValueError(f"Newton contact buffer exceeded its capacity: {count}")
    if not count:
        return np.empty((0, 2), dtype=int), np.empty(0)
    first = contacts.rigid_contact_shape0.numpy()[:count]
    second = contacts.rigid_contact_shape1.numpy()[:count]
    points_a = world_points(contacts.rigid_contact_point0.numpy()[:count], shape_bodies[first], poses)
    points_b = world_points(contacts.rigid_contact_point1.numpy()[:count], shape_bodies[second], poses)
    normal = contacts.rigid_contact_normal.numpy()[:count]
    thickness = (contacts.rigid_contact_margin0.numpy()[:count]
                 + contacts.rigid_contact_margin1.numpy()[:count])
    return np.column_stack((first, second)), np.sum(normal * (points_b - points_a), axis=1) - thickness
