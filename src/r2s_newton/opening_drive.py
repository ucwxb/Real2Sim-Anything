"""Robotiq release response at the native control clock."""
import math

import numpy as np


def advance(width, commands, tick, dt, delay, speed):
    """Integrate delayed piecewise-constant width requests across one control interval."""
    start = max(0., tick*dt-delay)
    stop = (tick+1)*dt-delay
    while stop-start > 1.e-10:
        sample = min(math.floor(start/dt+1.e-8), tick)
        boundary = min(stop, (sample+1)*dt)
        width += min(max(0., commands[sample]-width), speed*(boundary-start))
        start = boundary
    return width


def rotate(q, vector):
    # Newton stores unit quaternions in xyzw order.
    cross = 2*np.cross(q[:3],vector)
    return vector + q[3]*cross + np.cross(q[:3],cross)


class OpeningDrive:
    def __init__(self, spec, dt, labels):
        self.dt = dt
        self.delay, self.speed = spec["delay_s"], spec["speed_m_s"]
        self.angle = np.asarray(spec["driver_rad"])
        self.gap = np.asarray(spec["gap_m"])
        if (not 0 <= self.delay < 1 or not 0 < self.speed < 1 or dt <= 0 or
                len(self.angle)<2 or self.angle.shape!=self.gap.shape or
                not np.all(np.diff(self.angle)>0) or not np.all(np.diff(self.gap)<0)):
            raise ValueError("Invalid Robotiq width curve or release dynamics")
        self.base = labels.index(spec["base"])
        self.pads = [(labels.index(p["body"]),np.asarray(p["vertices_m"])) for p in spec["pads"]]
        if len(self.pads)!=2:
            raise ValueError("Opening drive needs both pad collision faces")
        self.requested = []
        self.start = None

    def measured_gap(self, poses):
        base = poses[self.base]
        axis = rotate(base[3:],np.array([1.,0.,0.]))
        edges = []
        for index,(i,points) in enumerate(self.pads):
            pose = poses[i]
            inverse = pose[3:].copy()
            inverse[:3] *= -1
            projection = points @ rotate(inverse,axis)
            edges.append((min(projection) if index==0 else max(projection)) + (pose[:3]-base[:3]) @ axis)
        return float(edges[0]-edges[1])

    def target(self, angle, read_poses):
        requested = float(np.interp(angle,self.angle,self.gap))
        i = len(self.requested)
        previous = self.requested[-1] if i else requested
        self.requested.append(requested)
        if self.start is not None and (requested < self.width-.001 or requested < previous-.001):
            self.start = None
        if (self.start is None and i>=4 and previous<.065 and requested>previous+.001
                and np.ptp(self.requested[i-4:i])<.002):
            width = self.measured_gap(read_poses())
            if width < .065 and previous<=width+.001 and requested>width+.001:
                self.start, self.width = i, width
                self.closing_angle = self.previous_angle
        self.previous_angle = angle
        if self.start is None:
            return angle
        tick = i-self.start
        effective = (self.closing_angle if tick*self.dt<self.delay else
                     float(np.interp(self.width,self.gap[::-1],self.angle[::-1])))
        self.width = advance(self.width,self.requested[self.start:],tick,self.dt,self.delay,self.speed)
        if abs(self.width-requested)<1.e-7 and abs(effective-angle)<1.e-7:
            self.start = None
        return effective
