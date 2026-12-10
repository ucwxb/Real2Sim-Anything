"""Grade the recorded bottle-to-cup task from simulated liquid and vessel trajectories."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def receiver_plane_crossings(receiver_local, rim_z, radius, in_source):
    """First downward passage per released particle at the receiver's moving aperture plane."""
    z=receiver_local[:,:,2]-rim_z
    crosses=(z[:-1]>0)&(z[1:]<=0)&~in_source[1:]
    particles=np.flatnonzero(crosses.any(axis=0))
    if not len(particles):
        return {"particles":0,"inside_aperture":0}
    before=crosses[:,particles].argmax(axis=0)
    start=receiver_local[before,particles]
    end=receiver_local[before+1,particles]
    weight=(rim_z-start[:,2])/(end[:,2]-start[:,2])
    xy=start[:,:2]+weight[:,None]*(end[:,:2]-start[:,:2])
    distance=np.linalg.norm(xy,axis=1)
    return {"particles":len(particles),"inside_aperture":int((distance<radius).sum()),
            "first_crossing_frame":int(before.min()+1),"receiver_radius_m":float(radius),
            "median_radial_distance_m":float(np.median(distance)),
            "median_offset_in_receiver_xy_m":np.median(xy,axis=0).tolist()}

def liquid_particle_spacing(points, spacing, frames):
    """Measure persistent particle overlap independently of rendered marker size."""
    from scipy.spatial import cKDTree
    samples=[]
    for j in sorted(set(frames)):
        distances=cKDTree(points[j]).query(points[j],k=2)[0][:,1]
        samples.append({"frame":int(j),"median_m":float(np.median(distances)),
                        "fraction_below_tenth_spacing":float(np.mean(distances<.1*spacing))})
    return {"seed_spacing_m":spacing,"samples":samples,
            "passed":sum(r["fraction_below_tenth_spacing"]>.5 for r in samples)<2}

def static_lip_capacity(vessel,pitch_deg):
    """Volume below the lowest lip of a circular vessel in static equilibrium."""
    from scipy.integrate import trapezoid
    z=np.linspace(0.,vessel["z_m"][-1],201)
    radii=np.interp(z,vessel["z_m"],vessel["r_m"])
    angle=np.deg2rad(np.clip(pitch_deg,0.,180.))[:,None]
    cut=(z[-1]-z)*np.cos(angle)/np.maximum(np.sin(angle),1.e-9)-radii[-1]
    a=np.clip(cut/np.maximum(radii,1.e-12),-1.,1.)
    fraction=(np.arccos(-a)+a*np.sqrt(1.-a*a))/np.pi
    fraction=np.where(angle<=1.e-8,1.,np.where(angle>=np.pi-1.e-8,0.,fraction))
    return trapezoid(np.pi*radii*radii*fraction,z,axis=1)*1.e6

def lowest_lip_alignment(vessels,poses,frames):
    """Plumb line from the lowest pouring point relative to the receiving aperture."""
    bottle,receiver=vessels
    rows=[]
    for frame in sorted(set(frames)):
        a,b=poses[frame]
        rotation=Rotation.from_quat(a[3:])
        vertical=rotation.inv().apply([0.,0.,1.])
        slope=np.linalg.norm(vertical[:2])
        if slope<.01:
            continue
        radial=-vertical[:2]/slope*bottle["r_m"][-1]
        lip=a[:3]+rotation.apply([*radial,bottle["local_floor_m"]+bottle["z_m"][-1]])
        receiving=Rotation.from_quat(b[3:])
        center=b[:3]+receiving.apply([0.,0.,receiver["local_floor_m"]+receiver["z_m"][-1]])
        normal=receiving.apply([0.,0.,1.])
        if normal[2]<=.1:
            continue
        fall=float((lip-center)@normal/normal[2])
        at_plane=lip-np.array([0.,0.,fall])
        rows.append({"frame":int(frame),"drop_to_aperture_plane_m":fall,
                     "plumb_distance_to_center_m":float(np.linalg.norm(at_plane-center)),
                     "aperture_radius_m":float(receiver["r_m"][-1])})
    return rows

def liquid_result(points, poses, record, source):
    inside = []
    for index, vessel in enumerate(record["vessels"]):
        trajectory = poses[:,index]
        local = np.asarray([rot.inv().apply(row-t[:3]) for rot,row,t in
                 zip(Rotation.from_quat(trajectory[:,3:]),points,trajectory,strict=True)])
        z = local[:,:,2]-vessel["local_floor_m"]
        radii = np.interp(z,vessel["z_m"],vessel["r_m"])
        inside.append((z>=-.002)&(z<vessel["z_m"][-1])&(np.linalg.norm(local[:,:,:2],axis=2)<radii))
    in_source,in_receiver = inside
    receiver=record["vessels"][1]
    crossings=receiver_plane_crossings(local,receiver["local_floor_m"]+receiver["z_m"][-1],
                                       receiver["r_m"][-1],in_source)
    in_receiver = in_receiver&~in_source
    floor_z = record["floor_z_m"]
    spill = ~in_source&~in_receiver&(points[:,:,2]<floor_z+.018)
    rest = ~(in_source|in_receiver|spill)
    volume_ml = record["volume_ml"]/points.shape[1]
    received = in_receiver.sum(axis=1)*volume_ml
    axis = Rotation.from_quat(poses[:,0,3:]).apply([0,0,1])
    pitch = np.degrees(np.arccos(np.clip(axis[:,2],-1,1)))
    lift = poses[:,0,2]-poses[0,0,2]
    captured = float(np.median(received[-max(1,round(source["fps"]*.30)):]))
    first = np.flatnonzero(received>2.)
    before_pickup = max(1,int(np.flatnonzero(lift>.025)[0])) if np.any(lift>.025) else len(lift)
    result={"seed_ml":record["volume_ml"],"max_bottle_lift_m":float(lift.max()),"peak_bottle_tilt_deg":float(pitch.max()),
            "terminal_tilt_deg":float(pitch[-1]),"terminal_receiver_ml":captured,
            "receiver_plane_crossings":crossings,
            "min_pre_lift_bottle_fraction":float(in_source[:before_pickup].mean(axis=1).min()),
            "first_receiver_frame":int(first[0]) if first.size else None,
            "terminal_compartments_ml":dict(zip(("bottle","receiver","spill","elsewhere"),
                                   (float(m[-1].sum()*volume_ml) for m in (in_source,in_receiver,spill,rest)))),
            "passed":bool(captured>min(10,record["volume_ml"]*.10) and lift.max()>.04 and
                          pitch.max()>75 and pitch[-1]<25)}

    if record.get("source_transfer_observation"):
        result["source_transfer_observation"]=record["source_transfer_observation"]
    capacities=static_lip_capacity(record["vessels"][0],pitch)
    peak=int(pitch.argmax())
    result["lowest_lip_alignment"]=lowest_lip_alignment(record["vessels"],poses,[peak])
    result["static_lip_capacity"]={"peak_tilt_frame":peak,"capacity_at_peak_ml":float(capacities[peak]),
        "frames_below_initial_volume":int((capacities<record["volume_ml"]).sum())}
    if record.get("solver")=="pbf" and points.shape[1]>=2:
        spacing=record["parameters"]["particle_spacing_m"]
        frames=[0,max(0,before_pickup-1),peak,len(points)//2,len(points)-1]
        result["particle_spacing"]=liquid_particle_spacing(points,spacing,frames)
        result["passed"] &= result["particle_spacing"]["passed"]
    return result


def evaluate(evidence):
    source = evidence / "source"
    fps = json.loads((source / "task_spec.json").read_text())["render_fps"]
    record = json.loads(Path(__file__).with_name("particle-scene.json").read_text())["particles"][0]
    name = record["name"]
    with np.load(evidence / "scene-particle-trajectory.npz", allow_pickle=False) as trace:
        result = liquid_result(trace[name], trace[name + "_vessels"], record, {"fps": fps})
    return {"verdict": "success" if result["passed"] else "failure", "measured": result}
