"""Run a source-clocked NeDO cloth probe in an isolated Python environment."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.contract import read_json, write_json
from .particle_scene_results import cloth_area, lifted_cloth_area_fraction


# Proper rotation, not a reflection: retain contact triangle winding.
def y_up(xyz):
    return np.asarray(xyz)[..., [0, 2, 1]] * [1, 1, -1]


def z_up(xyz):
    return np.asarray(xyz)[..., [0, 2, 1]] * [1, -1, 1]


def boundary_mesh(meshes, body_ids, poses, *, require_scene=True):
    vertices, faces, count = [], [], 0
    pad_ids = {mesh['body'] for mesh in meshes if mesh['role'] == 'pad'}
    if require_scene and (len(pad_ids) != 2 or not any(mesh['role'] == 'support' for mesh in meshes)):
        raise ValueError('NeDO requires the two recorded pad colliders and the calibrated support')
    for mesh in meshes:
        pos = np.asarray(mesh['pose_xyzw'])
        local = Rotation.from_quat(pos[3:]).apply(mesh['vertices']) + pos[:3]
        if mesh['body'] >= 0:
            q = poses[:, body_ids.index(mesh['body'])]
            matrix = Rotation.from_quat(q[:, 3:]).as_matrix()
            xyz = np.einsum('fij,vj->fvi', matrix, local) + q[:, None, :3]
        else:
            xyz = np.broadcast_to(local, (len(poses), *local.shape))
        vertices.append(y_up(xyz).astype(np.float32))
        faces.append(np.asarray(mesh['faces'], dtype=np.int32) + count)
        count += len(local)
    return np.concatenate(vertices, axis=1), np.concatenate(faces)


def calibrated_pad_tip_candidate(meta, name, calibration):
    """Extend only the distal part of the two physical pads for a tip-shape A/B."""
    delta=float(calibration['extension_m'])
    band=float(calibration['distal_band_m'])
    axes=calibration['body_axes']
    outward=calibration.get('outward_axes')
    pads=[mesh for mesh in meta['assets'][name] if mesh['role']=='pad']
    if (len(pads)!=2 or {str(pad['body']) for pad in pads}!=set(axes)
            or (outward is not None and set(outward)!=set(axes))
            or not 0.<delta<=.009 or not .005<=band<=.016):
        raise ValueError('Pad-tip check needs the two observed physical pad axes and a bounded distal correction')
    shapes=[]
    for mesh in meta['assets'][name]:
        if mesh['role']!='pad':
            shapes.append(mesh)
            continue
        vertices=np.asarray(mesh['vertices'],dtype=float)
        axis=np.asarray(axes[str(mesh['body'])],dtype=float)
        if axis.shape!=(3,) or not np.isfinite(axis).all() or not .98<=np.linalg.norm(axis)<=1.02:
            raise ValueError('Pad approach direction must be a unit vector in its own body')
        basis=Rotation.from_quat(mesh['pose_xyzw'][3:]).inv()
        axis=basis.apply(axis)
        distal=vertices@axis
        t=np.clip((distal-distal.max()+band)/band,0.,1.)
        weight=t*t*(3.-2.*t)
        if outward is not None:
            cross=np.asarray(outward[str(mesh['body'])],dtype=float)
            if cross.shape!=(3,) or not np.isfinite(cross).all() or not .98<=np.linalg.norm(cross)<=1.02:
                raise ValueError('Pad exterior direction must be a unit vector in its own body')
            x=vertices@basis.apply(cross)
            fraction=(x-x.min())/max(.001,np.ptp(x))
            ramp=np.clip((fraction-.38)/.56,0.,1.)
            weight*=ramp*ramp*(3.-2.*ramp)
        moved=vertices+(weight*delta)[:,None]*axis
        shapes.append(mesh|{'vertices':moved.tolist()})
    return meta|{'assets':meta['assets']|{name:shapes}}


def pad_proximity(points, record, meta, poses, stride):
    """Observe real mesh proximity on both pads; this does not infer force or attachment."""
    import trimesh

    name = record['name']
    policy = record.get('cloth_validation', {})
    if not policy.get('first_grasp_window'):
        return None
    start, end = policy['first_grasp_window']
    release = policy.get('first_release_window')
    end = min(len(points)-1,release[1] if release else end)
    if start > end:
        return None
    frames = set(range(start,end+1))
    for begin,last in policy.get('regrasp_windows',[]):
        frames.update(range(begin,min(len(points),last+1+policy.get('min_regrasp_hold_frames',0))))
    frames = sorted(frames)
    ids = sorted({m['body'] for m in meta['assets'][name] if m['role']=='pad'})
    boundary_steps = meta['settle_steps'] + np.asarray(frames)*stride
    pads = [boundary_mesh([m for m in meta['assets'][name] if m['role']=='pad' and m['body']==body],
                          meta['bodies'],poses[boundary_steps],require_scene=False) for body in ids]
    tolerance = 1.5*record['parameters']['particle_radius_m']
    target = record.get('first_grasp_target')
    if target:
        from .cloth_reconstruction import hem_band_weight
        rest = np.asarray(record['initial_xyz'])
        source_faces=np.asarray(record['faces'])
        if layers:=record.get('initial_layer_reconstruction'):
            n=layers['upper_vertex_count']
            upper=hem_band_weight(rest[:n],source_faces[(source_faces<n).all(1)],target['boundary_segments'],
                                  target['max_rest_distance_m'])>0
            on_target=np.r_[upper,np.zeros(len(rest)-n,dtype=bool)]
        else:
            on_target=hem_band_weight(rest,source_faces,target['boundary_segments'],target['max_rest_distance_m'])>0
    rows = []
    for i, frame in enumerate(frames):
        cloth = y_up(points[frame])
        valid = np.ones(len(cloth),dtype=bool)
        for verts,_ in pads:
            xyz = verts[i]
            valid &= ((cloth>=xyz.min(axis=0)-tolerance)&(cloth<=xyz.max(axis=0)+tolerance)).all(axis=1)
        nearby = np.flatnonzero(valid)
        if len(nearby):
            queries = [trimesh.proximity.closest_point_naive(
                trimesh.Trimesh(vertices=v[i],faces=f,process=False),cloth[nearby]) for v,f in pads]
            direction_a,direction_b = [q[0]-cloth[nearby] for q in queries]
            close = (queries[0][1]<=tolerance)&(queries[1][1]<=tolerance)
            opposite = (direction_a*direction_b).sum(axis=1)<=0.
            nearby = nearby[close & opposite]
        row={'frame':frame,'bilateral_vertices':len(nearby),
             'target_vertices':int(on_target[nearby].sum()) if target and frame<=end else None}
        if layers:=record.get('initial_layer_reconstruction'):
            top=layers['upper_vertex_count']
            row.update(upper_layer_vertices=int((nearby<top).sum()),
                       lower_layer_vertices=int((nearby>=top).sum()))
        rows.append(row)
    regrasp = []
    for begin,last in policy.get('regrasp_windows',[]):
        values = [row for row in rows if begin<=row['frame']<=last]
        grasp={'window':[begin,last],'complete':len(points)>last,
               'peak_bilateral_vertices':max((row['bilateral_vertices'] for row in values),default=None)}
        if record.get('initial_layer_reconstruction'):
            grasp['peak_min_bilateral_vertices_per_layer']=max((min(row['upper_layer_vertices'],
                                                                     row['lower_layer_vertices']) for row in values),
                                                                default=None)
            grasp['first_both_layers_near_frame']=next((row['frame'] for row in values
                                                      if row['upper_layer_vertices'] and row['lower_layer_vertices']),None)
        regrasp.append(grasp)
    return {'tolerance_m':tolerance,'frames':rows,'regrasp_proximity':regrasp}


def planar_transport(before,after):
    """Estimate the rotation of matched material points and the deviation from rigid motion."""
    a,b=np.asarray(before,dtype=float)[:,:2],np.asarray(after,dtype=float)[:,:2]
    center_a,center_b=a.mean(0),b.mean(0)
    u,_,vt=np.linalg.svd((a-center_a).T@(b-center_b))
    if np.linalg.det(u@vt)<0:
        u[:,-1]*=-1
    rotation=u@vt
    residual=np.linalg.norm((a-center_a)@rotation+center_b-b,axis=1)
    return {'yaw_deg':float(np.degrees(np.arctan2(rotation[0,1],rotation[0,0]))),
            'center_shift_xy_m':(center_b-center_a).tolist(),'median_residual_m':float(np.median(residual))}


def closed_pad_motion(points, record, meta, poses, stride, windows, *, search_m=.012,
                      pad_contact_radius_m=None, surface_review_limits=None):
    """Measure one-sided pad proximity and motion of the same material vertices."""
    import trimesh

    tolerance = 1.5*record['parameters']['particle_radius_m']
    if pad_contact_radius_m is not None:
        if not np.isfinite(pad_contact_radius_m) or pad_contact_radius_m<=0.:
            raise ValueError('Pad contact radius must be finite and positive')
        search_m=max(search_m,pad_contact_radius_m)
    layer = record.get('initial_layer_reconstruction')
    surface_review_limits = surface_review_limits or {}
    if surface_review_limits:
        cloth_faces = np.asarray(record['faces'])
    meshes = [m for m in meta['assets'][record['name']] if m['role']=='pad']
    reports = []
    for begin,end in windows:
        if not 0 <= begin <= end:
            raise ValueError('Closed-pad contact window must use source-frame order')
        window_frames = np.arange(begin,min(end+1,len(points)))
        if not len(window_frames):
            reports.append({'window':[begin,end],'complete':False,'first_near_frame':None})
            continue
        steps = meta['settle_steps']+window_frames*stride
        pads,faces = boundary_mesh(meshes,meta['bodies'],poses[steps],require_scene=False)
        first = None
        rows = []
        pad_peak = 0
        for v,frame in zip(pads,window_frames,strict=True):
            cloth = y_up(points[frame])
            nearby = np.flatnonzero(((cloth>=v.min(axis=0)-search_m)&(cloth<=v.max(axis=0)+search_m)).all(axis=1))
            closest_m = None
            close = np.empty(0,dtype=int)
            distance = np.empty(0)
            if len(nearby):
                _,distance,_ = trimesh.proximity.closest_point_naive(
                    trimesh.Trimesh(vertices=v,faces=faces,process=False),cloth[nearby])
                if distance.min()<=search_m:
                    closest_m = float(distance.min())
                close = nearby[distance<=tolerance]
            if first is None and len(close)>=2:
                first = int(frame),close
            pad_peak = max(pad_peak,len(close))
            row={'frame':int(frame),'closest_sampled_vertex_m':closest_m,'near_vertices':len(close)}
            if frame in surface_review_limits:
                limits = np.atleast_1d(surface_review_limits[frame])
                limit = float(limits.max())
                lowest = float(limits.min())
                sampled = closest_m if closest_m is not None else math.inf
                # Also test pad samples against the interior of nearby cloth faces.
                if sampled >= lowest:
                    triangles = cloth[cloth_faces]
                    lo,hi = v.min(axis=0)-limit,v.max(axis=0)+limit
                    relevant = ((triangles.max(axis=1)>=lo)&(triangles.min(axis=1)<=hi)).all(axis=1)
                    if relevant.any():
                        cloth_mesh = trimesh.Trimesh(vertices=cloth,faces=cloth_faces[relevant],process=False)
                        tri = v[faces]
                        samples = np.concatenate((v,tri.mean(axis=1),((tri+np.roll(tri,1,axis=1))*.5).reshape(-1,3)))
                        for offset in range(0,len(samples),64):
                            _,distances,_ = trimesh.proximity.closest_point_naive(cloth_mesh,samples[offset:offset+64])
                            sampled = min(sampled, float(distances.min()))
                            if sampled < lowest:
                                break
                row['sampled_surface_within_limit'] = sampled<=limit
                row['sampled_surface_distance_upper_bound_m'] = sampled if sampled<=limit else None
            if pad_contact_radius_m is not None:
                active=nearby[distance<=pad_contact_radius_m]
                row['vertices_within_pad_contact_radius']=len(active)
                if layer:
                    upper=int(np.count_nonzero(active<layer['upper_vertex_count']))
                    row['contact_radius_vertices_by_initial_layer']={'upper':upper,'lower':len(active)-upper}
            rows.append(row)
        drift,patch_xy = None,None
        if first is not None:
            anchor,ids = first
            patch_xy=np.median(points[anchor,ids,:2],axis=0).tolist()
            displacements = points[anchor:window_frames[-1]+1,ids,:2]-points[anchor,ids,:2]
            drift = float(np.linalg.norm(np.median(displacements,axis=1),axis=1).max())
        a,b=points[window_frames[[0,-1]]]
        layer_transport={}
        if layer:
            n=layer['upper_vertex_count']
            layer_transport={'transport_by_initial_material_layer':{
                'upper':planar_transport(a[:n],b[:n]),'lower':planar_transport(a[n:],b[n:])}}
        if pad_contact_radius_m is not None:
            layer_transport.update(pad_contact_radius_m=pad_contact_radius_m,
                                   peak_vertices_within_pad_contact_radius=max(
                                       row['vertices_within_pad_contact_radius'] for row in rows))
        reports.append({'window':[begin,end],'complete':len(points)>end,'tolerance_m':tolerance,
                        'first_near_frame':None if first is None else first[0],
                        'peak_near_vertices':pad_peak,'peak_contact_patch_xy_motion_m':drift,
                        'first_contact_patch_xy_m':patch_xy,
                        'planar_motion':planar_transport(a,b),**layer_transport,'frames':rows})
    return reports


def manipulation_checks(reports, stages):
    """Gate ordered source-annotated pushes/turns separately from jaw closing and lift."""
    checks=[]
    previous=-1
    for stage in stages:
        begin,end=stage['window']
        if not 0<=begin<=end or begin<=previous:
            raise ValueError('Cloth manipulations need ordered non-overlapping source windows')
        previous=end
        row=next((item for item in reports if item['window']==[begin,end]),{})
        name=stage['label']
        if not row.get('complete'):
            checks.append({'label':name,'window':[begin,end],'passed':None,'reason':'await_original_frames'})
            continue
        patch=row['first_contact_patch_xy_m']
        yaw=row['planar_motion']['yaw_deg']
        reasons=[]
        if patch is None:
            reasons.append('no_sampled_pad_patch')
        if patch is not None and 'contact_box_xy_m' in stage:
            low,high=np.asarray(stage['contact_box_xy_m'],dtype=float)
            if not (np.isfinite([low,high]).all() and (high>low).all()):
                raise ValueError('Expected contact box must be a finite source region')
            if not ((low<=patch)&(patch<=high)).all():
                reasons.append('patch_outside_source_region')
        if row['planar_motion']['median_residual_m']>stage.get('max_planar_residual_m',float('inf')):
            reasons.append('shape_change_prevents_reliable_yaw_fit')
        if abs(yaw)<stage.get('min_abs_yaw_deg',0.):
            reasons.append('insufficient_turn')
        if 'yaw_range_deg' in stage and not stage['yaw_range_deg'][0]<=yaw<=stage['yaw_range_deg'][1]:
            reasons.append('turn_outside_source_range')
        layer_yaw_difference=None
        if 'max_interlayer_yaw_difference_deg' in stage:
            limit=float(stage['max_interlayer_yaw_difference_deg'])
            if not np.isfinite(limit) or not 0.<=limit<=180.:
                raise ValueError('Interlayer turn tolerance must be between 0 and 180 degrees')
            motion=row.get('transport_by_initial_material_layer',{})
            if not {'upper','lower'}<=motion.keys():
                reasons.append('missing_layer_transport')
            else:
                delta=motion['upper']['yaw_deg']-motion['lower']['yaw_deg']
                layer_yaw_difference=abs((delta+180.)%360.-180.)
                if layer_yaw_difference>limit:
                    reasons.append('layers_turn_apart')
        continuity = None
        if 'contact_continuity' in stage:
            review = stage['contact_continuity']
            first,last = review['window']
            limit = review['max_surface_distance_m']
            missing = [item['frame'] for item in row['frames']
                       if first<=item['frame']<=last and (
                           item['sampled_surface_distance_upper_bound_m'] is None
                           or item['sampled_surface_distance_upper_bound_m']>limit)]
            longest = 0
            streak = 0
            previous_missing = None
            for frame in missing:
                streak = streak+1 if previous_missing==frame-1 else 1
                longest = max(longest,streak)
                previous_missing = frame
            continuity = review | {'missing_frames':missing,'max_observed_gap_frames':longest}
            if longest>review['max_gap_frames']:
                reasons.append('contact_continuity_gap')
        if {'no_sampled_pad_patch','patch_outside_source_region'}.intersection(reasons):
            next_probe='review_incoming_layers_and_tip_clearance'
        elif 'contact_continuity_gap' in reasons:
            next_probe='compare_pad_and_cloth_surface_through_contact_window'
        elif {'shape_change_prevents_reliable_yaw_fit','missing_layer_transport','layers_turn_apart'}.intersection(reasons):
            next_probe='review_layer_alignment_before_angle_tuning'
        elif reasons:
            next_probe='compare_pad_and_support_friction_at_fixed_incoming_pose'
        else:
            next_probe=None
        result={'label':name,'window':[begin,end],'passed':not reasons,'reasons':reasons,'next_probe':next_probe,
                'contact_xy_m':patch,'planar_motion':row['planar_motion']}
        if 'max_interlayer_yaw_difference_deg' in stage:
            result['interlayer_yaw_difference_deg']=layer_yaw_difference
        if continuity is not None:
            result['contact_continuity']=continuity
        checks.append(result)
    return checks


def read_prefix(prefix, *, full=False):
    meta = read_json(prefix / 'cloth-contact-boundary.json')
    diag = read_json(prefix / ('full-cloth-boundary.json' if full else 'diagnostic.json'))
    with np.load(prefix / 'cloth-contact-boundary.npz', allow_pickle=False) as archive:
        poses = archive['body_poses_xyzw']
    if meta['schema'] != 1 or meta['compiled_key'] != diag['compiled_key'] or not diag['finite']:
        raise ValueError('Boundary is not from the measured baseline prefix')
    if (not np.isfinite(poses).all() or poses.shape != (meta['steps_from_reset']+1, len(meta['bodies']), 7)
            or meta['physics_hz'] % meta['render_fps']):
        raise ValueError('Invalid boundary clock or collider poses')
    stride = meta['physics_hz'] // meta['render_fps']
    source_frames = diag['source_frames' if full else 'diagnostic_frames']
    if meta['settle_steps'] + (source_frames - 1)*stride != meta['steps_from_reset']:
        raise ValueError('Boundary must contain the complete prefix from reset, including settle')
    return meta, diag, poses, stride


def prepare(folder, record, meta, poses, stride, options):
    name = record['name']
    if record['pins']:
        raise ValueError(f'{name}: explicit attachments need a separate NeDO scene model')
    initial = np.asarray(record['initial_xyz'], dtype=np.float32)
    rest = np.asarray(record.get('rest_xyz',record['initial_xyz']), dtype=np.float32)
    faces = np.asarray(record['faces'], dtype=np.int32)
    tri = initial[faces]
    if (rest.shape!=initial.shape or not np.isfinite(rest).all() or not np.isfinite(initial).all()
            or (np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]),axis=1)<1.e-10).any()):
        raise ValueError('Cloth mesh has non-finite or degenerate triangles')
    meshes = meta['assets'][name]
    body, body_faces = boundary_mesh(meshes, meta['bodies'], poses)
    body_roles = np.concatenate([np.full(len(m['vertices']),m['role'],dtype='U8') for m in meshes])
    mesh_dir = folder / 'sequence'
    mesh_dir.mkdir(parents=True, exist_ok=False)
    optional = {}
    if record.get('local_hem_layer_gap'):
        optional['hem_layer_gap_m'] = np.asarray(record['hem_layer_gap_m'],dtype=np.float32)
        optional['support_hem_shell_m'] = np.asarray(record['support_hem_shell_m'],dtype=np.float32)
    np.savez(mesh_dir / 'garment.npz', cloth_positions=y_up(initial).astype(np.float32),
             rest=y_up(rest).astype(np.float32), cloth_velocities=np.zeros_like(initial),
             triangles=faces, component_id=np.zeros(len(initial), dtype=np.int32),**optional)
    hz = meta['physics_hz']
    np.savez(mesh_dir / 'body.npz', vertices=body, body_triangles=body_faces,body_vertex_role=body_roles,
             timestamps=np.arange(len(body), dtype=np.float64)/hz)
    factor = math.ceil(300/hz)
    dt = 1/(hz*factor)
    steps = meta['steps_from_reset']*factor
    sample = (meta['settle_steps'] + np.arange(1+(len(body)-1-meta['settle_steps'])//stride)*stride)*factor
    p = record['parameters']
    # Same geometry/commands; these are NeDO parameter priors, not a VBD constitutive conversion.
    material = {'density': p['areal_density_kg_m2'], 'edge_ke': p['bend'],
                'friction': .8, 'cloth_friction': .55} | options.get('material', {})
    physics = {'dt': dt, 'body_contact_radius': p['particle_radius_m'],
               'cloth_contact_radius': p['particle_radius_m']} | options.get('contact', {})
    if physics['dt'] != dt:
        raise ValueError('NeDO diagnostic dt must preserve the recorded clock')
    plan = {'sequence': str(mesh_dir.resolve()), 'material': material, 'physics': physics,
            'solver': {'iterations': options.get('iterations', 15), 'dat': True}, 'steps': steps,
            'save_stride': math.gcd(meta['settle_steps'], stride)*factor,
            'check_stride': max(1, stride*factor)}
    if optional:
        plan['local_hem_layer_gap'] = record['local_hem_layer_gap']
    if grip:=options.get('finite_layer_traction'):
        layers=record.get('initial_layer_reconstruction')
        if not layers or not 0.<float(grip['max_total_force_n'])<=3.:
            raise ValueError('A finite layer grip needs a two-layer diagnostic and a bounded force')
        if not (.005<=float(grip.get('capture_closing_speed_m_s',.0864))<=.2
                and .03<=float(grip.get('capture_window_s',.075))<=.25):
            raise ValueError('A finite layer grip requires a bounded closing speed and capture window')
        plan['finite_layer_traction'] = grip | {'upper_vertex_count':layers['upper_vertex_count']}
    if roles:=options.get('body_friction_by_role'):
        if not roles.keys()<=set(body_roles) or any(not 0.<=float(mu)<=1.5 for mu in roles.values()):
            raise ValueError('Role friction must match the recorded collider roles and physical range')
        plan['body_friction_by_role'] = roles
    if sliding:=options.get('support_sliding_friction'):
        static=(options.get('body_friction_by_role') or {}).get('support',material['friction'])
        if ('support' not in set(body_roles) or not .15<=float(sliding['kinetic_mu'])<=float(static)
                or not .005<=float(sliding['transition_speed_m_s'])<=.15):
            raise ValueError('Support sliding friction needs a calibrated role and bounded coefficients')
        plan['support_sliding_friction'] = sliding
    if compress:=options.get('pad_local_cloth_compression'):
        if not .0004<=float(compress['compressed_gap_m'])<physics['cloth_contact_radius']:
            raise ValueError('Pad compression must reduce the configured free cloth gap')
        plan['pad_local_cloth_compression'] = compress
    if radii:=options.get('body_contact_radius_by_role'):
        if not radii.keys()<=set(body_roles) or any(not 0.<float(radius)<=.006 for radius in radii.values()):
            raise ValueError('Role contact radii must match recorded collider roles and be at most 6 mm')
        plan['body_contact_radius_by_role'] = radii
    if crease:=options.get('cloth_crease_memory'):
        form=set(crease)-{'cap_deg','rate_hz','rest_band'}
        if form=={'yield_radius_m'}:
            bounded=.008<=float(crease['yield_radius_m'])<=.12
        else:
            bounded=form=={'yield_deg'} and 45<=float(crease['yield_deg'])<=160
        if (not bounded or not 0<float(crease.get('cap_deg',0))<=90
                or not 0<float(crease.get('rate_hz',0))<=15):
            raise ValueError('Cloth crease memory requires bounded yield, cap and rate parameters')
        if 'rest_band' in crease:
            band=crease['rest_band']
            axis=np.asarray(band['normal_xy'],dtype=float)
            if (axis.shape!=(2,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis),1.,atol=.01)
                    or not np.isfinite(float(band['center_m'])) or not .01<=float(band['half_width_m'])<=.15):
                raise ValueError('A crease band needs a finite material center, unit normal and bounded width')
            crease=crease | {'rest_band': {'normal_xyz': y_up([*axis,0.]).tolist(),
                                            'center_m': float(band['center_m']),
                                            'half_width_m': float(band['half_width_m'])}}
        plan['cloth_crease_memory'] = crease
    deterministic=options.get('deterministic_cloth',False)
    if type(deterministic) is not bool:
        raise ValueError('deterministic_cloth must be a boolean')
    if deterministic:
        plan['deterministic_cloth']=True
    if keep:=options.get('initial_curvature_retention'):
        layers=record.get('initial_layer_reconstruction')
        if (not layers or not {'seam','hem'}<=set(keep)<={'seam','hem','lower_hem'}
                or any(not 0.<=float(value)<=1. for value in keep.values())):
            raise ValueError('Initial curvature retention needs a reviewed two-layer candidate and bounded fractions')
        count=layers['upper_vertex_count']
        hem=record.get('first_grasp_target',{})
        ids=[]
        if hem:
            from .cloth_reconstruction import hem_band_weight
            top_faces=faces[(faces<count).all(1)]
            # The authoring target applies to the visible surface before the hidden layer is added.
            ids=np.flatnonzero(hem_band_weight(initial[:count],top_faces,hem['boundary_segments'],
                                               hem['max_rest_distance_m'])>0.).tolist()
        plan['initial_cloth_curvature']={'upper_vertex_count':count,'upper_hem_vertex_ids':ids,
                                         'seam_retention':keep['seam'],'hem_retention':keep['hem'],
                                         'lower_hem_retention':keep.get('lower_hem',0.)}
    return plan, sample, faces


def read_rollout(output, plan, sample, faces, vertices):
    result = read_json(output / 'result.json')
    if result.get('status') != 'complete' or result.get('steps') != plan['steps']:
        raise ValueError('NeDO did not complete the reset-to-prefix rollout')
    with np.load(output / 'rollout.npz', allow_pickle=False) as archive:
        clock, positions = archive['saved_steps'], archive['positions']
        if (not np.array_equal(archive['faces'], faces) or positions.shape != (len(clock), vertices, 3)
                or not np.isfinite(positions).all() or np.any(np.diff(clock) <= 0)):
            raise ValueError('NeDO rollout changed cloth topology or produced an invalid trajectory')
        indices = np.searchsorted(clock, sample)
        if (indices >= len(clock)).any() or not np.array_equal(clock[indices], sample):
            raise ValueError('NeDO is missing exact source-frame samples')
        return z_up(positions[indices])


def compare_response(points, record):
    policy = record.get('cloth_validation', {})
    start, end = policy.get('first_grasp_window', [0, 0])
    stop = min(len(points)-1, policy.get('first_release_window', [len(points)-1])[0])
    if end > stop or start >= len(points):
        return {'first_lifted_area_fraction': None, 'peak_local_p90_length_ratio': None}
    lifted = lifted_cloth_area_fraction(points[start:stop+1], record, before_grasp=points[max(0,start-1)])
    report = {'first_lifted_area_fraction': float(lifted.max()), 'peak_local_p90_length_ratio': None}
    placement = policy.get('first_placement_frame',policy.get('first_release_window',[len(points)])[-1])
    if 0 < placement < len(points):
        faces = np.asarray(record['faces'])
        original = cloth_area(points[0],faces)
        if original>0.:
            report.update(first_placement_frame=placement,
                          first_placement_footprint_ratio=cloth_area(points[placement],faces)/original)
    target = record.get('first_grasp_target')
    if target is not None:
        rest, faces = np.asarray(record['initial_xyz']), np.asarray(record['faces'])
        edges = np.unique(np.sort(faces[:, [0,1,1,2,2,0]].reshape(-1, 2), axis=1), axis=0)
        target_ids = np.unique(target['boundary_segments'])
        keep = np.isin(edges, target_ids).any(axis=1)
        edges = edges[keep]
        if len(edges):
            length = np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]], axis=1)
            now = points[start:stop+1]
            ratio = np.linalg.norm(now[:,edges[:,0]]-now[:,edges[:,1]], axis=-1) / np.maximum(length,1.e-9)
            report['peak_local_p90_length_ratio'] = float(np.percentile(ratio,90,axis=1).max())
    return report


def next_probe(result, record):
    """Choose a diagnostic from the first missing evidence, never promote a solver."""
    validation = record.get('cloth_validation', {})
    grasp = validation.get('first_grasp_window')
    if not validation.get('grasp_required',True) or not grasp:
        return 'review_source_shape_and_motion'
    audit = result.get('nedo_pad_proximity')
    if not audit or audit['frames'][-1]['frame']<grasp[1]:
        return 'measure_complete_source_grasp_window'
    if result['nedo_sampled_dropped_contact_candidates']:
        return 'fix_contact_candidate_capacity'
    if result['nedo_sampled_body_max_depth_mm']>1000*record['parameters']['particle_radius_m']:
        return 'check_collider_winding_clearance_and_moving_contact'
    field = 'target_vertices' if record.get('first_grasp_target') else 'bilateral_vertices'
    if not any(row[field]>=2 for row in audit['frames'] if row['frame']<=grasp[1]):
        return 'review_source_edge_and_pad_registration'
    response = result['nedo']
    area, stretch = response['first_lifted_area_fraction'], response['peak_local_p90_length_ratio']
    if area is None or area<validation.get('min_first_lifted_area_fraction',0.):
        return 'check_load_bearing_contact_before_tuning_bend'
    if stretch is not None and stretch>validation.get('max_grasp_adjacent_length_ratio',float('inf')):
        return 'compare_local_stretch_and_material_prior'
    return 'review_source_aligned_release_and_fold'


def refinement_for(result, plan):
    """One bounded, observable change. Geometry failures need new evidence."""
    material = plan['material'].copy()
    before = material.copy()
    reason = result.get('next_probe')
    if reason == 'check_load_bearing_contact_before_tuning_bend':
        mu = material['friction']
        if not 0 <= mu < 1.05:
            return None
        material['friction'] = min(1.05,mu+.15)
    elif reason == 'compare_local_stretch_and_material_prior':
        for key,default in [('tri_ke',10.),('tri_ka',20.)]:
            material[key] = material.get(key,default)*1.5
    else:
        return None
    return {'reason':reason, 'before':before, 'after':material}


@contextmanager
def inference_env(env):
    if env is not None or os.environ.get('CUDA_VISIBLE_DEVICES'):
        yield env if env is not None else os.environ.copy()
        return
    from r2s_newton.host import reserve_gpu
    with reserve_gpu() as gpu:
        yield os.environ | {'CUDA_VISIBLE_DEVICES':gpu}


def invoke(python, repo, asset_dir, checkpoint, env):
    settings=read_json(asset_dir/'plan.yaml')
    requested=[key for key in ('body_friction_by_role','body_contact_radius_by_role','cloth_crease_memory',
                               'initial_cloth_curvature','local_hem_layer_gap','finite_layer_traction',
                               'support_sliding_friction','pad_local_cloth_compression',
                               'deterministic_cloth') if key in settings]
    if requested:
        adapter=(repo/'infer.py').read_text()
        if any(key not in adapter for key in requested):
            raise ValueError('This NeDO checkout lacks a requested cloth adapter capability')
        if 'yield_radius_m' in settings.get('cloth_crease_memory',{}) and 'yield_radius_m' not in adapter:
            raise ValueError('This NeDO checkout lacks radius-based crease memory')
        if 'rest_band' in settings.get('cloth_crease_memory',{}) and 'rest_band' not in adapter:
            raise ValueError('This NeDO checkout lacks crease memory in a rest-mesh band')
    timing={'capture_closing_speed_m_s','capture_window_s'}.intersection(settings.get('finite_layer_traction',{}))
    if timing:
        pinch=repo/'nedo/pinch.py'
        if not pinch.is_file() or any(key not in pinch.read_text() for key in timing):
            raise ValueError('This NeDO checkout lacks configurable layer capture timing')
    output = asset_dir/'nedo'
    with inference_env(env) as inference, (asset_dir/'nedo.log').open('w') as log:
        if settings.get('deterministic_cloth'):
            inference={'CUBLAS_WORKSPACE_CONFIG':':4096:8'} | inference
        subprocess.run([str(python),str(repo/'infer.py'),'--config',str(asset_dir/'plan.yaml'),
                        '--weights',str(checkpoint),'--output',str(output)], cwd=repo, env=inference,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    return output


def run(prefix, folder, python, repo, *, options=None, env=None):
    meta, diag, poses, stride = read_prefix(prefix)
    repo, folder = repo.resolve(), folder.resolve()
    checkpoint = repo / 'checkpoints/2026-12-05.pt'
    for path in (checkpoint, repo/'config.yaml', repo/'infer.py'):
        if not path.is_file():
            raise ValueError(f'Missing NeDO inference file: {path}')
    folder.mkdir(parents=True, exist_ok=False)
    report = {'schema':1, 'qualification': 'diagnostic_only', 'compiled_key':meta['compiled_key'],
              'frames':diag['diagnostic_frames'], 'full_replay_slots_used':0, 'assets':{},
              'upstream_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
              'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    report_path = folder/'comparison.json'
    for record in read_json(prefix/'source/particle-scene.json')['particles']:
        if record['kind'] != 'deformable':
            continue
        name = record['name']
        if name not in meta['assets'] or Path(name).name != name or name in {'.','..'}:
            raise ValueError('Missing or invalid cloth boundary asset')
        asset_dir = folder/name
        asset_result = {'status':'running'}
        report['assets'][name] = asset_result
        write_json(report_path, report)
        try:
            settings=options or {}
            effective=settings | settings.get('assets',{}).get(name,{})
            plan, sample, faces = prepare(asset_dir, record, meta, poses, stride, effective)
            plan['base_config'] = str(repo/'config.yaml')
            write_json(asset_dir/'plan.yaml', plan)   # JSON is a YAML subset.
            output = invoke(python,repo,asset_dir,checkpoint,env)
            xyz = read_rollout(output, plan, sample, faces, len(record['initial_xyz']))
            with np.load(prefix/'scene-particle-trajectory.npz',allow_pickle=False) as traces:
                baseline = traces[name]
            if baseline.shape != xyz.shape or not np.isfinite(baseline).all():
                raise ValueError('VBD and NeDO source-frame samples do not match')
            rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
            if not rows or rows[-1]['step'] != plan['steps'] or not all(
                    np.isfinite(row.get('body_max_depth_mm',np.nan)) for row in rows):
                raise ValueError('NeDO did not report collider penetration for the measured prefix')
            np.savez_compressed(asset_dir/'source-frame-cloth.npz', vbd=baseline, nedo=xyz, faces=faces)
            asset_result.update(status='measured', baseline=compare_response(baseline,record),
                                nedo=compare_response(xyz,record),
                                baseline_pad_proximity=pad_proximity(baseline,record,meta,poses,stride),
                                nedo_pad_proximity=pad_proximity(xyz,record,meta,poses,stride),
                                nedo_sampled_body_max_depth_mm=max(row['body_max_depth_mm'] for row in rows),
                                nedo_sampled_dropped_contact_candidates=max(sum(row.get(k,0) for k in
                                    ('ee_dropped_last_query','vt_dropped_last_query')) for row in rows),
                                nedo_solver_seconds=rows[-1]['seconds'],
                                vbd_pinch_assist=bool(record.get('pinch_constraint')),
                                different_contact_and_material_models=True,
                                unported_vbd_features=[key for key in ('flat_bending_rest','particle_radii_m',
                                    'bend_multiplier_by_vertex','strain_limit') if record.get(key) is not None],
                                contact_event_assessment='requires_review; no events copied from VBD')
            asset_result['next_probe'] = next_probe(asset_result,record)
            asset_result['bounded_refinement'] = refinement_for(asset_result,plan)
            if review:=effective.get('source_height_check'):
                from .cloth_source_hem import height_review
                asset_result['source_height_check'] = {
                    'reference_frame':review['reference_frame'],
                    'vbd': height_review(baseline,faces,review['points_world_m'],review['frames']),
                    'nedo': height_review(xyz,faces,review['points_world_m'],review['frames']),
                }
            contact_options=effective.copy()
            contact_options.setdefault('manipulation_review',record.get('cloth_validation',{}).get('manipulation_review',[]))
            if contact_options.get('closed_pad_windows') or contact_options['manipulation_review']:
                from .cloth_full_capture import stage_contact
                both={k:stage_contact(points,record,meta,poses,stride,contact_options)
                      for k,points in [('vbd',baseline),('nedo',xyz)]}
                asset_result['closed_pad_motion']={k:v['closed_pad_motion'] for k,v in both.items()}
                if contact_options['manipulation_review']:
                    asset_result['manipulation_checks']={k:v['manipulation_checks'] for k,v in both.items()}
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            asset_result.update(status='failed', error=str(exc))
        write_json(report_path, report)
    return report


def refine_once(prefix, folder, python, repo, report, *, options=None, env=None):
    """Reuse the exact rigid prefix for an evidence-backed material trial."""
    trials = {name:result['bounded_refinement'] for name,result in report['assets'].items()
              if result.get('bounded_refinement')}
    if not trials:
        return None
    settings = options or {}
    override = settings.get('assets',{}).copy()
    for name,trial in trials.items():
        override[name] = override.get(name,{}) | {'material':trial['after']}
    return run(prefix,folder,python,repo,options=settings | {'assets':override},env=env)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prefix', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--nedo-python', type=Path, required=True)
    cli.add_argument('--nedo-repo', type=Path, required=True)
    args = cli.parse_args()
    result = run(args.prefix,args.out,args.nedo_python.absolute(),args.nedo_repo)
    raise SystemExit(int(not result['assets'] or any(r['status']!='measured' for r in result['assets'].values())))
