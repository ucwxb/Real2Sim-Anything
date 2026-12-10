"""Solve and seal a complete external-cloth recording for the Dev progress page."""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

from r2s_newton.cloth_capture import CAPTURE_FILES, file_hash, verify_external_capture
from r2s_newton.contract import checked_compiled, read_json, write_json
from .cloth_solver_compare import (calibrated_pad_tip_candidate, closed_pad_motion, compare_response, invoke,
                                   manipulation_checks, pad_proximity,
                                   prepare, read_prefix, read_rollout)
from .particle_scene_results import cloth_area, cloth_result, folded_half_overlap, lifted_cloth_area_fraction


def stage_geometry(points, faces, record, options):
    """Report source-annotated layer registration and later lifts without retiming the trace."""
    reports={}
    if observations:=options.get('source_surface_review'):
        from .cloth_source_hem import source_surface_review
        reports['source_surface']=source_surface_review(points,faces,observations)
    folds=[]
    rest=record.get('rest_xyz',record['initial_xyz'])
    for step in options.get('fold_review',[]):
        frame=step['frame']
        if type(frame) is not int or frame<0:
            raise ValueError('Fold review needs an original nonnegative frame')
        row={'frame':frame}
        row.update(folded_half_overlap(points[frame],faces,rest,step['axis_xy'])
                   if frame<len(points) else {'status':'pending'})
        folds.append(row)
    if folds:
        reports['fold_alignment']=folds
    if windows:=options.get('fold_settling_review'):
        triangle=np.asarray(rest)[faces]
        rest_areas=np.linalg.norm(np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0]),axis=1)
        weights=np.bincount(faces.ravel(),weights=np.repeat(rest_areas,3),minlength=len(rest))
        reports['fold_settling']=[]
        for step in windows:
            start,end=step['window']
            growth=float(step['max_footprint_growth_ratio'])
            drift=float(step['max_centroid_drift_m'])
            if (type(start) is not int or type(end) is not int or not 0<=start<end
                    or not np.isfinite([growth,drift]).all() or growth<1. or drift<0.):
                raise ValueError('Fold settling needs an ordered source window and nonnegative limits')
            row={'window':[start,end],'passed':None}
            if start<len(points):
                sample=points[start:end+1]
                areas=np.array([cloth_area(frame,faces) for frame in sample])
                centers=np.average(sample[:,:,:2],axis=1,weights=weights)
                shifts=np.linalg.norm(centers-centers[0],axis=1)
                valid=(areas>0).all()
                ratios=areas/max(areas[0],1.e-9)
                exceeded=np.flatnonzero((ratios>growth)|(shifts>drift)|(areas<=0))
                passed=False if len(exceeded) else (True if end<len(points) else None)
                row.update(passed=passed,
                           baseline_footprint_m2=float(areas[0]),
                           peak_footprint_growth_ratio=float(ratios.max()) if valid else None,
                           max_centroid_drift_m=float(shifts.max()),
                           first_exceeded_frame=int(start+exceeded[0]) if len(exceeded) else None)
            reports['fold_settling'].append(row)
    lifts=[]
    for step in options.get('lift_review',[]):
        before=step['before_grasp']
        start,end=step['lift_window']
        if any(type(f) is not int for f in (before,start,end)) or not 0<=before<start<=end:
            raise ValueError('Lift review needs ordered original frame intervals')
        row={'before_grasp':before,'lift_window':[start,end]}
        if end>=len(points):
            row['status']='pending'
        else:
            area=lifted_cloth_area_fraction(points[start:end+1],record,before_grasp=points[before])
            row.update({'peak_lifted_area_fraction':float(area.max()),
                        'terminal_lifted_area_fraction':float(area[-1]),
                        'lifted_area_by_frame':area.tolist()})
        lifts.append(row)
    if lifts:
        reports['later_lift']=lifts
    if outlines:=options.get('outline_review'):
        from .cloth_reconstruction import outline_agreement
        reports['source_outline']=[]
        for obs in outlines:
            frame=obs['frame']
            if type(frame) is not int or frame<0:
                raise ValueError('Outline review needs an original nonnegative frame')
            attribution=None
            if material:=obs.get('excess_material_review'):
                before=material['reference_frame']
                if type(before) is not int or not 0<=before<=frame:
                    raise ValueError('Excess cloth review needs an original reference frame no later than its outline')
                if frame<len(points):
                    attribution={
                        'before':points[before],
                        'layer_split':record.get('initial_layer_reconstruction',{}).get('upper_vertex_count'),
                        'support_height_m':material['support_height_m'],
                        'lift_height_m':material['lift_height_m'],
                        'border_margin_px':material.get('border_margin_px',0),
                    }
            measures=(outline_agreement(points[frame],faces,obs,excess_material=attribution)
                      if frame<len(points) else {'status':'pending'})
            minimum=obs.get('min_silhouette_iou')
            maximum=obs.get('max_projected_area_ratio')
            if minimum is not None or maximum is not None:
                if ((minimum is not None and (type(minimum) not in (int,float) or not 0.<minimum<=1.))
                        or (maximum is not None and (type(maximum) not in (int,float)
                                                    or not 1.<=maximum<float('inf')))):
                    raise ValueError('Source outline limits need a positive IoU and an area ratio at least one')
                measures['passed']=None if frame>=len(points) else (
                    (minimum is None or measures['silhouette_iou']>=minimum)
                    and (maximum is None or measures['simulated_to_source_area']<=maximum))
            reports['source_outline'].append({'frame':frame,'view':obs['view'],**measures})
    if transport:=options.get('material_transport_review'):
        from .cloth_reconstruction import material_image_transport
        reports['material_transport']=[]
        for obs in transport:
            begin,end=obs['window']
            limits={unit:obs[f'max_median_motion_error_{unit}'] for unit in ('px','m')
                    if f'max_median_motion_error_{unit}' in obs}
            minimum=obs['min_matches']
            if (type(begin) is not int or type(end) is not int or not 0<=begin<end
                    or not limits or any(type(limit) not in (float,int) or not 0.<limit<float('inf')
                                         for limit in limits.values())
                    or ('m' in limits and not {'source_start_world_m','source_end_world_m'}.issubset(obs))
                    or type(minimum) is not int or not 3<=minimum<=512):
                raise ValueError('Material transport needs ordered frames and finite match limits')
            row={'window':[begin,end],'view':obs['view'],'passed':None}
            if 'label' in obs:
                label=obs['label']
                if not isinstance(label,str) or not label.strip():
                    raise ValueError('Material transport label must be nonempty text')
                row['label']=label
            if end<len(points):
                values=material_image_transport(points[begin],points[end],faces,obs)
                row.update(values)
                row['passed']=(row['matched_tracks']>=minimum
                               and all(row[f'median_motion_error_{unit}']<=limit for unit,limit in limits.items()))
            reports['material_transport'].append(row)
    if layers:=record.get('initial_layer_reconstruction'):
        count=layers['upper_vertex_count']
        frames=options.get('layer_review_frames',[0])
        reports['initial_layers']=[]
        for frame in frames:
            if type(frame) is not int or frame<0:
                raise ValueError('Layer review needs original nonnegative frame indices')
            row={'frame':frame}
            if frame>=len(points):
                row['status']='pending'
            else:
                delta=points[frame,:count]-points[frame,count:2*count]
                row.update(layer_gap_median_m=float(np.median(delta[:,2])),
                           paired_xy_offset_median_m=float(np.median(np.linalg.norm(delta[:,:2],axis=1))))
            reports['initial_layers'].append(row)
    return reports


def stage_contact(points, record, meta, poses, stride, options):
    stages=options.get('manipulation_review',[])
    retreats=options.get('pad_retreat_review',[])
    windows={tuple(w) for w in options.get('closed_pad_windows',[])}
    windows.update(tuple(s['window']) for s in stages)
    windows.update(tuple(s['window']) for s in retreats)
    surface_limits = {}
    for stage in stages:
        if 'contact_continuity' not in stage:
            continue
        review = stage['contact_continuity']
        begin,end = stage['window']
        first,last = review['window']
        max_gap = review['max_gap_frames']
        limit = review['max_surface_distance_m']
        if (any(type(frame) is not int for frame in (first,last,max_gap)) or not begin<=first<=last<=end
                or not 0<=max_gap<=last-first or type(limit) not in (int,float) or not 0.<limit<=.012):
            raise ValueError('Contact continuity needs a source subwindow and bounded gap and distance limits')
        for frame in range(first,last+1):
            surface_limits.setdefault(frame,[]).append(limit)
    for retreat in retreats:
        first,last = retreat['window']
        clearance = float(retreat['min_clearance_m'])
        if not 0.<clearance<=.012:
            raise ValueError('Pad retreat clearance must be positive and within the sampled search distance')
        for frame in range(first,last+1):
            surface_limits.setdefault(frame,[]).append(clearance)
    radius=options.get('body_contact_radius_by_role',{}).get('pad',options.get('contact',{}).get(
        'body_contact_radius',record['parameters']['particle_radius_m']))
    reports=closed_pad_motion(points,record,meta,poses,stride,sorted(windows),pad_contact_radius_m=radius,
                              surface_review_limits=surface_limits)
    result={'closed_pad_motion':reports}
    if stages:
        checks=manipulation_checks(reports,stages)
        failure=next((item for item in checks if item['passed'] is False),None)
        result.update(manipulation_checks=checks,first_failed_manipulation=failure)
    if retreats:
        result['pad_retreat_checks']=[]
        by_window={tuple(row['window']):row for row in reports}
        for step in retreats:
            clearance=float(step['min_clearance_m'])
            row=by_window[tuple(step['window'])]
            frames=row.get('frames',[])
            observed=[f['sampled_surface_distance_upper_bound_m']
                      for f in frames if f['sampled_surface_distance_upper_bound_m'] is not None]
            vertices=[f['closest_sampled_vertex_m'] for f in frames if f['closest_sampled_vertex_m'] is not None]
            violations=[f['frame'] for f in frames if f['sampled_surface_distance_upper_bound_m'] is not None
                        and f['sampled_surface_distance_upper_bound_m']<clearance]
            last_below=violations[-1] if violations else None
            first_stable=(row['window'][0] if last_below is None else last_below+1)
            result['pad_retreat_checks'].append({'window':row['window'],'min_clearance_m':clearance,
                'passed':False if violations else (True if row['complete'] else None),
                'first_frame_below_clearance':next(iter(violations),None),
                'last_frame_below_clearance':last_below,
                'first_frame_clear_through_window_end':first_stable
                    if row['complete'] and first_stable<=row['window'][1] else None,
                'closest_sampled_vertex_m':min(vertices,default=None),
                'sampled_surface_distance_upper_bound_m':min(observed,default=None)})
    return result


def bind_observed_kinematics(compiled, rigid, output, *, rigid_compiled=None):
    """Bind compiled source poses to the equivalent recorded rigid scene for review."""
    compiled,rigid,output=map(lambda path:Path(path).resolve(),(compiled,rigid,output))
    manifest=checked_compiled(compiled)
    program=manifest['inputs']['program']
    clock,certificate,_,stride=read_prefix(rigid,full=True)
    reference=manifest if rigid_compiled is None else checked_compiled(rigid_compiled)
    if clock['compiled_key']!=reference['key'] or certificate.get('kind')!='rigid_boundary_only':
        raise ValueError('Measure the rigid replay clock for this compiled scene before binding observations')
    names=('cloth-contact-boundary.json','cloth-contact-boundary.npz','source-robot-fk.npz','provenance.json')
    if reference['key']!=manifest['key']:
        rigid_input=reference['inputs']
        edited={'particle-scene.json',*(f'observed-kinematics/{name}' for name in names)}
        program_files=program.keys() | rigid_input['program'].keys()
        if (any(manifest['inputs'][key]!=rigid_input[key] for key in
                ('task','usd_dependencies','twin_fingerprint','image_id','adapter_version'))
                or any(program.get(name)!=rigid_input['program'].get(name) for name in program_files-edited)
                or any(manifest['files'][name]!=reference['files'][name] for name in ('assembly.usda','path_map.json'))):
            raise ValueError('Reuse of a rigid replay requires identical rigid geometry, runtime and controls')
    directory=compiled/'source/observed-kinematics'
    hashes={name:file_hash(directory/name) for name in names}
    if any(program.get(f'observed-kinematics/{name}')!=value for name,value in hashes.items()):
        raise ValueError('Source kinematics must be bound to the compiled program')
    provenance=read_json(directory/'provenance.json')
    stable_inputs=provenance['unchanged_program_inputs']
    if any(program.get(name)!=value for name,value in stable_inputs.items()):
        raise ValueError('Observation bindings changed the source controls or camera calibration')
    if any(name not in stable_inputs for name in ('controls.npz','source-camera-calibration.json')):
        raise ValueError('The source control and camera fingerprints are required')
    meta=read_json(directory/names[0])
    time_fields=('physics_hz','render_fps','settle_steps','steps_from_reset')
    if (any(meta[name]!=clock[name] for name in time_fields) or meta['assets'].keys()!=clock['assets'].keys()
            or provenance['source_frame_count']!=certificate['source_frames']
            or meta['compiled_key']!=provenance['boundary_original_key']):
        raise ValueError('Observed colliders disagree with the source replay clock or cloth scene')
    with np.load(directory/names[1],allow_pickle=False) as archive:
        poses=archive['body_poses_xyzw']
    with np.load(directory/names[2],allow_pickle=False) as archive:
        body_paths,trace,fps=archive['body_paths'],archive['positions_rotations_xyzw'],archive['fps']
        source_joints=archive['q']
    with np.load(rigid/'render_trajectory.npz',allow_pickle=False) as archive:
        rigid_paths=archive['body_paths']
    steps=clock['steps_from_reset']
    frames=certificate['source_frames']
    ids=np.asarray(meta['bodies'])
    if (source_joints.ndim!=2 or len(source_joints)!=steps+1 or not np.isfinite(source_joints).all()
            or poses.shape!=(steps+1,len(ids),7) or trace.shape!=(frames,len(rigid_paths),7)
            or float(fps)!=clock['render_fps'] or not np.array_equal(body_paths,rigid_paths)
            or not np.isfinite(poses).all() or not np.isfinite(trace).all()
            or not np.issubdtype(ids.dtype,np.integer) or (ids< -1).any() or (ids>=len(body_paths)).any()):
        raise ValueError('Invalid observed joint, body, or render trajectory')
    moving=ids>=0
    frame_steps=clock['settle_steps']+np.arange(frames)*stride
    physical=poses[frame_steps][:,moving]
    visual=trace[:,ids[moving]]
    alignment=(physical[...,3:]*visual[...,3:]).sum(-1)
    if (not np.allclose(physical[...,:3],visual[...,:3],atol=1.e-4,rtol=0.)
            or not np.allclose(np.abs(alignment),1.,atol=1.e-5,rtol=0.)):
        raise ValueError('Rendered source poses disagree with the recorded physical colliders')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/names[0],meta | {'compiled_key':manifest['key']})
    shutil.copyfile(directory/names[1],output/names[1])
    write_json(output/'full-cloth-boundary.json',certificate | {'kind':'source_measured_cloth_boundary',
               'compiled_key':manifest['key'],'reference_rigid_compiled_key':reference['key'],
               'observation_sha256':hashes,'reference_rigid_boundary_sha256':file_hash(rigid/'full-cloth-boundary.json')})
    np.savez_compressed(output/'render_trajectory.npz',body_paths=body_paths,positions_rotations_xyzw=trace,fps=fps)
    (output/'source').symlink_to(compiled/'source',target_is_directory=True)
    return output


def solve(boundary, boundary_compiled, render_compiled, out, python, repo, *, views, options, env=None):
    original=checked_compiled(boundary_compiled)
    render=checked_compiled(render_compiled)
    for field in ('task','program','twin_fingerprint','image_id'):
        if render['inputs'][field]!=original['inputs'][field]:
            raise ValueError('NeDO review needs the same scene, cameras, and original controls')
    meta,diag,poses,stride=read_prefix(boundary,full=True)
    if meta['compiled_key']!=original['key']:
        raise ValueError('Full boundary recording belongs to a different program')
    out,repo=Path(out).resolve(),Path(repo).resolve()
    out.mkdir(parents=True,exist_ok=False)
    capture=out/'render-input'
    capture.mkdir()
    checkpoint=repo/'checkpoints/2026-12-05.pt'
    xyz={}
    diagnostics={}
    role_friction={}
    crease_memory={}
    deterministic_assets=[]
    layer_traction={}
    for record in read_json(boundary/'source/particle-scene.json')['particles']:
        name=record['name']
        if record['kind']!='deformable' or name not in meta['assets'] or Path(name).name!=name or name in {'.','..'}:
            raise ValueError('Full external recording expects only recorded cloth assets')
        asset_dir=out/name
        effective=options | options.get('assets',{}).get(name,{})
        layered=record.get('initial_layer_reconstruction',{}).get('diagnostic_hypothesis')
        observed_review=(diag.get('kind')=='source_measured_cloth_boundary'
                         and effective.get('review_frozen_layered_asset') is True
                         and file_hash(boundary/'source/particle-scene.json')==original['inputs']['program']['particle-scene.json'])
        if (effective.get('initial_layer_hypothesis') or effective.get('local_hem_layer_gap')
                or effective.get('stereo_footprint_fit') or effective.get('pad_tip_candidate')
                or (layered and not observed_review)):
            raise ValueError('A layered hypothesis must pass the prefix and be rebuilt as a frozen renderable asset')
        for key in ('manipulation_review','pad_retreat_review','fold_settling_review','outline_review','source_surface_review',
                    'material_transport_review'):
            effective.setdefault(key,(record.get('cloth_validation') or {}).get(key,[]))
        plan,sample,faces=prepare(asset_dir,record,meta,poses,stride,effective)
        if 'body_friction_by_role' in plan:
            role_friction[name]=plan['body_friction_by_role']
        if 'cloth_crease_memory' in plan:
            crease_memory[name]=plan['cloth_crease_memory']
        if plan.get('deterministic_cloth'):
            deterministic_assets.append(name)
        if 'finite_layer_traction' in plan:
            layer_traction[name]=plan['finite_layer_traction']
        plan['base_config']=str(repo/'config.yaml')
        write_json(asset_dir/'plan.yaml',plan)
        raw=invoke(python,repo,asset_dir,checkpoint,env)
        xyz[name]=points=read_rollout(raw,plan,sample,faces,len(record['initial_xyz']))
        if len(points)!=diag['source_frames']:
            raise ValueError('NeDO trajectory is missing expected source frames')
        policy=record.get('cloth_validation',{}) | effective.get('review_event_windows',{})
        reviewed=record | {'cloth_validation':policy}
        diagnostics[name]={
            'initial_response':compare_response(points,reviewed),
            'placement':cloth_result(points,reviewed,{'fps':meta['render_fps']},
                                     {'folded_frames':effective.get('folded_frames',[])}),
            'bilateral_proximity':pad_proximity(points,reviewed,meta,poses,stride),
            **stage_contact(points,reviewed,meta,poses,stride,effective),
            **stage_geometry(points,faces,reviewed,effective),
        }
        if name in layer_traction:
            diagnostics[name]['finite_layer_traction_events']=read_json(raw/'result.json')['layer_traction_events']
        # The diagnostics above do not qualify cloth for delivery.
        diagnostics[name]['placement'].pop('passed',None)
    for name in ('render_trajectory.npz','full-cloth-boundary.json'):
        shutil.copyfile(boundary/name,capture/name)
    np.savez_compressed(capture/'scene-particle-trajectory.npz',**xyz)
    receipt={'solver':'nedo','qualification':'repair_record','compiled_key':render['key'],
             'boundary_key':original['key'],'frames':diag['source_frames'],'fps':meta['render_fps'],'views':list(views),
             'upstream_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
             'weights_sha256':file_hash(checkpoint),'files':{name:file_hash(capture/name) for name in sorted(CAPTURE_FILES)}}
    if role_friction:
        receipt['body_friction_by_role']=role_friction
    if crease_memory:
        receipt['cloth_crease_memory']=crease_memory
    if deterministic_assets:
        receipt['deterministic_cloth_assets']=deterministic_assets
    if layer_traction:
        receipt['finite_layer_traction']=layer_traction
    if role_friction or crease_memory or deterministic_assets or layer_traction:
        adapter_files=['infer.py','nedo/energy/kernels.py','nedo/energy/physical.py']
        if layer_traction:
            adapter_files.append('nedo/pinch.py')
        receipt['adapter_code_sha256']={name:file_hash(repo/name) for name in adapter_files}
    write_json(capture/'external-cloth-capture.json',receipt)
    write_json(out/'full-cloth-assessment.json',{'capture':receipt,'assets':diagnostics,'independent_verified':False})
    verify_external_capture(capture,render)
    return capture


def recorded_prefix(boundary, out, python, repo, *, frames, record, options, env=None):
    """Size/physics A/B on a reset prefix of an existing full rigid recording."""
    meta,diag,poses,stride=read_prefix(boundary,full=True)
    policy=record.get("cloth_validation") or {}
    options={key:policy.get(key,[]) for key in
             ("manipulation_review","pad_retreat_review","fold_settling_review","outline_review","source_surface_review",
              "material_transport_review")} | options
    if type(frames) is not int or not 2<=frames<diag["source_frames"]:
        raise ValueError("A probe must stop at an original frame before the episode ends")
    steps=meta["settle_steps"]+(frames-1)*stride
    meta=meta | {"steps_from_reset":steps}
    poses=poses[:steps+1]
    out,repo=Path(out).resolve(),Path(repo).resolve()
    if initial_layer:=options.get('initial_layer_hypothesis'):
        from .cloth_source_hem import folded_layer_candidate
        record=folded_layer_candidate(record,**initial_layer)
    if hem:=options.get('local_hem_layer_gap'):
        from .cloth_source_hem import local_hem_layer_gap
        record=local_hem_layer_gap(record,**hem,base_gap_m=options.get('contact',{}).get(
                                   'cloth_contact_radius',record['parameters']['particle_radius_m']))
    if footprint:=options.get('stereo_footprint_fit'):
        from .cloth_source_hem import fit_layered_footprint
        record=fit_layered_footprint(record,**footprint)
    if tip:=options.get('pad_tip_candidate'):
        meta=calibrated_pad_tip_candidate(meta,record['name'],tip)
    checkpoint=repo/"checkpoints/2026-12-05.pt"
    plan,sample,faces=prepare(out,record,meta,poses,stride,options)
    plan["base_config"]=str(repo/"config.yaml")
    write_json(out/"plan.yaml",plan)
    write_json(out/"cloth-asset.json",record)
    result=invoke(python,repo,out,checkpoint,env)
    points=read_rollout(result,plan,sample,faces,len(record["initial_xyz"]))
    if len(points)!=frames:
        raise ValueError("Probe missed requested source frames")
    reviewed=record | {"cloth_validation":record.get("cloth_validation",{}) | options.get("review_event_windows",{})}
    metrics={"qualification":"diagnostic_only","frames":frames,"boundary_key":meta["compiled_key"],
             "initial_response":compare_response(points,reviewed),
             "bilateral_proximity":pad_proximity(points,reviewed,meta,poses,stride),
             **stage_contact(points,reviewed,meta,poses,stride,options),
             **stage_geometry(points,faces,reviewed,options)}
    if 'finite_layer_traction' in plan:
        metrics['finite_layer_traction_events']=read_json(result/'result.json')['layer_traction_events']
    if tip:
        metrics['pad_tip_candidate']=tip
    np.savez_compressed(out/"source-frame-cloth.npz",points=points,faces=faces)
    write_json(out/"probe-assessment.json",metrics)
    return metrics


def state_seeded_contact_probe(boundary, out, python, repo, *, start, end, record, state, options, env=None):
    """Counterfactual: solve a later grasp using a measured incoming cloth pose."""
    meta,diag,poses,stride=read_prefix(boundary,full=True)
    if not 0<start<end<diag["source_frames"]:
        raise ValueError("State-seeded diagnostic needs a bounded original-frame window")
    state=np.asarray(state).tolist()
    seeded=record | {"rest_xyz":record.get("rest_xyz",record["initial_xyz"]),"initial_xyz":state}
    first_step=meta["settle_steps"]+start*stride
    steps=(end-start)*stride
    meta=meta | {"steps_from_reset":steps,"settle_steps":0}
    poses=poses[first_step:first_step+steps+1]
    out,repo=Path(out).resolve(),Path(repo).resolve()
    plan,sample,faces=prepare(out,seeded,meta,poses,stride,options)
    plan["base_config"]=str(repo/"config.yaml")
    write_json(out/"plan.yaml",plan)
    result=invoke(python,repo,out,repo/"checkpoints/2026-12-05.pt",env)
    points=read_rollout(result,plan,sample,faces,len(state))
    np.savez_compressed(out/"source-frame-cloth.npz",points=points,faces=faces,first_frame=start)
    grasp=options["grasp_window"]
    lift=options["lift_window"]
    if not start<=grasp[0]<=grasp[1]<lift[0]<=lift[1]<=end:
        raise ValueError("Grasp and lift windows must follow the seeded diagnostic clock")
    policy={"first_grasp_window":[f-start for f in grasp]}
    reviewed=(record | {"cloth_validation":policy})
    # A later material target must be annotated separately; the first-grasp label
    # must not be silently reused.
    reviewed.pop("first_grasp_target",None)
    proximity=pad_proximity(points,reviewed,meta,poses,stride)
    for row in proximity["frames"]:
        row["frame"]+=start
    air=lifted_cloth_area_fraction(points[lift[0]-start:lift[1]-start+1],record,
                                  before_grasp=points[grasp[0]-start])
    report={"qualification":"counterfactual_only", "initial_velocity":"stationary hypothesis",
            "window":[start,end],"boundary_key":meta["compiled_key"],
            "bilateral_proximity":proximity,"peak_lifted_area_fraction":float(air.max()),
            "terminal_lifted_area_fraction":float(air[-1])}
    write_json(out/"probe-assessment.json",report)
    return report


def state_seeded_manipulation_probe(boundary, out, python, repo, *, start, end, record, state, options, env=None):
    """Counterfactual: isolate closed-pad turns from the previous fold placement."""
    meta,diag,poses,stride=read_prefix(boundary,full=True)
    if not 0<start<end<diag["source_frames"]:
        raise ValueError("Manipulation probe needs a bounded original-frame interval")
    offset=[]
    for stage in options["manipulation_review"]:
        item=stage | {"window":[f-start for f in stage["window"]]}
        if "contact_continuity" in stage:
            review=stage["contact_continuity"]
            item["contact_continuity"]=review | {"window":[f-start for f in review["window"]]}
        offset.append(item)
    if any(not 0<=a<=b<=end-start for a,b in (s["window"] for s in offset)):
        raise ValueError("Manipulation windows outside the seeded interval")
    sampled=meta["settle_steps"]+start*stride
    steps=(end-start)*stride
    trimmed=meta|{"steps_from_reset":steps,"settle_steps":0}
    poses=poses[sampled:sampled+steps+1]
    out,repo=Path(out).resolve(),Path(repo).resolve()
    seeded=record|{"rest_xyz":record.get("rest_xyz",record["initial_xyz"]),
                   "initial_xyz":np.asarray(state).tolist(),"first_grasp_target":None}
    # Do not derive a new preferred rest curvature from the supplied folded state.
    settings={k:v for k,v in options.items()
              if k not in {"initial_curvature_retention","finite_layer_traction"}}
    plan,sample,faces=prepare(out,seeded,trimmed,poses,stride,settings)
    plan["base_config"]=str(repo/"config.yaml")
    write_json(out/"plan.yaml",plan)
    result=invoke(python,repo,out,repo/"checkpoints/2026-12-05.pt",env)
    points=read_rollout(result,plan,sample,faces,len(seeded["initial_xyz"]))
    checks=stage_contact(points,seeded,trimmed,poses,stride,
                         {k:settings[k] for k in ('contact','body_contact_radius_by_role') if k in settings}
                         | {"manipulation_review":offset})
    for row in checks["closed_pad_motion"]:
        row["window"]=[f+start for f in row["window"]]
        if row["first_near_frame"] is not None:
            row["first_near_frame"]+=start
        for frame in row["frames"]:
            frame["frame"]+=start
    for row in checks["manipulation_checks"]:
        row["window"]=[f+start for f in row["window"]]
        if "contact_continuity" in row:
            review=row["contact_continuity"]
            review["window"]=[f+start for f in review["window"]]
            review["missing_frames"]=[f+start for f in review["missing_frames"]]
    outlines=[o|{"frame":o["frame"]-start} for o in options.get("outline_review",[]) if start<=o["frame"]<=end]
    shape=stage_geometry(points,faces,seeded,{"outline_review":outlines,"layer_review_frames":[]})
    for row in shape.get("source_outline",[]):
        row["frame"]+=start
    report={"qualification":"counterfactual_only","window":[start,end],"boundary_key":meta["compiled_key"],
            "initial_velocity":"stationary hypothesis",**checks,**shape}
    np.savez_compressed(out/"source-frame-cloth.npz",points=points,faces=faces,first_frame=start)
    write_json(out/"probe-assessment.json",report)
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--boundary",type=Path,required=True)
    cli.add_argument("--boundary-compiled",type=Path)
    cli.add_argument("--render-compiled",type=Path)
    cli.add_argument("--prefix-frames",type=int,help="Stop early and save a diagnostic; no full capture is sealed")
    cli.add_argument("--asset",help="Select one cloth asset for a reset prefix")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--nedo-python",type=Path,required=True)
    cli.add_argument("--nedo-repo",type=Path,required=True)
    cli.add_argument("--settings",type=Path,required=True,help="Frozen NeDO solver and source-event settings")
    cli.add_argument("--view",action="append",help="A calibrated source camera; repeat for multiple views")
    args=cli.parse_args()
    settings=read_json(args.settings)
    if args.prefix_frames is not None:
        records=[row for row in read_json(args.boundary/'source/particle-scene.json')['particles']
                 if row['kind']=='deformable' and args.asset in (None,row['name'])]
        if len(records)!=1:
            cli.error("A reset prefix must select exactly one cloth asset")
        record=records[0]
        recorded_prefix(args.boundary,args.out,args.nedo_python.absolute(),args.nedo_repo,
                        frames=args.prefix_frames,record=record,
                        options=settings|settings.get('assets',{}).get(record['name'],{}))
        print(args.out/'probe-assessment.json')
        return
    if not (args.boundary_compiled and args.render_compiled and args.view):
        cli.error("A full capture requires both compiled manifests and at least one camera")
    path=solve(args.boundary,args.boundary_compiled,args.render_compiled,args.out,args.nedo_python.absolute(),
               args.nedo_repo,views=args.view,options=settings)
    print(path)


if __name__=="__main__":
    main()
