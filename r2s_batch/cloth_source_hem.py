"""Rebuild a contact-side cloth surface from bounded, source-only 3D tracks."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from r2s_newton.contract import read_json, write_json


def surface_height(points, triangles, *, strict=True, topmost=False):
    """Sample the mesh at world XY, optionally selecting the visible top of a stack."""
    origin, b, c = triangles.transpose(1,0,2)
    u,v = b-origin,c-origin
    d = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    height = []
    for xy in points:
        r = xy-origin[:,:2]
        with np.errstate(divide="ignore",invalid="ignore"):
            a = (r[:,0]*v[:,1]-r[:,1]*v[:,0])/d
            b_weight = (u[:,0]*r[:,1]-u[:,1]*r[:,0])/d
        inside = (np.abs(d)>1.e-10)&(a>=-1.e-8)&(b_weight>=-1.e-8)&(a+b_weight<=1.+1.e-8)
        z = origin[inside,2]+a[inside]*u[inside,2]+b_weight[inside]*v[inside,2]
        if not len(z) or (not topmost and np.ptp(z)>1.e-4):
            if strict:
                raise ValueError("Source track leaves the rest surface or has ambiguous cloth layers")
            height.append(np.nan)
        else:
            height.append(z.max() if topmost else z.mean())
    return np.asarray(height)


def source_surface_review(trajectory, faces, observations):
    """Compare independently measured surface points to the uppermost simulated ply."""
    rows = []
    for observation in observations:
        frame = observation['frame']
        reference = np.asarray(observation['world_xyz_m'], dtype=float)
        coverage_limit = float(observation['min_covered_fraction'])
        height_limit = float(observation['max_median_absolute_error_m'])
        if (type(frame) is not int or frame < 0 or reference.ndim != 2 or reference.shape[1] != 3
                or not np.isfinite(reference).all() or len(np.unique(reference[:, :2], axis=0)) < 3
                or not 0. < coverage_limit <= 1. or not np.isfinite(height_limit) or height_limit < 0.):
            raise ValueError('A source surface review needs a valid frame, measured XYZ points and finite limits')
        row = {'frame': frame, 'samples': len(reference), 'passed': None}
        if frame < len(trajectory):
            heights = surface_height(reference[:, :2], trajectory[frame][faces], strict=False, topmost=True)
            paired = np.isfinite(heights)
            covered = float(paired.mean())
            errors = heights[paired] - reference[paired, 2]
            bias = float(np.median(errors)) if len(errors) else None
            error = float(np.median(np.abs(errors))) if len(errors) else None
            row.update(covered_fraction=covered, paired_samples=int(paired.sum()), median_signed_error_m=bias,
                       median_absolute_error_m=error,
                       passed=covered >= coverage_limit and error is not None and error <= height_limit)
        rows.append(row)
    return rows


def rebuild(base, observations, *, evidence_sha256, radius_m=.030, clearance_m=0.):
    """Adjust only local height; preserve material IDs, outline, RGB and tessellation."""
    if not .012 <= radius_m <= .06 or not 0 <= clearance_m <= .008:
        raise ValueError("Invalid cloth reconstruction radius or clearance")
    rest = np.asarray(base["xyz_m"], dtype=float)
    tracks = [row for row in observations["points"]
              if row.get("reprojection_error_px",row.get("median_raw_wrist_reprojection_px",np.inf)) <= 4.]
    xyz = np.asarray([row["point_world_m"] for row in tracks], dtype=float)
    if len(xyz)<6 or xyz.shape!=(len(tracks),3) or not np.isfinite(xyz).all():
        raise ValueError("Need at least six finite source tracks with reviewed reprojection")
    # Heights are from the observed material surface. The cloth compiler adds
    # numerical particle clearance separately.
    height = xyz[:,2]-clearance_m
    base_at = surface_height(xyz[:,:2],rest[np.asarray(base["faces"],dtype=int)])
    residual = np.clip(height-base_at,-.015,.015)
    support_z = base["support"]["center_m"][2]+base["support"]["half_size_m"][2]

    def correction(query, keep):
        distance = np.linalg.norm(query[:,None,:]-xyz[None,keep,:2],axis=-1)/radius_m
        weight = np.maximum(0.,1.-distance**2)**4
        # Decay to the existing surface at the edge of measured coverage.
        return (weight @ residual[keep])/np.maximum(.65,weight.sum(axis=1)) * weight.max(axis=1)

    all_tracks = np.arange(len(xyz))
    heldout = np.array([correction(xyz[i:i+1,:2],all_tracks[all_tracks!=i])[0] for i in all_tracks])
    reconstructed = rest.copy()
    adjusted = correction(rest[:,:2],all_tracks)
    affected = adjusted!=0
    reconstructed[affected,2] = np.maximum(rest[affected,2]+adjusted[affected],support_z)
    return base | {"xyz_m":reconstructed.tolist(),"source_hem_reconstruction":{
        "evidence_sha256":evidence_sha256,"tracks":len(xyz),"radius_m":radius_m,
        "clearance_m":clearance_m,"affected_vertices":int(affected.sum()),
        "max_height_delta_m":float(np.abs(reconstructed[:,2]-rest[:,2]).max()),
        "old_track_rmse_mm":float(np.sqrt(np.mean((base_at-height)**2))*1000),
        "leave_one_track_out_rmse_mm":float(np.sqrt(np.mean((base_at+heldout-height)**2))*1000),
        "scope":"one visible surface; no unobserved layers inferred",
    }}


def height_review(trajectory, faces, world_points, frames):
    """Sample the cloth in source XY and report its signed height residual."""
    reference=np.asarray(world_points,dtype=float)
    if reference.ndim!=2 or reference.shape[1]!=3 or not np.isfinite(reference).all():
        raise ValueError("The source height review requires finite N x 3 landmarks")
    result=[]
    for frame in frames:
        if not 0<=frame<len(trajectory):
            continue
        z=surface_height(reference[:,:2],trajectory[frame][faces],strict=False)
        delta=1000*(z-reference[:,2])
        finite=np.isfinite(delta)
        result.append({"frame":frame,"sampled_landmarks":int(finite.sum()),"source_landmarks":len(reference),
                       "median_sim_minus_source_height_mm":float(np.median(delta[finite])) if finite.any() else None})
    return result


def rescale_rest_outline(rest, grasp_xyz, axis_xy, factor):
    """Resize one in-plane axis while keeping the source grasp landmark fixed."""
    xyz=np.asarray(rest,dtype=float)
    grasp=np.asarray(grasp_xyz,dtype=float)
    axis=np.asarray(axis_xy,dtype=float)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or grasp.shape!=(3,) or axis.shape!=(2,)
            or not np.isfinite(xyz).all() or not np.isfinite(grasp).all() or not np.isfinite(axis).all()
            or np.linalg.norm(axis)<1.e-9 or not .80<=factor<=1.12):
        raise ValueError("Invalid in-plane cloth dimension correction")
    axis=axis/np.linalg.norm(axis)
    result=xyz.copy()
    distance=(xyz[:,:2]-grasp[:2])@axis
    result[:,:2]+=((factor-1.)*distance)[:,None]*axis
    return result


def fit_layered_footprint(record, *, chart, measured_bounds_m, corrected_axes=(True, True),
                          correction_fraction=.8, protected_distance_m=.024, transition_m=.104):
    """Fit a connected layered cloth to measured XY extents while preserving the first pinch."""
    from scipy.spatial import cKDTree

    chart = np.asarray(chart, dtype=float)
    bounds = np.asarray(measured_bounds_m, dtype=float)
    options = np.asarray(corrected_axes)
    if (chart.shape != (2, 2) or not np.allclose(chart.T @ chart, np.eye(2), atol=1.e-4)
            or bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1])
            or options.shape != (2,) or options.dtype != bool or not options.any()
            or not 0. < correction_fraction <= 1. or protected_distance_m < 0. or transition_m <= 0.
            or not np.isfinite([protected_distance_m, transition_m]).all()):
        raise ValueError('Layered footprint fitting needs a metric chart, measured bounds and a finite grasp taper')
    initial = np.asarray(record['initial_xyz'], dtype=float)
    rest = np.asarray(record['rest_xyz'], dtype=float)
    n = record['initial_layer_reconstruction']['upper_vertex_count']
    grasp = record['first_grasp_target']
    first = np.unique(grasp['boundary_segments'])
    anchor = np.asarray(grasp['target_xyz_m'], dtype=float)[:2] @ chart
    if (initial.shape != (2*n, 3) or rest.shape != initial.shape
            or not np.isfinite(initial).all() or not np.isfinite(rest).all()
            or not np.isfinite(anchor).all() or len(first) < 2 or np.any((first < 0) | (first >= n))):
        raise ValueError('Layered footprint fitting needs paired meshes and a valid first-grasp edge')
    initial_chart = initial[:,:2] @ chart
    old = np.stack((initial_chart[:n].min(0),initial_chart[:n].max(0)))
    # Stereo can miss a sliver of the hem. Only remove the supported part of any excess.
    distances = old - anchor
    usable = np.stack((distances[0] < -1.e-8,distances[1] > 1.e-8))
    ratios = np.divide(bounds-anchor,distances,out=np.ones_like(distances),where=usable)
    scale = np.clip(ratios,.69,1.)
    scale[:,~options] = 1.
    protected = np.r_[first,first+n]
    distance,_ = cKDTree(initial[protected,:2]).query(initial[:,:2])
    blend = np.clip((distance-protected_distance_m)/transition_m,0.,1.)
    displacement_basis = initial_chart - anchor
    gain = np.where(displacement_basis < 0.,scale[0],scale[1])
    displacement = ((displacement_basis * (gain-1.)) @ chart.T) * (
        correction_fraction * blend**2 * (3.-2.*blend))[:,None]
    # The hidden ply is unfolded in rest coordinates. Its displacement must follow
    # its existing material axes instead of compressing both sides of the seam together.
    unfolded_transform = np.linalg.lstsq(np.c_[initial[n:,:2],np.ones(n)],rest[n:,:2],rcond=None)[0][:2]
    rest[:n,:2] += displacement[:n]
    rest[n:,:2] += displacement[n:] @ unfolded_transform
    initial[:,:2] += displacement
    triangles = rest[np.asarray(record['faces'])]
    signed = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,2]
    if (signed <= 1.e-10).any():
        raise ValueError('Layered footprint fitting would invert or collapse rest triangles')
    updated = initial[:n,:2] @ chart
    return record | {'initial_xyz':initial.tolist(),'rest_xyz':rest.tolist(),'stereo_footprint_fit':{
        'corrected_axes':options.tolist(),'correction_fraction':correction_fraction,'protected_vertex_count':len(protected),
        'measured_bounds_m':bounds.tolist(),'original_bounds_m':old.tolist(),
        'after_bounds_m':[updated.min(0).tolist(),updated.max(0).tolist()],'proposed_side_scales':scale.tolist(),
        'max_in_plane_displacement_m':float(np.linalg.norm(displacement,axis=1).max()),
    }}


def folded_layer_candidate(record, *, seam_inward_xy, seam_band_m, layer_gap_m, evidence,
                           folded_grasp_edge=False, lower_depth_factor=1., lower_depth_start_fraction=0.):
    """Unfold the hidden layer across an observed-side hypothesis; keep one connected sheet."""
    from collections import Counter, defaultdict

    top=np.asarray(record['initial_xyz'],dtype=float)
    faces=np.asarray(record['faces'],dtype=int)
    inward=np.asarray(seam_inward_xy,dtype=float)
    if (inward.shape!=(2,) or not np.isfinite(inward).all() or np.linalg.norm(inward)<1.e-9
            or not .003<=layer_gap_m<=.012 or not .005<=seam_band_m<=.045 or not evidence
            or type(folded_grasp_edge) is not bool or not .70<=lower_depth_factor<=1.
            or not 0.<=lower_depth_start_fraction<=.8):
        raise ValueError('A two-layer hypothesis needs a reviewed fold side, gap, and source evidence')
    inward=inward/np.linalg.norm(inward)
    tangent=np.array([-inward[1],inward[0]])
    u=top[:,:2]@inward
    s=top[:,:2]@tangent
    directed=[(int(a),int(b)) for face in faces for a,b in zip(face,np.roll(face,-1))]
    counts=Counter(tuple(sorted(edge)) for edge in directed)
    boundary=[edge for edge in directed if counts[tuple(sorted(edge))]==1]
    band=u.min()+seam_band_m
    target=record.get('first_grasp_target',{})
    free_edges=set() if folded_grasp_edge else {tuple(sorted(e)) for e in target.get('boundary_segments',[])}
    options=[(a,b) for a,b in boundary if max(u[a],u[b])<=band and tuple(sorted((a,b))) not in free_edges]
    incident=defaultdict(list)
    for a,b in options:
        incident[a].append(b)
        incident[b].append(a)
    chains=[]
    for start in sorted(k for k,v in incident.items() if len(v)==1):
        chain=[start]
        while len(chain)<=len(incident):
            next_=[i for i in incident[chain[-1]] if len(chain)<2 or i!=chain[-2]]
            if len(next_)!=1 or next_[0] in chain:
                break
            chain.append(next_[0])
        delta=np.diff(s[chain])
        for polarity in (1,-1):
            steps=np.flatnonzero(polarity*delta>1.e-5)
            for run in np.split(steps,np.flatnonzero(np.diff(steps)>1)+1):
                if len(run)<2:
                    continue
                monotone=chain[run[0]:run[-1]+2]
                chains.append(monotone if polarity>0 else monotone[::-1])
    if not chains:
        raise ValueError('No continuous fold seam found along the reviewed side')
    seam=max(chains,key=lambda chain:s[chain[-1]]-s[chain[0]])
    seam_span_fraction=(s[seam[-1]]-s[seam[0]])/np.ptp(s)
    if seam_span_fraction<.35:
        raise ValueError('The proposed seam covers too little of the visible folded edge')
    seam_u=np.interp(s,s[seam],u[seam])
    n=len(top)
    conn=[]
    forward=set(options)
    for x,y in zip(seam,seam[1:]):
        a,b=(x,y) if (x,y) in forward else (y,x)
        conn.extend(([b,a,n+a],[b,n+a,n+b]))
    folded_top=top.copy()
    lower=top.copy()
    depth=u-seam_u
    adjustment=(lower_depth_factor-1.)*depth
    if lower_depth_start_fraction:
        start=lower_depth_start_fraction*depth.max()
        fraction=((depth-start)/(depth.max()-start)).clip(0.,1.)
        adjustment=(lower_depth_factor-1.)*depth.max()*fraction**2*(3.-2.*fraction)
    lower[:,:2]+=adjustment[:,None]*inward
    lower[:,2]=record['support_bounds'][1][2]+record['parameters']['particle_radius_m']
    folded_top[:,2]=np.maximum(top[:,2],lower[:,2]+layer_gap_m)
    rest=np.vstack((top,top.copy()))
    rest[:,2]=0.
    rest[n:,:2]+=(-2.*depth-adjustment-layer_gap_m)[:,None]*inward
    triangles=np.vstack((faces,faces[:,[0,2,1]]+n,conn))
    tri=rest[triangles]
    edge_a,edge_b=tri[:,1,:2]-tri[:,0,:2],tri[:,2,:2]-tri[:,0,:2]
    if np.any(edge_a[:,0]*edge_b[:,1]-edge_a[:,1]*edge_b[:,0]<=1.e-10):
        raise ValueError('The fold-side hypothesis would invert material triangles')
    appearance={}
    if 'vertex_rgb' in record:
        colors=np.asarray(record['vertex_rgb'],dtype=float)
        if colors.shape!=(n,3) or not np.isfinite(colors).all():
            raise ValueError('Layered cloth needs one valid display color per source vertex')
        appearance['vertex_rgb']=np.tile(colors,(2,1)).tolist()
    if record.get('render_material'):
        uv_reference=np.asarray(record.get('render_uv_reference_xyz',top),dtype=float)
        if uv_reference.shape!=top.shape or not np.isfinite(uv_reference).all():
            raise ValueError('Layered cloth needs UV reference coordinates for its source vertices')
        appearance['render_uv_reference_xyz']=np.tile(uv_reference,(2,1)).tolist()
    return record | {'rest_xyz':rest.tolist(),'initial_xyz':np.vstack((folded_top,lower)).tolist(),
                     'faces':triangles.tolist(),**appearance,'initial_layer_reconstruction':{
                         'visible_layers':2,'diagnostic_hypothesis':True,'source_evidence':evidence,
                         'estimated_seam':seam,'layer_gap_m':layer_gap_m,
                         'seam_span_fraction':float(seam_span_fraction),
                         'upper_vertex_count':n,'folded_grasp_edge_hypothesis':folded_grasp_edge,
                         'lower_depth_factor':lower_depth_factor,
                         'lower_depth_start_fraction':lower_depth_start_fraction,
                         'geometry':'connected mirrored lower layer and finite hinge bridge'}}


def local_hem_layer_gap(record, *, extra_gap_m, edge_band_m, reach_m, base_gap_m,
                        lower_loft_m=0., hem_bend_scale=1., support_shell_m=0.):
    """Represent source-visible stitched-hem loft where the upper hem rests on the lower layer."""
    from .cloth_reconstruction import hem_band_weight

    layers=record.get('initial_layer_reconstruction')
    target=record.get('first_grasp_target')
    if (not layers or not target or not 0.<extra_gap_m<=.012 or not .01<=edge_band_m<=.04
            or not .025<=reach_m<=.075 or not 0.<base_gap_m<=.008
            or not 0.<=lower_loft_m<=.014 or not 1.<=hem_bend_scale<=5. or not 0.<=support_shell_m<=.016):
        raise ValueError('A local loft hypothesis requires a layered asset and an annotated free grasp edge')
    points=np.asarray(record['initial_xyz'],dtype=float)
    faces=np.asarray(record['faces'],dtype=int)
    n=layers['upper_vertex_count']
    if len(points)!=2*n:
        raise ValueError('Missing paired upper and lower material layers')
    upper,lower=points[:n],points[n:]
    top_faces=faces[(faces<n).all(1)]
    band=hem_band_weight(upper,top_faces,target['boundary_segments'],edge_band_m)
    delta=upper[:,:2]-target['target_xyz_m'][:2]
    radial=np.maximum(0.,1.-(delta**2).sum(1)/(reach_m**2))**2
    profile=band*radial
    if profile.max()<.1:
        raise ValueError('The annotated grasp edge is not resolved by the local loft hypothesis')
    profile/=profile.max()
    extra=extra_gap_m*profile
    active=extra>0.
    shifted=np.any(upper[:,:2]!=lower[:,:2],axis=1)
    lower_profile=profile.copy()
    if shifted.any():
        # Support under a hem depends on overlap in the folded pose. Paired material
        # IDs can be centimeters apart when the hidden layer has a different extent.
        upper_profile=np.column_stack((upper[:,:2],profile))
        heights=surface_height(lower[shifted,:2],upper_profile[top_faces],strict=False)
        lower_profile[shifted]=np.clip(np.nan_to_num(heights),0.,1.)
    shell=support_shell_m*lower_profile
    lower[:,2]+=max(lower_loft_m,support_shell_m)*lower_profile
    supported_height=lower[:,2].copy()
    if shifted.any():
        lower_faces=faces[(faces>=n).all(1)]-n
        review=shifted & active
        supported_height[review]=surface_height(upper[review,:2],lower[lower_faces],strict=False)
        active &= np.isfinite(supported_height)
    upper[active,2]=np.maximum(upper[active,2],supported_height[active]+base_gap_m+extra[active])
    return record | {'initial_xyz':points.tolist(),
                     'hem_layer_gap_m':np.r_[extra,np.zeros(n)].tolist(),
                     'support_hem_shell_m':np.r_[np.zeros(n),shell].tolist(),
                     'local_hem_layer_gap':{'upper_vertex_count':n,'peak_extra_gap_m':extra_gap_m,
                         'base_gap_m':base_gap_m,'edge_band_m':edge_band_m,'reach_m':reach_m,
                         'lower_loft_m':lower_loft_m,'hem_bend_scale':hem_bend_scale,
                         'support_shell_m':support_shell_m,
                         'affected_upper_vertices':int(active.sum()),
                         'scope':'additional cross-layer clearance at the annotated upper free edge'}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit",type=Path)
    cli.add_argument("tracks",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--clearance-m",type=float,default=0.)
    args = cli.parse_args()
    result = rebuild(read_json(args.fit),read_json(args.tracks),
                     evidence_sha256=hashlib.sha256(args.tracks.read_bytes()).hexdigest(),
                     clearance_m=args.clearance_m)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output,result)


if __name__ == "__main__":
    main()
