"""Reconstruct a flat cloth specimen from calibrated RGB masks and its visible support."""
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest, write_json
from .pipeline import read
from .sam_embodiedgen import file_digest


def camera(optics, row):
    return np.asarray(optics["K"]), row[:3], Rotation.from_euler("xyz",row[3:]).as_matrix()


def source_camera(optics, trajectory, frame, image_shape):
    """Use the frozen, reviewed camera pose and scale its intrinsics to the source pixels."""
    pose = optics.get("source_pose_xyz_rpy")
    if pose is None:
        pose = trajectory[f'observation/camera_extrinsics/{optics["serial"]}_left'][frame]
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("The source camera pose must contain six finite coordinates")
    if size := optics.get("image_size"):
        width, height = size
        if width <= 0 or height <= 0:
            raise ValueError("The source camera needs a positive calibration image size")
        scale = np.diag([image_shape[1] / width, image_shape[0] / height, 1.0])
        optics = optics | {"K": scale @ np.asarray(optics["K"], dtype=float)}
    return camera(optics, pose)


def fit_reset_translation(root, record, points, calibration, source, pinch):
    """Search rigid translations against reviewed reset masks, preserving material lengths and pinch reach."""
    from .droid import contact_camera_matrices

    manifest = root/"source-reset-masks.json"
    if not manifest.is_file():
        return None
    inputs = read(manifest)
    if inputs.get("trajectory_sha256") != source["trajectory_sha256"] or inputs.get("asset") != record["name"]:
        return None
    dims = (source["height"],source["width"])
    cameras = contact_camera_matrices(calibration,source,0)
    observations = []
    for view,item in inputs["masks"].items():
        if view not in cameras:
            continue
        path = root/item["file"]
        if file_digest(path) != item["sha256"]:
            raise ValueError("Source reset mask differs from the reviewed annotation")
        mask = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != dims or not mask.any():
            raise ValueError("Reset mask must cover the object in the recorded frame")
        k,cam = cameras[view]
        observations.append((view,k,cam,mask>0))
    if len(observations) < 2:
        return None
    faces = np.asarray(record["faces"])
    edges,count = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    boundary = np.unique(edges[count==1])
    def ious(offset):
        scores = {}
        for view,k,cam,mask in observations:
            uv = (points[0]+offset-cam[:3,3]) @ cam[:3,:3] @ k.T
            if np.any(uv[:,2] <= 0):
                return {}
            pixel = np.rint(uv[:,:2]/uv[:,2,None]).astype(np.int32)
            render = np.zeros(dims,dtype=np.uint8)
            for tri in pixel[faces]:
                cv2.fillConvexPoly(render,tri,1)
            scores[view] = float(np.sum(mask & (render>0))/np.sum(mask | (render>0)))
        return scores
    baseline = ious(np.zeros(3))
    if not baseline:
        return None
    best_gain = 0.
    best = None
    for x in np.arange(-.03,.031,.005):
        for y in np.arange(-.03,.031,.005):
            offset = np.array([x,y,0.])
            if pinch and boundary.size:
                near = points[pinch["source_frame"],boundary]+offset-pinch["source_xyz_m"]
                if np.linalg.norm(near,axis=1).min() > pinch["tolerance_m"]:
                    continue
            scores = ious(offset)
            if not scores:
                continue
            gain = min(scores[v]-baseline[v] for v in baseline)
            if gain > best_gain:
                best_gain = gain
                best = {"delta_m":offset.tolist(),"source_iou":baseline,"candidate_iou":scores}
    if best_gain >= .01:
        return best
    return {"source_iou":baseline,"delta_m":None,"reason":"no_translation_improved_all_reviewed_views"}


def lift(uv, cam, z):
    k,p,r = cam
    ray = np.c_[uv,np.ones(len(uv))] @ np.linalg.inv(k).T @ r.T
    distance = (z-p[2])/ray[:,2]
    if (distance<=0).any():
        raise ValueError("Cloth is outside the forward camera rays")
    return p+ray*distance[:,None]


def project(xyz, cam):
    k,p,r = cam
    uv = (xyz-p) @ r @ k.T
    if (uv[:,2]<=0).any():
        raise ValueError("Cloth is behind a checked camera")
    return uv[:,:2]/uv[:,2,None]


def reprojection_mask(mask, source, target, height, shape):
    k,p,r = source
    target_k,target_p,target_r = target
    h = target_k @ target_r.T @ (r+np.outer((p-target_p)/(height-p[2]),r[2])) @ np.linalg.inv(k)
    return cv2.warpPerspective(mask,h,shape[::-1],flags=cv2.INTER_NEAREST)>0


def roi_iou(estimated, observed, roi):
    x0,y0,x1,y1 = roi
    a = estimated[y0:y1,x0:x1]>0
    b = observed[y0:y1,x0:x1]>0
    return float((a & b).sum()/max(1,(a | b).sum()))


def outline_agreement(xyz, faces, observation, *, excess_material=None):
    """Compare a simulated mesh with one source outline at the original camera and frame."""
    width,height=observation['image_size']
    if not all(type(n) is int and 1<=n<=4096 for n in (width,height)):
        raise ValueError('Outline review needs the annotated image dimensions')
    polygon=np.asarray(observation['polygon_px'],dtype=float)
    if (polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all()
            or (polygon<0.).any() or (polygon>=[width,height]).any()):
        raise ValueError('Outline polygon must be in the annotated source image')
    view=camera(observation,np.asarray(observation['camera_xyz_rpy']))
    uv=project(np.asarray(xyz),view)
    if not np.isfinite(uv).all():
        raise ValueError('Simulated mesh does not project to a finite outline')
    # Retain clipping by OpenCV for offscreen triangles without risking integer wrap.
    pixels=np.rint(np.clip(uv,-1.e6,1.e6)).astype(np.int32)
    actual=np.zeros((height,width),dtype=np.uint8)
    predicted=np.zeros_like(actual)
    cv2.fillPoly(actual,[np.rint(polygon).astype(np.int32)],1)
    for triangle in np.asarray(faces):
        cv2.fillConvexPoly(predicted,pixels[triangle],1)
    src_area=int(actual.sum())
    sim_area=int(predicted.sum())
    if not src_area:
        raise ValueError('Outline review needs visible source area')
    report={'silhouette_iou':float((actual&predicted).sum()/(actual|predicted).sum()),
            'simulated_to_source_area':sim_area/src_area,
            'centroid_error_px':float(np.linalg.norm(np.argwhere(actual).mean(0)-np.argwhere(predicted).mean(0)))
            if sim_area else None}
    if excess_material is not None:
        depth=((xyz-view[1])@view[2])[:,2]
        report['excess_material']=projected_excess_material(xyz,faces,uv,depth,actual,**excess_material)
    return report


def projected_excess_material(xyz, faces, uv, depth, source, *, before, layer_split,
                              support_height_m, lift_height_m, border_margin_px):
    """Attribute visible cloth outside a source contour to the frontmost material."""
    if (np.shape(before)!=np.shape(xyz) or not np.isfinite(before).all()
            or not np.isfinite([support_height_m,lift_height_m]).all() or not 0.<lift_height_m<=.20
            or type(border_margin_px) is not int or not 0<=border_margin_px<=20
            or layer_split is not None and (type(layer_split) is not int or not 0<layer_split<len(xyz))):
        raise ValueError('Projected cloth material review needs a valid reference, layer split and height threshold')
    if border_margin_px:
        side=2*border_margin_px+1
        source=cv2.dilate(source,np.ones((side,side),dtype=np.uint8))
    height,width=source.shape
    owners=np.full(source.shape,-1,dtype=np.int32)
    inverse_depth=np.zeros(source.shape)
    for index,triangle in enumerate(uv[faces]):
        low=np.ceil(triangle.min(0)).clip([0,0],[width,height]).astype(int)
        high=np.floor(triangle.max(0)).clip([-1,-1],[width-1,height-1]).astype(int)
        if (low>high).any():
            continue
        side_a,side_b=triangle[1:]-triangle[0]
        det=side_a[0]*side_b[1]-side_a[1]*side_b[0]
        if abs(det)<1.e-9:
            continue
        rows=slice(low[1],high[1]+1)
        columns=slice(low[0],high[0]+1)
        dy,dx=np.ogrid[rows,columns]
        dx,dy=dx-triangle[0,0],dy-triangle[0,1]
        u=(dx*side_b[1]-dy*side_b[0])/det
        v=(side_a[0]*dy-side_a[1]*dx)/det
        w=1.-u-v
        z0,z1,z2=depth[faces[index]]
        inverse=w/z0+u/z1+v/z2
        nearest=inverse_depth[rows,columns]
        hit=(u>=0.) & (v>=0.) & (w>=0.) & (source[rows,columns]==0) & (inverse>nearest)
        nearest[hit]=inverse[hit]
        owners[rows,columns][hit]=index
    exposed=owners[owners>=0]
    result={'pixels_outside_source_outline':len(exposed),'border_margin_px':border_margin_px}
    if not len(exposed):
        return result
    # Use each selected face center for transport and height, independent of camera occlusion.
    triangles=faces[exposed]
    current=xyz[triangles].mean(1)
    reference=before[triangles].mean(1)
    height=current[:,2]-support_height_m
    result.update(lifted_fraction=float((height>lift_height_m).mean()),
                  median_height_above_support_m=float(np.median(height)),
                  median_horizontal_movement_m=float(np.median(np.linalg.norm(current[:,:2]-reference[:,:2],axis=1))),
                  reference_center_world_m=reference.mean(0).tolist())
    if layer_split is not None:
        upper=(triangles<layer_split).all(1)
        lower=(triangles>=layer_split).all(1)
        result['fraction_by_initial_layer']={'upper':float(upper.mean()),'lower':float(lower.mean()),
                                             'connector':float((~(upper|lower)).mean())}
    return result


def planar_motion_projection(source_motion, simulated_motion, *, min_source_motion_m=.003):
    """Project matched simulated XY motion onto the measured median source direction."""
    direction = np.median(source_motion[:, :2], axis=0)
    length = np.linalg.norm(direction)
    if length < min_source_motion_m:
        return None
    return float(np.median(simulated_motion[:, :2] @ (direction / length)))


def material_image_transport(before, after, faces, observation):
    """Follow visible material under paired source pixels or calibrated world points."""
    view_before=camera(observation['start_camera'],np.asarray(observation['start_camera']['camera_xyz_rpy']))
    view_after=camera(observation['end_camera'],np.asarray(observation['end_camera']['camera_xyz_rpy']))
    metric='source_start_world_m' in observation or 'source_end_world_m' in observation
    if metric:
        from_world=np.asarray(observation.get('source_start_world_m'),dtype=float)
        to_world=np.asarray(observation.get('source_end_world_m'),dtype=float)
        start_tolerance=observation.get('max_start_correspondence_m')
        if (from_world.shape!=to_world.shape or from_world.ndim!=2 or from_world.shape[1]!=3
                or not np.isfinite([from_world,to_world]).all() or type(start_tolerance) not in (int,float)
                or not 0.<start_tolerance<float('inf')):
            raise ValueError('World material transport needs paired finite points and a correspondence tolerance')
        start=project(from_world,view_before)
        end=project(to_world,view_after)
    else:
        start=np.asarray(observation['source_start_px'],dtype=float)
        end=np.asarray(observation['source_end_px'],dtype=float)
    if (start.shape!=end.shape or start.ndim!=2 or start.shape[1]!=2
            or not 1<=len(start)<=512 or not np.isfinite([start,end]).all()):
        raise ValueError('Material transport needs paired, finite source image points')
    triangles=project(before,view_before)[faces]
    depth=((before-view_before[1])@view_before[2])[faces,2]
    origin=triangles[:,0]
    side_a=triangles[:,1]-origin
    side_b=triangles[:,2]-origin
    cross=side_a[:,0]*side_b[:,1]-side_a[:,1]*side_b[:,0]
    inverse=np.divide(1.,cross,out=np.zeros_like(cross),where=np.abs(cross)>1.e-9)
    source_delta=[]
    sim_delta=[]
    source_world_delta=[]
    sim_world_delta=[]
    for index,(a,b) in enumerate(zip(start,end,strict=True)):
        offset=a-origin
        u=(offset[:,0]*side_b[:,1]-offset[:,1]*side_b[:,0])*inverse
        v=(side_a[:,0]*offset[:,1]-side_a[:,1]*offset[:,0])*inverse
        hits=np.flatnonzero((inverse!=0.) & (u>=0.) & (v>=0.) & (u+v<=1.))
        if not len(hits):
            continue
        # Screen barycentric coordinates need perspective correction before following the cloth.
        weights=np.column_stack((1.-u[hits]-v[hits],u[hits],v[hits]))/depth[hits]
        totals=weights.sum(axis=1)
        front=int(totals.argmax())
        barycentric=weights[front]/totals[front]
        ids=faces[hits[front]]
        xyz=barycentric @ after[ids]
        if metric:
            initial=barycentric @ before[ids]
            if np.linalg.norm(initial-from_world[index])>start_tolerance:
                continue
            source_world_delta.append(to_world[index]-from_world[index])
            sim_world_delta.append(xyz-initial)
        source_delta.append(b-a)
        sim_delta.append(project(xyz[None,:],view_after)[0]-a)
    report={'matched_tracks':len(sim_delta),'source_tracks':len(start)}
    if metric:
        actual=np.asarray(source_world_delta)
        modeled=np.asarray(sim_world_delta)
        report['median_motion_error_m']=float(np.median(np.linalg.norm(actual-modeled,axis=1))) if sim_delta else None
        report['source_delta_m']=np.median(actual,axis=0).tolist() if sim_delta else None
        report['sim_delta_m']=np.median(modeled,axis=0).tolist() if sim_delta else None
        report['sim_planar_projection_on_source_direction_m'] = (
            planar_motion_projection(actual, modeled) if sim_delta else None
        )
    if not sim_delta:
        return report | {'median_motion_error_px':None,'source_delta_px':None,'sim_delta_px':None}
    source=np.asarray(source_delta)
    simulated=np.asarray(sim_delta)
    return report | {'median_motion_error_px':float(np.median(np.linalg.norm(source-simulated,axis=1))),
                     'source_delta_px':np.median(source,axis=0).tolist(),
                     'sim_delta_px':np.median(simulated,axis=0).tolist()}


def cloth_mesh(mask, cam, height, spacing):
    contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours or not np.isfinite(spacing) or spacing<=0.:
        raise ValueError("Cloth mesh needs a source contour and positive metric spacing")
    contour = max(contours,key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area<16. or cv2.contourArea(contour)/hull_area<.85:
        raise ValueError("Flat cloth mode requires a clearly visible, nearly convex outer boundary")
    boundary = lift(cv2.approxPolyDP(hull,1.35,True)[:,0,:],cam,height)[:,:2]
    perimeter = []
    for a,b in zip(boundary,np.roll(boundary,-1,axis=0)):
        count = max(1,round(np.linalg.norm(b-a)/spacing))
        perimeter.append(a+np.arange(count)[:,None]*(b-a)/count)
    outline = np.concatenate(perimeter)
    lo,hi = boundary.min(0),boundary.max(0)
    uu,vv = np.meshgrid(np.arange(lo[0],hi[0],spacing),np.arange(lo[1],hi[1],spacing))
    grid = np.c_[uu.ravel()+np.broadcast_to(np.arange(len(vv))[:,None]%2,uu.shape).ravel()*spacing*.5,
                 vv.ravel()]
    polygon = boundary.astype("float32")
    internal = np.array([cv2.pointPolygonTest(polygon,tuple(pt),True)>.48*spacing for pt in grid])
    xy = np.vstack((outline,grid[internal]))
    faces = Delaunay(xy).simplices
    a,b,c = xy[faces].transpose((1,0,2))
    area = (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    faces = faces[area>1.e-10]
    if len(np.unique(faces))!=len(xy):
        raise ValueError("Resampled cloth has unused vertices")
    return np.column_stack((xy,np.full(len(xy),height))),faces


def fit_support(uv, cam, cloth_z, thickness):
    pts = lift(uv,cam,cloth_z)[:,:2]
    (x,y),(a,b),angle = cv2.minAreaRect(pts.astype("float32"))
    return {"center_m":[x,y,cloth_z-thickness/2],"half_size_m":[a/2,b/2,thickness/2],
            "yaw_deg":angle,"observed_corners_world_m":pts.tolist()}


def in_support(xyz, support, tolerance=0.):
    rot = Rotation.from_euler("z",support["yaw_deg"],degrees=True)
    local = rot.inv().apply(xyz-support["center_m"])
    return (np.abs(local[:,:2])<=np.asarray(support["half_size_m"][:2])+tolerance).all(1)


def apply_local_relief(xyz, profile):
    """Add a bounded crease to a source-fit sheet without moving the outline in XY."""
    center = np.asarray(profile["center_xy_m"],dtype=float)
    radii = np.asarray(profile["radii_xy_m"],dtype=float)
    height = float(profile["height_m"])
    if (center.shape!=(2,) or radii.shape!=(2,) or not np.isfinite(center).all() or
        not np.isfinite(radii).all() or (radii<=0).any() or
        not 0.<height<=.5*radii.min()):
        raise ValueError("Cloth relief needs a finite center, positive radii and bounded height")
    r2 = np.sum(((xyz[:,:2]-center)/radii)**2,axis=1)
    weight = np.maximum(0.,1.-r2)**3
    if np.count_nonzero(weight)>0 and weight.max()>.5:
        displaced = xyz.copy()
        displaced[:,2] += weight*height
        return displaced
    raise ValueError("Cloth relief center is not resolved on the source mesh")


def hem_band_weight(xyz, faces, hem, width):
    """Taper a band by rest-space distance to the annotated single-layer edge."""
    if not 0.<width<=.05:
        raise ValueError("Cloth hem band width must be positive and bounded")
    xyz,faces,segments=np.asarray(xyz),np.asarray(faces),np.asarray(hem)
    edges,count=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    boundary={tuple(edge) for edge in edges[count==1]}
    if (segments.ndim!=2 or segments.shape[1]!=2 or not len(segments) or
            not np.issubdtype(segments.dtype,np.integer) or
            any(tuple(sorted(edge)) not in boundary for edge in segments.tolist())):
        raise ValueError("Cloth hem thickness needs reviewed boundary segments of the particle mesh")
    a,b=xyz[segments].transpose(1,0,2)
    d=b-a
    length2=(d*d).sum(1)
    if np.any(length2<=1.e-12):
        raise ValueError("Degenerate cloth hem segment")
    distance2=np.full(len(xyz),np.inf)
    for start,direction,squared_length in zip(a,d,length2):
        rel=xyz-start
        along=np.clip((rel*direction).sum(1)/squared_length,0.,1.)
        distance2=np.minimum(distance2,((rel-along[:,None]*direction)**2).sum(1))
    return np.maximum(0.,1.-distance2/width**2)**2


def hem_particle_radii(xyz, faces, hem, radius, profile):
    """Give an authored seam a thicker collision envelope without duplicating the cloth."""
    width=float(profile["width_m"])
    extra=float(profile["added_radius_m"])
    if not 2*radius<=width<=.05 or not 0.<extra<=radius:
        raise ValueError("Cloth hem thickness and width must be bounded relative to the sheet")
    return radius+extra*hem_band_weight(xyz,faces,hem,width)


def fit_sparse_rest_relief(xyz, samples, support_z, bandwidth, max_height):
    """Fit visible folds locally, leaving the unsupported outline and UVs intact."""
    points=np.asarray(samples,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<6 or not np.isfinite(points).all()
            or not .008<=bandwidth<=.06 or not .01<=max_height<=.075):
        raise ValueError("Sparse cloth relief needs multiple finite source observations and bounded smoothing")
    xy=points[:,:2]
    distance2=((xyz[:,None,:2]-xy)**2).sum(2)
    weights=np.exp(-.5*distance2/bandwidth**2)
    height=np.clip(points[:,2]-support_z,0.,max_height)
    predicted=(weights@height)/np.maximum(weights.sum(1),1.e-10)
    coverage=np.maximum(0.,1.-distance2.min(1)/(2.5*bandwidth)**2)
    fitted=xyz.copy()
    covered=coverage>0.
    fitted[covered,2]=np.maximum(xyz[covered,2],support_z+predicted[covered]*coverage[covered]**2)
    return fitted


def reauthor_contact_hem(base, observation):
    """Refit a local cloth boundary around an independently reviewed source hem."""
    xyz = np.asarray(base["xyz_m"])
    faces = np.asarray(base["faces"])
    target = np.asarray(observation["target_xyz_m"],dtype=float)
    if target.shape!=(3,) or not np.isfinite(target).all():
        raise ValueError("Invalid source hem target")
    edges,count = np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    boundary = edges[count==1]
    a,b = xyz[boundary,:2].transpose(1,0,2)
    d = b-a
    t = np.clip(np.sum((target[:2]-a)*d,axis=1)/np.sum(d*d,axis=1),0.,1.)
    nearest = a+t[:,None]*d
    anchor = nearest[np.linalg.norm(nearest-target[:2],axis=1).argmin()]
    shift = target[:2]-anchor
    radius = float(observation["warp_radius_m"])
    height = target[2]-xyz[:,2].min()
    if not .04<radius<=.22 or np.linalg.norm(shift)>.45*radius or not 0<=height<=.035:
        raise ValueError("Cloth hem correction exceeds its bounded evidence")
    distance = np.linalg.norm(xyz[:,:2]-anchor,axis=1)/radius
    weights = np.maximum(0.,1-distance**2)**3
    altered = xyz.copy()
    altered[:,:2] += weights[:,None]*shift
    altered[:,2] += height*np.maximum(0.,1-(distance*radius/.060)**2)**3
    v = altered[faces]
    if np.any(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])[:,2]<=1.e-10):
        raise ValueError("Source hem correction would invert a cloth face")
    if in_support(altered,base["support"],.018).mean()<.98:
        raise ValueError("Source hem correction leaves the observed support")
    band = boundary[(np.linalg.norm(altered[boundary,:2]-target[:2],axis=-1)<=.080).all(1)]
    if not len(band):
        raise ValueError("Source left hem has no resolved boundary segments")
    return base | {"xyz_m":altered.tolist(),"contact_hem":{
            "target_xyz_m":target.tolist(),"boundary_segments":band.tolist(),
            "frame_window":observation["frame_window"],"source_review":observation,
            "max_rest_distance_m":.018,"max_world_distance_m":.040,
            "boundary_xy_shift_m":shift.tolist()}}


def refine_contact_hem(fit, radius_m=.062, max_edge_m=.008):
    """Locally split edges on both incident faces without changing the fitted surface."""
    xyz=np.asarray(fit["xyz_m"])
    rgb=np.asarray(fit["vertex_rgb"])
    hem=dict(fit["contact_hem"])
    center=np.asarray(hem["target_xyz_m"])
    faces=np.asarray(fit["faces"])
    edges=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    mid=xyz[edges].mean(1)
    use=(np.linalg.norm(mid[:,:2]-center[:2],axis=1)<=radius_m)&(
        np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)>max_edge_m)
    marked=edges[use]
    remeshed,segments=split_marked_edges(faces,hem["boundary_segments"],marked,len(xyz))
    hem["boundary_segments"]=segments
    return fit | {"xyz_m":np.vstack((xyz,mid[use])).tolist(),"faces":[list(map(int,face)) for face in remeshed],
                  "vertex_rgb":np.vstack((rgb,rgb[marked].mean(1))).tolist(),"contact_hem":hem,
                  "hem_refinement":{"radius_m":radius_m,"split_edges":len(marked)}}


def refine_layered_hem(rest, initial, faces, segments, width, max_edge):
    """Resolve a registered hem in the unfolded material frame and transport the reset."""
    rest,initial,faces=map(np.asarray,(rest,initial,faces))
    if rest.shape!=initial.shape or not .003<=max_edge<=.014 or not max_edge<=width<=.05:
        raise ValueError("Layered hem refinement needs paired surfaces and bounded patch dimensions")
    for _ in range(5):
        weights=hem_band_weight(rest,faces,segments,width)
        edges=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        lengths=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
        selected=edges[(weights[edges].max(axis=1)>0)&(lengths>max_edge)]
        if not len(selected):
            return rest,initial,faces,segments
        faces,segments=split_marked_edges(faces,segments,selected,len(rest))
        faces=np.asarray(faces,dtype=np.int32)
        rest=np.vstack((rest,rest[selected].mean(axis=1)))
        initial=np.vstack((initial,initial[selected].mean(axis=1)))
    raise ValueError("Layered hem failed to reach the requested edge spacing")


def split_marked_edges(faces, boundary_segments, marked, vertex_count):
    """Split both incident faces and carry labelled boundaries through the remesh."""
    mids={tuple(edge):i+vertex_count for i,edge in enumerate(marked)}
    def mid_id(a,b):
        return mids.get(tuple(sorted((a,b))))
    remeshed=[]
    for a,b,c in faces:
        m,n,o=mid_id(a,b),mid_id(b,c),mid_id(c,a)
        count=sum(k is not None for k in (m,n,o))
        if count==0:
            remeshed.append((a,b,c))
        elif count==3:
            remeshed.extend(((a,m,o),(m,b,n),(o,n,c),(m,n,o)))
        elif count==1:
            if n is not None:
                a,b,c,m=b,c,a,n
            elif o is not None:
                a,b,c,m=c,a,b,o
            remeshed.extend(((a,m,c),(m,b,c)))
        else:
            if m is None:
                a,b,c,m,n=b,c,a,n,o
            elif n is None:
                a,b,c,m,n=c,a,b,o,m
            remeshed.extend(((m,b,n),(a,m,c),(m,n,c)))
    segments=[]
    for a,b in boundary_segments:
        m=mid_id(a,b)
        segments.extend([(a,b)] if m is None else [(a,m),(m,b)])
    return [list(map(int,face)) for face in remeshed], [list(map(int,edge)) for edge in segments]


def fit(folder, observations, scene_root, acquisition):
    obs = read(observations)
    raw = acquisition/"raw-calibration/trajectory.h5"
    calibrated = read(scene_root/"hardware-cameras.json")
    if file_digest(raw)!=calibrated["raw_sources"]["trajectory.h5"]["sha256"]:
        raise ValueError("Cloth fit requires the original calibrated episode")
    prompts = read(folder/"mask-prompts.json")
    records = {}
    with h5py.File(raw) as trajectory:
        for name in [obs["anchor"],*obs["views"]]:
            rec = read(folder/"masks"/(name+".json"))
            if rec["status"]!="segmented" or any(rec.get(k)!=v for k,v in prompts[name].items()):
                raise ValueError("Source mask does not match its frozen frame and crop")
            if (file_digest(folder/rec["image"])!=rec["frame_sha256"] or
                file_digest(folder/"masks"/(name+".png"))!=rec["rgba_sha256"]):
                raise ValueError("Source mask no longer matches its receipt")
            optics = calibrated["cameras"][rec["view"]]
            if not calibrated["checks"][rec["view"]]["selected"]:
                raise ValueError("A source camera failed its calibration holdout")
            mask = cv2.imread(str(folder/"masks"/(name+"-source-mask.png")),cv2.IMREAD_GRAYSCALE)
            image = cv2.imread(str(folder/rec["image"]))
            rgba = cv2.imread(str(folder/"masks"/(name+".png")),cv2.IMREAD_UNCHANGED)
            if mask is None or image is None or rgba is None or mask.shape!=image.shape[:2]:
                raise ValueError("Source image, mask and reviewed crop must all be readable and aligned")
            x,y,w,h = rec["crop_xywh"]
            expected = np.zeros_like(mask)
            sx0,sy0,sx1,sy1 = max(0,x),max(0,y),min(mask.shape[1],x+w),min(mask.shape[0],y+h)
            expected[sy0:sy1,sx0:sx1] = rgba[sy0-y:sy1-y,sx0-x:sx1-x,3]
            if not np.array_equal(expected,mask):
                raise ValueError("Full frame mask differs from the reviewed SAM crop")
            records[name] = source_camera(optics,trajectory,rec["frame"],mask.shape),mask
    anchor,mask = records[obs["anchor"]]
    grid = np.linspace(*obs["support_z_interval_m"],81)
    def scores(z):
        return {name:roi_iou(reprojection_mask(mask,anchor,records[name][0],z,records[name][1].shape),
                             records[name][1],row["roi"]) for name,row in obs["views"].items()}
    z = max(grid,key=lambda level:np.mean([score for name,score in scores(level).items() if
                                          obs["views"][name]["role"]=="fit"]))
    quality = scores(z)
    if z in (grid[0],grid[-1]) or min(quality.values())<.62:
        raise ValueError(f"Source masks do not agree on a flat support: {quality}")
    xyz,faces = cloth_mesh(mask,anchor,z,obs["mesh_spacing_m"])
    support = fit_support(np.asarray(obs["support_corners_px"]),anchor,z,obs["support_thickness_m"])
    inside = float(in_support(xyz,support,.018).mean())
    if inside<.98:
        raise ValueError(f"Cloth outline leaves the measured support: {inside:.1%} within 18 mm")
    uv = project(xyz,anchor)
    pixels = cv2.findNonZero(mask)[:,0,:]
    closest = pixels[cKDTree(pixels).query(uv)[1]]
    rgb = cv2.imread(str(folder/prompts[obs["anchor"]]["image"]))[closest[:,1],closest[:,0],::-1]/255.
    linear = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    return {"schema":"source_outline_v1","asset":obs["asset"],"support_asset":obs["support_asset"],
            "source_twin":digest(read(scene_root/"input.json")),"observations_sha256":file_digest(observations),
            "masks_sha256":{name:file_digest(folder/"masks"/(name+"-source-mask.png")) for name in records},
            "support":support,"mask_iou_by_view":quality,"mesh_support_fraction_with_18mm_margin":inside,
            "xyz_m":xyz.tolist(),"faces":faces.tolist(),"vertex_rgb":linear.tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("observations",type=Path)
    p.add_argument("acquisition",type=Path)
    args=p.parse_args()
    result=fit(args.folder,args.observations,args.folder.parent,args.acquisition)
    write_json(args.folder/"fit.json",result)
    print(result["mask_iou_by_view"],result["support"])


if __name__=="__main__":
    main()
