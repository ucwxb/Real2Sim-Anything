"""Build bounded, source-backed asset revisions for a later particle replay."""
from pathlib import Path

import numpy as np
from PIL import Image

from r2s_newton.contract import digest
from . import droid, native_batch, provider
from .physics_modeling import kind, validate_asset, vector
from .pipeline import cached, read
from .sam_embodiedgen import file_digest
from .scene import ident
from .sources import sheet
from .usd_assets import asset_bounds


def revision(root, name, key):
    if not isinstance(key, str) or len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid asset revision fingerprint")
    target = root/"asset-revisions"/(key+".json")
    result = read(target)
    if digest(result)!=key or result["source"]!=digest(read(root/"input.json")) or result["asset"]["id"]!=name:
        raise ValueError("Asset revision is not bound to this source and object")
    return result["asset"]


def current_asset(root, tuning, name):
    key = tuning.get("asset_revisions",{}).get(name)
    return revision(root,name,key) if key else read(root/"assets"/(ident(name)+".json"))


def cloth_geometry_revisions(root, name, history):
    """Count geometry edits from sealed assets, excluding reset-loading and color changes."""
    previous = current_asset(root, {}, name)
    geometry = ("vertices_m", "initial_vertices_m", "triangles")
    count = 0
    for repair in history:
        receipt = repair.get("asset_revision", {})
        if receipt.get("asset") != name:
            continue
        updated = revision(root, name, receipt["sha256"])
        count += any(previous["physics"].get(key) != updated["physics"].get(key) for key in geometry)
        previous = updated
    return count


def source_color(origin, name):
    folder = origin/"asset-candidates/masks"
    image, receipt = folder/(name+".png"),folder/(name+".json")
    if not image.is_file() or not receipt.is_file():
        return None
    record = read(receipt)
    if record.get("rgba_sha256") != file_digest(image):
        return None
    rgba = np.asarray(Image.open(image).convert("RGBA"))
    opaque = rgba[:,:,3] > 220
    if opaque.sum() < 64:
        return None
    color = np.median(rgba[opaque,:3],axis=0)/255.
    linear = np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
    return {"display_rgb":linear.tolist(),"mask_sha256":record["rgba_sha256"],
            "view":record["view"],"frame":record["frame"]}


def regular_capsule_lip(asset):
    """Identify a complete regular lip in the horizontal asset plane."""
    parts=asset["parts"]
    indices=[i for i,part in enumerate(parts) if part["shape"]=="capsule"]
    if len(indices)<8:
        return None
    centers=np.array([parts[i]["offset_m"] for i in indices])
    xy=centers[:,:2]-centers[:,:2].mean(axis=0)
    radii=np.linalg.norm(xy,axis=1)
    if (radii.min()<=.005 or np.ptp(radii)>.025*radii.mean()
            or np.ptp(centers[:,2])>.001 or centers[:,2].mean() < max(p["offset_m"][2] for p in parts)-.002):
        return None
    angles=np.sort(np.mod(np.arctan2(xy[:,1],xy[:,0]),2*np.pi))
    increments=np.diff(np.r_[angles,angles[0]+2*np.pi])
    if not np.allclose(increments,2*np.pi/len(indices),rtol=.04):
        return None
    for i,radius in zip(indices,radii,strict=True):
        thickness,half_length=parts[i]["size"]
        expected_length=radius*np.tan(np.pi/len(indices))
        if not .75*expected_length<=half_length<=1.25*expected_length or thickness>=half_length/2:
            return None
    return indices, centers, xy, radii


def align_segmented_lip(asset):
    from scipy.spatial.transform import Rotation

    ring=regular_capsule_lip(asset)
    if ring is None:
        return None
    parts=asset["parts"]
    indices,_,xy,radii=ring
    updated=list(parts)
    errors=[]
    for i,point,radius in zip(indices,xy,radii,strict=True):
        part=parts[i]
        radial=np.r_[point/radius,0.]
        tangent=np.cross([0.,0.,1.],radial)
        axis=Rotation.from_euler("XYZ",part["rotation_rad"]).apply([0.,0.,1.])
        errors.append(float(np.degrees(np.arccos(np.clip(abs(axis@tangent),0.,1.)))))
        # A capsule's local Z is its long axis. Keep its measured center, span and radius.
        tilt=float(np.arcsin(np.clip(tangent[0],-1.,1.)))
        roll=float(-np.sign(tangent[1])*np.pi/2.)
        updated[i]=part|{"rotation_rad":[roll,tilt,0.]}
    if max(errors)<15.:
        return None
    return asset|{"parts":updated},{"source_parts_sha256":digest(parts),
                                   "segments":len(indices),"max_axis_error_deg":max(errors),
                                   "median_axis_error_deg":float(np.median(errors))}


def register_vessel_walls(asset):
    """Join one thin longitudinal box per lip sector to a concentric cylindrical floor."""
    from scipy.spatial.transform import Rotation

    ring=regular_capsule_lip(asset)
    if ring is None:
        return None
    indices,centers,xy,radii=ring
    parts=asset["parts"]
    origin=centers.mean(axis=0)
    rim_radius=float(radii.mean())
    directions=xy/radii[:,None]
    floors=[part for part in parts if part["shape"]=="cylinder"
            and np.linalg.norm(np.array(part["offset_m"][:2])-origin[:2])<.02*rim_radius
            and .4*rim_radius<part["size"][0]<1.6*rim_radius
            and part["size"][1]<.2*part["size"][0]
            and abs(Rotation.from_euler("XYZ",part["rotation_rad"]).as_matrix()[2,2])>.999]
    if len(floors)!=1:
        return None
    floor=floors[0]
    bottom=floor["offset_m"][2]
    base_radius=floor["size"][0]
    height=origin[2]-bottom
    if height<=.005:
        return None
    sectors={}
    for i,part in enumerate(parts):
        if part["shape"]!="box":
            continue
        thickness,width,length=part["size"]
        delta=np.array(part["offset_m"][:2])-origin[:2]
        distance=np.linalg.norm(delta)
        if not (0<thickness<width<length and .32*height<length<.75*height
                and .65*min(rim_radius,base_radius)<distance<1.35*max(rim_radius,base_radius)
                and abs(part["offset_m"][2]-bottom-height/2)<.2*height):
            continue
        direction=delta/distance
        sector=int(np.argmax(directions@direction))
        if sector in sectors or directions[sector]@direction<np.cos(.2*np.pi/len(indices)):
            return None
        sectors[sector]=(i,direction)
    if len(sectors)!=len(indices):
        return None
    thickness=float(np.median([parts[i]["size"][0] for i,_ in sectors.values()]))
    angle=np.arctan2(rim_radius-base_radius,height)
    z=np.array([0.,0.,1.])
    aligned_lip=align_segmented_lip(asset)
    updated=list((aligned_lip[0] if aligned_lip else asset)["parts"])
    errors=[]
    for i,direction in sectors.values():
        radial=np.r_[direction,0.]
        up=np.sin(angle)*radial+np.cos(angle)*z
        normal=np.cos(angle)*radial-np.sin(angle)*z
        basis=np.column_stack((normal,np.cross(z,radial),up))
        part=parts[i]
        old_axis=Rotation.from_euler("XYZ",part["rotation_rad"]).as_matrix()[:,2]
        endpoint=np.array(part["offset_m"])+np.sign(old_axis[2])*old_axis*part["size"][2]
        errors.append(float(np.linalg.norm(endpoint-(origin+rim_radius*radial))))
        updated[i]=part|dict(offset_m=[*(origin[:2]+direction*(rim_radius+base_radius)*.5),bottom+height*.5],
                             size=[thickness,max(rim_radius,base_radius)*np.tan(np.pi/len(indices)),
                                   np.hypot(height,rim_radius-base_radius)*.5],
                             rotation_rad=Rotation.from_matrix(basis).as_euler("XYZ").tolist())
    if max(errors)<max(.001,thickness):
        return None
    return asset|{"parts":updated},{"source_parts_sha256":digest(parts),"sectors":len(sectors),
        "max_wall_top_error_m":max(errors),"floor_radius_m":base_radius,"rim_radius_m":rim_radius}


def radial_resize(asset, scale, translation):
    parts = []
    for part in asset["parts"]:
        size, offset = list(part["size"]), list(part["offset_m"])
        if part["shape"] in ("box","ellipsoid"):
            size[:2] = [v*scale for v in size[:2]]
        elif part["shape"]=="cylinder":
            size[0] *= scale
        elif part["shape"]=="capsule":
            from scipy.spatial.transform import Rotation
            axis = Rotation.from_euler("XYZ",part["rotation_rad"]).apply([0.,0.,1.])
            stretched = axis*[scale,scale,1.]
            length = np.linalg.norm(stretched)
            size[1] *= length
            axis = stretched/length
            x = float(np.arctan2(-axis[1],axis[2]))
            y = float(np.arcsin(np.clip(axis[0],-1.,1.)))
            part = part|{"rotation_rad":[x,y,0.]}
        else:
            raise ValueError("Unsupported primitive in vessel rim repair")
        offset[:2] = [v*scale for v in offset[:2]]
        parts.append(part|{"size":size,"offset_m":offset})
    position = (np.array(asset["position_m"])+[*translation,0.]).tolist()
    return asset|{"parts":parts,"position_m":position}


def axial_resize(asset, scale):
    """Change the height of a seated vessel and keep its bottom at the same elevation."""
    from scipy.spatial.transform import Rotation

    if any(asset["rotation_rad"][:2]):
        raise ValueError("Axial rim calibration requires an upright vessel")
    parts = []
    for part in asset["parts"]:
        size = list(part["size"])
        offset = list(part["offset_m"])
        offset[2] *= scale
        if part["shape"] == "capsule":
            axis = Rotation.from_euler("XYZ",part["rotation_rad"]).apply([0.,0.,1.])
            stretched = axis * [1.,1.,scale]
            length = np.linalg.norm(stretched)
            size[1] *= length
            x, y, z = stretched/length
            part = part | {"rotation_rad":[float(np.arctan2(-y,z)),float(np.arcsin(np.clip(x,-1,1))),0.]}
        elif part["shape"] == "box" and any(part["rotation_rad"][:2]):
            axes = Rotation.from_euler("XYZ",part["rotation_rad"]).as_matrix()
            stretched = np.diag([1.,1.,scale]) @ axes
            left, _, right = np.linalg.svd(stretched)
            orientation = left @ right
            size = (np.abs(orientation.T @ stretched) @ size).tolist()
            part = part | {"rotation_rad":Rotation.from_matrix(orientation).as_euler("XYZ").tolist()}
        elif part["shape"] == "ellipsoid" and any(part["rotation_rad"][:2]):
            axes = Rotation.from_euler("XYZ",part["rotation_rad"]).as_matrix()
            orientation, radii, _ = np.linalg.svd(np.diag([1.,1.,scale]) @ axes @ np.diag(size))
            if np.linalg.det(orientation)<0:
                orientation[:,-1] *= -1
            size = radii.tolist()
            part = part | {"rotation_rad":Rotation.from_matrix(orientation).as_euler("XYZ").tolist()}
        elif part["shape"] in ("box","cylinder","ellipsoid") and not any(part["rotation_rad"][:2]):
            size[-1] *= scale
        else:
            raise ValueError("Unsupported part in seated vessel height calibration")
        parts.append(part | {"size":size,"offset_m":offset})
    revised = asset | {"parts":parts}
    lift = float(asset_bounds(asset)[0][2]-asset_bounds(revised)[0][2])
    return revised | {"position_m":(np.asarray(asset["position_m"])+[0.,0.,lift]).tolist()}


def cloth_revision_frames(source, checks, name, review, assessment):
    """Cover rest, acquisition, lift and release on the original frame clock."""
    from .particle_scene_results import source_cloth_grasp_window

    end = source["frames"] - 1
    checks = sorted((row for row in checks if row["body"] == name), key=lambda row: row["frame"])
    contacts = [row["frame"] for row in checks if row["hand"] != "none"]
    first_contact = contacts[0] if contacts else None
    window = source_cloth_grasp_window(checks, name)
    if window:
        first_contact = (window[0] + window[1]) // 2
    frames = {0, end, review.get("frame", 0)}
    if first_contact is not None:
        edge = max(1, round(source["fps"] * .2))
        lift = next((frame for frame in contacts if frame > first_contact + edge),
                    min(end, first_contact + round(source["fps"])))
        frames.update((first_contact - edge, first_contact, first_contact + edge, lift))
        stage = assessment.get("mechanisms", {}).get(name, {}).get("staged_cloth_checks") or {}
        captured = stage.get("first_grasp_frame")
        if captured is not None:
            frames.add(round(captured))
    else:
        frames.update((min(end, round(source["fps"])), end // 2))
    return sorted(frame for frame in frames if 0 <= frame <= end), first_contact


def cloth_revision(root, folder, tuning, summary, name, asset, review, prior=()):
    model = asset["physics"]
    vertices = np.asarray(model["vertices_m"])
    if len(vertices)>256 or tuning.get("source_cloth_fit_sha256"):
        return None
    source = droid.load(native_batch.INPUTS/"droid",tuning["scene"])
    checks_path = root/"source_checks.json"
    checks = read(checks_path)["checks"] if checks_path.is_file() else []
    frames, first_contact = cloth_revision_frames(source, checks, name, review, summary["assessment"])
    images = {"source "+view:sheet(path,frames) for view,path in source["videos"].items()}
    images.update({"replay "+view:sheet(folder/"output"/(view+".mp4"),frames)
                   for view in source["videos"]})

    previous_meshes = [
        revision(root,name,row["asset_revision"]["sha256"])["physics"]
        for row in prior if row.get("asset_revision",{}).get("asset")==name
    ]

    def candidate(reply):
        if not isinstance(reply.get("reason"),str) or not reply["reason"].strip():
            raise ValueError("Give source frame and view evidence for the textile revision")
        if reply.get("choice")=="insufficient_evidence":
            return None
        if reply.get("choice")!="refit_cloth":
            raise ValueError("Choose refit_cloth or insufficient_evidence")
        scales = vector(reply["rest_xy_scale"],2)
        initial = np.array([vector(point,3) for point in reply["initial_vertices_m"]])
        if (initial.shape!=vertices.shape or np.any((scales<.85)|(scales>1.15))
                or np.any(np.abs(initial[:,:2]-vertices[:,:2])>.45)
                or np.ptp(initial[:,2])>.12):
            raise ValueError("Preserve cloth topology and keep reset displacements within scene-scale bounds")
        if (np.allclose(scales,[1.,1.],atol=.005)
                and np.allclose(initial,model.get("initial_vertices_m",vertices),atol=.002)):
            raise ValueError("The new cloth asset must change the failed geometry")
        rest = vertices*np.r_[scales,1.]
        for old in previous_meshes:
            old_initial = np.asarray(old.get("initial_vertices_m",old["vertices_m"]))
            if (old_initial.shape==initial.shape and np.allclose(initial,old_initial,atol=.002)
                    and np.allclose(rest,old["vertices_m"],atol=.002)):
                raise ValueError("This material or reset geometry has already been evaluated")
        edited = asset|{"physics":model|{"vertices_m":rest.tolist(),"initial_vertices_m":initial.tolist()}}
        validate_asset(edited,"deformable")
        return edited

    path = root/"refinement-evidence.json"
    diagnostics = read(path) if path.is_file() else {}

    mechanism = summary.get("assessment", {}).get("mechanisms", {}).get(name, {})
    measurements = {key: mechanism[key] for key in (
        "source_pinch_location", "support_contact", "cloth_reset_registration", "first_grasp_target",
        "first_pinch_support", "mesh_sampling", "staged_cloth_checks", "matched_probe_repeats",
        "pad_support_clearance", "grasp_jaw_and_flange_tracking", "first_pinch_deformation") if key in mechanism}

    def ask(error):
        return provider.request(root,"assets",
            "Refit the textile's source frame-zero shape after the enclosed replay failed geometry review. "
            "Preserve node IDs, material parameters and connectivity. Keep the material rest surface separate "
            "from the folded or draped reset pose, with one local XYZ reset point per material vertex. Use "
            "observed layer ordering and reasonable thickness clearance, without pinning new vertices. "
            "Keep the rest material dimensions unless independent source measurements justify changing them. "
            "When a source first-contact frame is available, use the matching views around it to identify "
            "the hem the unchanged gripper reaches. Check that the proposed reset keeps this material edge "
            "reachable at that frame, especially if the previous replay acquired it on time. "
            "Check the measured grip location, not just whether the pinch occurs within the time window. "
            "Change the supported local overlap and the source grasp hem only when the evidence calls for it. "
            "If the source views do not support a candidate choose insufficient_evidence. Output "
            "{choice:refit_cloth|insufficient_evidence,rest_xy_scale:[x,y],initial_vertices_m,reason}. "
            f"Tile frames: {frames}. First source contact frame: {first_contact}. "
            f"Failed view evidence: {review}. Current replay measurements: {measurements}. "
            f"Source registration and prior probes: {diagnostics}. "
            f"Asset: {asset}. Validation: {error}",images,
            asset="cloth_geometry_repair",round_index=summary["round"])

    inputs = [review,asset,frames,diagnostics,measurements]
    if stamp := provider.review_cache_stamp():
        inputs.append(stamp)
    token = digest(inputs)
    reply = cached(folder/f"cloth-geometry-repair-{token[:16]}.json",ask,candidate)
    edited = candidate(reply)
    return (edited,reply["reason"]) if edited is not None else None


def vessel_revision(root, folder, tuning, summary, name, asset):
    source = droid.load(native_batch.INPUTS/"droid",tuning["scene"])
    base = read(root/"assets"/(name+".json"))
    rows = [row for row in read(root/"source_checks.json")["checks"] if row["body"]==name]
    if not rows:
        return None
    labeled = [row["frame"] for row in rows if row["hand"]=="right"]
    close = labeled[0] if labeled else 0
    frames = [0,max(0,close-5),close,min(source["frames"]-1,close+5),
              labeled[1] if len(labeled)>1 else min(source["frames"]-1,close+15),source["frames"]-1]
    output = folder/"output"
    images = {"source "+view:sheet(path,frames) for view,path in source["videos"].items()}
    images.update({"replay "+view:sheet(output/(view+".mp4"),frames) for view in source["videos"]})
    original_bounds = np.asarray(asset_bounds(base))
    prior_bounds = np.asarray(asset_bounds(asset))
    diagnostic_path = root/"refinement-evidence.json"
    diagnostics = read(diagnostic_path) if diagnostic_path.is_file() else {}
    fit = diagnostics.get("vessel_rim_fit",{}).get(name,{}).get("bounded_rim_candidate",{})
    allow_height = fit.get("posed_against_seated_support") is True
    context = {"target":name,"bounds_m":prior_bounds.tolist(),"original_bounds_m":original_bounds.tolist(),
               "source_registration_and_prior_probes":diagnostics,
               "source_landmarks":rows,"paired_frames":frames,"assessment":summary["assessment"]}

    def candidate(reply):
        if not isinstance(reply.get("reason"),str) or not reply["reason"].strip():
            raise ValueError("Give source and contact evidence for the vessel decision")
        if reply.get("choice")=="insufficient_evidence":
            return None
        if reply.get("choice")!="refit_rim":
            raise ValueError("Choose refit_rim or insufficient_evidence")
        scale = reply["radial_scale"]
        axial = reply.get("axial_scale",1.)
        xy = vector(reply["translation_xy_m"],2)
        if type(scale) not in (int,float) or not .90<=scale<=1.10 or np.linalg.norm(xy)>.018:
            raise ValueError("A rim revision allows at most 10% radial scale and 18 mm translation per candidate")
        if type(axial) not in (int,float) or not (.85<=axial<=1.15 if allow_height else axial==1.):
            raise ValueError("Height revision must be bounded by a source-supported seated rim measurement")
        if np.isclose(scale,1,atol=.005) and np.linalg.norm(xy)<.002 and np.isclose(axial,1,atol=.005):
            raise ValueError("The new rim geometry must differ measurably from the previous asset")
        edited = radial_resize(asset,scale,xy)
        if axial!=1.:
            edited = axial_resize(edited,axial)
        bounds = np.asarray(asset_bounds(edited))
        if (abs(bounds[0,2]-prior_bounds[0,2])>.002
                or np.linalg.norm(np.asarray(edited["position_m"])[:2]-base["position_m"][:2])>.03
                or np.any(np.abs(np.ptp(bounds,axis=0)[:2]/np.ptp(original_bounds,axis=0)[:2]-1)>.20)):
            raise ValueError("Preserve the seated bottom and the bounded source footprint")
        from .particle_asset_comparison import vessel_profile
        *_, cavity = vessel_profile(edited,None,bottle="bottle" in name)
        if not cavity["engine_collision_shell_is_open"] or cavity["capacity_ml"]<=0:
            raise ValueError("The refitted vessel needs an open, positive-volume cavity")
        return edited

    def ask(error):
        height = ("A measured ring fit and its held-out residuals allow axial_scale in [.85,1.15] "
                  "as part of the same rim fit while keeping the bottom seated. " if allow_height
                  else "Use axial_scale=1 and keep the vessel height fixed. ")
        return provider.request(root,"assets",
            "Audit the source vessel geometry at reset and acquisition using the paired frames and measured pad contact. "
            "When the real grasp and simulated loss of contact support a rim calibration trial, return a bounded "
            "radial resize or X/Y correction without changing wall topology or robot controls. "
            +height+
            "Use the original asset bounds, keep bottom seated, and cite the supporting view and frame. "
            "For a post-lift loss, require a visible rim/pad discrepancy before closure or a measured "
            "contact pattern that supports the specific geometric change. Do not offset the receiver to compensate. "
            "For an inside/outside wall grip compare each pad in the cavity at closure and early lift, "
            "and each exterior view's rim arc RMS on reset and held-out frames. Treat a better fit in "
            "one view and earlier contact loss as a rejected grasp repair. "
            "Treat the correction as a geometric sensitivity trial, not a measured true physical value. "
            "If no supported candidate exists use insufficient_evidence. Output "
            "{choice:refit_rim|insufficient_evidence,radial_scale,axial_scale,translation_xy_m:[x,y],reason}. "
            f"Evidence: {context}. Validation: {error}",images,asset="vessel_geometry_repair",round_index=summary["round"])

    inputs = [context,asset]
    if stamp := provider.review_cache_stamp():
        inputs.append(stamp)
    token = digest(inputs)
    reply = cached(folder/f"vessel-geometry-repair-{token[:16]}.json",ask,candidate)
    edited = candidate(reply)
    if edited is None:
        return None
    return edited,reply["reason"]


def propose_revision(root, origin, summary, tuning, fault, *, registered_vessels_only=False):
    round_index = summary["round"]
    folder = root/f"round-{round_index:02d}"
    assessment = summary["assessment"]
    prior = [read(p) for p in sorted(root.glob("round-*/particle-repair.json"))
             if int(p.parent.name.split("-")[-1]) <= round_index]
    revised = None
    if fault and not registered_vessels_only:
        name,row = fault
        asset = current_asset(root,tuning,name)
        color = source_color(origin,name)
        compiled = read(folder/"output/source/particle-scene.json")["particles"]
        recorded = next(item for item in compiled if item["name"]==name)
        has_ignored_initial = row["action"]=="geometry" and "initial_vertices_m" in asset["physics"] and not recorded.get("separate_rest_shape")
        if kind(asset)=="deformable":
            measurement = root/"refinement-evidence.json"
            continued_geometry = (
                measurement.is_file() and isinstance(read(measurement).get("source_grasp_localization"),dict)
            )
            if has_ignored_initial:
                if not tuning.get("source_cloth_fit_sha256") and name not in tuning.get("asset_revisions",{}):
                    revised = asset,"Use the authored folded reset state with its original material rest mesh."
            elif row["action"]=="geometry" and (continued_geometry or cloth_geometry_revisions(root,name,prior)<2):
                revised = cloth_revision(root,folder,tuning,summary,name,asset,row,prior)
            elif row["action"]=="appearance" and color and asset.get("display_rgb")!=color["display_rgb"]:
                revised = asset,"Use the verified source mask color."
            if revised and color:
                revised = revised[0]|{"display_rgb":color["display_rgb"]},revised[1]
            evidence = {"review":row,"masked_color":color}
        elif kind(asset)=="fluid" and row["action"]=="appearance" and color and asset.get("display_rgb")!=color["display_rgb"]:
            revised=asset|{"display_rgb":color["display_rgb"]},"Use the reviewed liquid mask color for the rendered particles."
            evidence={"review":row,"masked_color":color}
    if revised is None:
        for particle,measure in assessment.get("mechanisms",{}).items():
            grasp = measure.get("vessel_grasp_evidence") or {}
            loss = grasp.get("after_acquisition_contact_loss") or grasp.get("after_lift_contact_loss") or {}
            late_loss = loss.get("release_command_observed") is False and grasp.get("bilateral_steps_at_acquisition",0)>0
            if not grasp or (measure.get("max_bottle_lift_m",float("inf"))>=.015 and not late_loss):
                continue
            liquid = current_asset(root,tuning,particle)
            name = liquid["physics"]["container"]
            if late_loss and (measure.get("source_vessel_grasp") or {}).get("mode")=="inside_outside_wall":
                current=current_asset(root,tuning,name)
                corrected=register_vessel_walls(current)
                review_key="wall_axis_review" if corrected else "rim_axis_review"
                corrected=corrected or align_segmented_lip(current)
                if corrected:
                    candidate,axes=corrected
                    attempted=False
                    for repair in prior:
                        receipt=repair.get("asset_revision",{})
                        if receipt.get("asset")==name:
                            previous=read(root/"asset-revisions"/(receipt["sha256"]+".json"))
                            earlier=previous["evidence"].get(review_key,{})
                            if earlier.get("source_parts_sha256")==axes["source_parts_sha256"]:
                                attempted=True
                                break
                    if not attempted:
                        revised=candidate,("Register each wall sector between the measured floor and lip." if review_key=="wall_axis_review"
                                           else "Align the segmented vessel lip with its measured ring of centers.")
                        evidence={review_key:axes,"vessel_grasp":grasp}
                        break
            if registered_vessels_only or sum(p.get("asset_revision",{}).get("asset")==name for p in prior)>=2:
                continue
            asset = current_asset(root,tuning,name)
            if not all(p["shape"] in ("box","cylinder","capsule","ellipsoid") for p in asset["parts"]):
                continue
            revised = vessel_revision(root,folder,tuning,summary,name,asset)
            if revised is not None:
                evidence = {"vessel_grasp":measure["vessel_grasp_evidence"],"earliest_failure":
                            (assessment.get("event_review") or {}).get("first_failure")}
                # Return to the authored contact baseline when testing the changed geometry.
                break
    if revised is None:
        return None
    asset,reason = revised
    validate_asset(asset,kind(asset))
    record = {"source":digest(read(root/"input.json")),"source_round":round_index,
              "asset":asset,"evidence":evidence,"reason":reason}
    key = digest(record)
    versions = root/"asset-revisions"
    versions.mkdir(exist_ok=True)
    provider.save(versions/(key+".json"),record)
    overrides = {"asset_revisions":tuning.get("asset_revisions",{})|{name:key}}
    if kind(asset)=="deformable":
        active = tuning.get("cloth_material_candidates",{})
        material = tuning.get("source_cloth_material_candidates",{}).get(name) or active.get(name)
        if material:
            variant = ident(material)
            receipt = root/"material-candidates"/variant/name/"source-provenance.json"
            provenance = read(receipt) if receipt.is_file() else {}
            compatible = provenance.get("rest_mesh_sha256")==digest(asset["physics"]["vertices_m"])
            if tuning.get("source_cloth_fit_sha256"):
                compatible |= provenance.get("rest_fit_sha256")==tuning["source_cloth_fit_sha256"]
            if compatible:
                overrides["cloth_material_candidates"] = active|{name:variant}
            elif name in active:
                overrides["cloth_material_candidates"] = {key:value for key,value in active.items() if key!=name}
    scales = tuning.get("asset_contact_friction_scales",{})
    if kind(asset)=="rigid" and name in scales and not {"rim_axis_review","wall_axis_review"}.intersection(evidence):
        overrides["asset_contact_friction_scales"] = {k:v for k,v in scales.items() if k!=name}
    return {"name":"asset_revision_"+key[:16],"overrides":overrides,"reason":reason,
            "asset_revision":{"asset":name,"sha256":key,"evidence_round":round_index}}
