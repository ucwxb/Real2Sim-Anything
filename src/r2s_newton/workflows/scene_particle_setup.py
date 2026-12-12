"""Build particle geometry for the same metric scene and actuator clock as the rigid replay."""
import shutil
import numpy as np
from scipy.spatial.transform import Rotation

from r2s_newton.contract import digest, write_json
from .particle_asset_comparison import cloth_inputs, vessel_profile
from .physics_modeling import kind
from .pipeline import read
from .usd_assets import asset_bounds


def local_bounds(asset):
    return asset_bounds(asset|{"position_m":[0,0,0],"rotation_rad":[0,0,0]})


def scale_upright_vessel(asset, factor):
    """Fit a measured neck height while retaining the calibrated bottom and radius."""
    if not 0.6 <= factor <= 1.4 or not np.allclose(asset["rotation_rad"][:2],0):
        raise ValueError("Vessel axial calibration requires an upright asset and bounded scale")
    bottom = local_bounds(asset)[0][2]
    parts = []
    for part in asset["parts"]:
        if part["shape"] not in ("box","ellipsoid","cylinder") or not np.allclose(part["rotation_rad"][:2],0):
            raise ValueError("Vessel part cannot be scaled along its authored axis")
        size,offset = part["size"].copy(),part["offset_m"].copy()
        size[-1] *= factor
        offset[2] *= factor
        parts.append(part|{"size":size,"offset_m":offset})
    position = asset["position_m"].copy()
    position[2] += float(bottom)*(1-factor)
    return asset|{"position_m":position,"parts":parts}


def cloth_contact_boxes(assets, reviewed_assets, support, selection):
    """Share reviewed, static USD collision surfaces with the cloth solver."""
    boxes=[]
    for name,indices in selection.items():
        if name not in reviewed_assets or name==support or assets[name].get("dynamic",False):
            raise ValueError("Cloth contact obstacles need reviewed static geometry separate from its support")
        asset=assets[name]
        rotation=Rotation.from_euler("XYZ",asset["rotation_rad"])
        if not indices or any(type(i) is not int or not 0<=i<len(asset["parts"]) for i in indices):
            raise ValueError("Invalid cloth contact obstacle parts")
        for i in sorted(set(indices)):
            part=asset["parts"][i]
            if part["shape"]!="box":
                raise ValueError("Cloth contact obstacle parts must have authored box colliders")
            orient=rotation*Rotation.from_euler("XYZ",part["rotation_rad"])
            boxes.append({"asset":name,"part":i,"half_size_m":part["size"],
                          "center_m":(rotation.apply(part["offset_m"])+asset["position_m"]).tolist(),
                          "orientation_xyzw":orient.as_quat().tolist()})
    return boxes


def configure(folder, root, assets, selected, supports, subdivisions=None, fluid_discretization=None,
              pinch_constraint=False, pinch_radius_scale=1., cloth_discretization=None):
    records = []
    for name in selected:
        asset = assets[name]
        model = asset["physics"]
        mode = kind(asset)
        parameters = model["parameters"]
        rotation = Rotation.from_euler("XYZ",asset["rotation_rad"])
        if mode=="deformable":
            support = supports[name]
            bounds = asset_bounds(assets[support])
            options = dict(cloth_discretization or {})
            policy = options.pop("policies_by_asset",{}).get(name)
            fit = options.pop("source_fit",None)
            relief = options.pop("source_local_relief",None)
            sparse_relief = options.pop("source_sparse_relief",None)
            hem_profile = options.pop("hem_collision",None)
            hem_bend = options.pop("hem_bending",None)
            contacts = options.pop("contact_obstacles",{})
            if fit and fit["asset"]!=name:
                fit,relief=None,None
                sparse_relief=None
                hem_profile=None
                hem_bend=None
                options.pop("rest_surface",None)
                options.pop("source_fit_sha256",None)
            if policy:
                hem_profile=policy.get("hem_collision",hem_profile)
                hem_bend=policy.get("hem_bending",hem_bend)
                contacts=policy.get("contact_obstacles",contacts)
                options["cloth_validation"]=policy["validation"]
                overrides=policy.get("solver_options",{})
                allowed={"physics_stride","iterations","strain_limit","strain_passes","strain_after_first_pinch","support_friction",
                         "pinch_patch_span_m","pinch_patch_clip_min_fraction","pinch_compliance","finite_pad_capture",
                         "pinch_expand_connected","held_path_strain_limit","swept_support_contact",
                         "order_soft_contacts"}
                if not overrides.keys()<=allowed:
                    raise ValueError("Per-asset solver options cannot replace the reviewed cloth or validation policy")
                options.update(overrides)
            local_resolution=options.pop("hem_edge_resolution_by_asset",{}).get(name)
            if local_resolution is not None:
                if not hem_profile or local_resolution["rest_mesh_sha256"]!=hem_profile.get("rest_mesh_sha256"):
                    raise ValueError("Contact resolution requires an edge registered on this asset")
                hem_profile=hem_profile|{"max_edge_m":local_resolution["max_edge_m"]}
            rest_surface = options.get("rest_surface")
            separate_rest = None
            if (relief is not None or sparse_relief is not None) and rest_surface!="source_outline":
                raise ValueError("Local crease experiment requires a calibrated source outline")
            if rest_surface=="source_outline":
                if fit is None or fit["asset"]!=name or model["pins"]:
                    raise ValueError("Source outline requires a matching fit for an unpinned cloth")
                mesh = {"cloth_faces":np.asarray(fit["faces"],dtype=np.int32),"vertex_rgb":np.asarray(fit["vertex_rgb"])}
                xyz = np.asarray(fit["xyz_m"]).copy()
                xyz[:,2] += parameters["particle_radius_m"]
                report = {"collision_rest_surface":"source_outline","mask_iou_by_view":fit["mask_iou_by_view"]}
                if relief is not None:
                    from .cloth_reconstruction import apply_local_relief
                    displaced = apply_local_relief(xyz,relief)
                    report["local_rest_relief"] = relief | {
                        "max_mesh_height_delta_m":float(np.max(displaced[:,2]-xyz[:,2]))}
                    xyz = displaced
                if sparse_relief is not None:
                    from .cloth_reconstruction import fit_sparse_rest_relief
                    support_top=fit["support"]["center_m"][2]+fit["support"]["half_size_m"][2]
                    adjusted=fit_sparse_rest_relief(xyz,sparse_relief["points_m"],
                                                    support_top+parameters["particle_radius_m"],
                                                    sparse_relief["bandwidth_m"],sparse_relief["max_height_m"])
                    report["sparse_source_relief"]={"points":len(sparse_relief["points_m"]),
                            "evidence_sha256":sparse_relief["evidence_sha256"],
                            "max_mesh_height_delta_m":float(np.max(adjusted[:,2]-xyz[:,2]))}
                    xyz=adjusted
            elif rest_surface is None and model.get("initial_vertices_m") is not None:
                initial = np.asarray(model["initial_vertices_m"],dtype=float)
                rest = np.asarray(model["vertices_m"],dtype=float)
                mesh = {"cloth_faces":np.asarray(model["triangles"],dtype=np.int32)}
                xyz = rotation.apply(initial)+asset["position_m"]
                separate_rest = rotation.apply(rest)+asset["position_m"]
                report = {"collision_rest_surface":"authored_rest_and_initial_meshes"}
            else:
                candidates,report = cloth_inputs(root,name,asset)
                variant = "embodiedgen" if "embodiedgen" in candidates else "procedural"
                mesh = candidates[variant]
                xyz = rotation.apply(mesh["cloth_vertices"])+asset["position_m"]
            if rest_surface=="planar_template":
                # Keep the authored template's footprint, UV topology and visual
                # colors, but do not turn depth inferred by image-to-3D into cloth.
                xyz = rotation.apply(candidates["procedural"]["cloth_vertices"])+asset["position_m"]
                xyz[:,2] = 0.
                report["collision_rest_surface"] = "planar_template_geometry_diagnostic"
            elif rest_surface not in (None,"source_outline"):
                raise ValueError("Unknown cloth rest surface")
            if rest_surface!="source_outline":
                xyz[:,2] += bounds[1][2]+parameters["particle_radius_m"]-xyz[:,2].min()
            faces = mesh["cloth_faces"]
            attributes = {}
            if "vertex_rgb" in mesh:
                attributes["rgb"] = mesh["vertex_rgb"]
            if separate_rest is not None:
                attributes["rest"] = separate_rest
            if subdivisions and rest_surface!="source_outline":
                from trimesh.remesh import subdivide
                for _ in range(subdivisions):
                    if attributes:
                        xyz,faces,attributes = subdivide(xyz,faces,vertex_attributes=attributes)
                    else:
                        xyz,faces = subdivide(xyz,faces)
            if hem_profile and "max_edge_m" in hem_profile:
                from .cloth_reconstruction import refine_layered_hem
                if (set(attributes)!={"rest"} or
                        hem_profile.get("rest_mesh_sha256")!=digest([attributes["rest"].tolist(),faces.tolist()])):
                    raise ValueError("Local hem refinement needs a registered paired rest and reset topology")
                before=len(xyz)
                attributes["rest"],xyz,faces,segments=refine_layered_hem(
                    attributes["rest"],xyz,faces,hem_profile["boundary_segments"],
                    hem_profile["width_m"],hem_profile["max_edge_m"])
                report["local_hem_refinement"]={"source_rest_mesh_sha256":hem_profile["rest_mesh_sha256"],
                    "vertices_before":before,"vertices_after":len(xyz),"max_edge_m":hem_profile["max_edge_m"]}
                hem_profile=hem_profile|{"boundary_segments":segments,
                    "rest_mesh_sha256":digest([attributes["rest"].tolist(),faces.tolist()])}
            cloth = {"name":name,"kind":mode,"initial_xyz":xyz.tolist(),
                            "faces":faces.tolist(),"parameters":parameters,"pins":model["pins"],
                            "support":"/World/Assets/"+support,"support_bounds":[b.tolist() for b in bounds],
                            "color":asset.get("display_rgb",[.78,.64,.23]),
                            "geometry_review":{key:value for key,value in report.items() if key!="method"},
                            "pinch_constraint":pinch_constraint,
                            "pinch_radius_scale":pinch_radius_scale}
            if sparse_relief is not None:
                # Reconstructed wrinkles describe the recorded initial pose;
                # without evidence of permanent creases, bending favors flat cloth.
                bending_rest=sparse_relief.get("bending_rest","flat")
                if bending_rest not in {"flat","observed"}:
                    raise ValueError("Unknown preferred cloth curvature")
                cloth["flat_bending_rest"]=bending_rest=="flat"
                cloth["geometry_review"]["sparse_source_relief"]["bending_rest"]=bending_rest
            if "rgb" in attributes:
                cloth["vertex_rgb"] = attributes["rgb"].tolist()
            if "rest" in attributes:
                cloth["rest_xyz"] = attributes["rest"].tolist()
                cloth["separate_rest_shape"] = True
            if fit is not None:
                cloth["support_box"] = fit["support"]
                if "contact_hem" in fit:
                    cloth["first_grasp_target"] = fit["contact_hem"]
            if policy and policy.get("first_grasp_target"):
                cloth["first_grasp_target"]=policy["first_grasp_target"]
            if hem_profile is not None:
                from .cloth_reconstruction import hem_particle_radii
                if rest_surface=="source_outline" and "first_grasp_target" in cloth:
                    segments=cloth["first_grasp_target"]["boundary_segments"]
                    material_points=xyz
                    support_top=fit["support"]["center_m"][2]+fit["support"]["half_size_m"][2]
                elif (cloth.get("separate_rest_shape") and hem_profile.get("rest_mesh_sha256")
                      ==digest([cloth["rest_xyz"],cloth["faces"]]) and hem_profile.get("boundary_segments")):
                    segments=hem_profile["boundary_segments"]
                    material_points=np.asarray(cloth["rest_xyz"])
                    support_top=bounds[1][2]
                else:
                    raise ValueError("Cloth hem collision requires a reviewed edge on the matching material topology")
                radius=parameters["particle_radius_m"]
                radii=hem_particle_radii(material_points,faces,segments,radius,hem_profile)
                # Preserve support clearance at reset as the sewn edge thickens.
                xyz[:,2]=np.maximum(xyz[:,2],support_top+radii)
                cloth["initial_xyz"]=xyz.tolist()
                cloth["particle_radii_m"]=radii.tolist()
                cloth["geometry_review"]["hem_collision"]={
                    **hem_profile,"affected_vertices":int(np.count_nonzero(radii>radius)),
                    "max_radius_m":float(radii.max())}
            if hem_bend is not None:
                if rest_surface!="source_outline" or "first_grasp_target" not in cloth:
                    raise ValueError("Material reinforcement needs a reviewed seam on the rest outline")
                width,multiplier=float(hem_bend["width_m"]),float(hem_bend["bend_multiplier"])
                if not .004<=width<=.04 or not 1.<multiplier<=8.:
                    raise ValueError("Cloth seam bend multiplier or width is outside its diagnostic bounds")
                from .cloth_reconstruction import hem_band_weight
                weights=hem_band_weight(xyz,faces,cloth["first_grasp_target"]["boundary_segments"],width)
                cloth["bend_multiplier_by_vertex"]=(1.+(multiplier-1.)*weights).tolist()
                cloth["geometry_review"]["hem_bending"]={
                    **hem_bend,"affected_vertices":int(np.count_nonzero(weights))}
            variant = options.get("appearance_candidates",{}).get(name,options.get("appearance_candidate"))
            appearances = (root/"material-candidates"/variant if variant else root/"cloth-appearance")/name
            if variant:
                provenance = appearances/"source-provenance.json"
                receipt = read(provenance) if provenance.is_file() else {}
                fit_matches = (options.get("source_fit_sha256") and
                               receipt.get("rest_fit_sha256")==options["source_fit_sha256"])
                authored_rest_matches = (separate_rest is not None and
                    receipt.get("rest_mesh_sha256")==digest(model["vertices_m"]) and
                    (appearances/"material.json").is_file() and
                    read(appearances/"material.json").get("uv_reference")=="rest_xyz")
                if not (fit_matches or authored_rest_matches):
                    raise ValueError(f"{name} material candidate needs provenance for the current rest mesh")
            if (appearances/"material.json").is_file():
                target = folder/"assets"/"cloth-materials"/name
                target.mkdir(parents=True,exist_ok=True)
                for filename in ("material.json","albedo.png","normal.png","roughness.png"):
                    shutil.copyfile(appearances/filename,target/filename)
                if (appearances/"source-provenance.json").is_file():
                    shutil.copyfile(appearances/"source-provenance.json",target/"source-provenance.json")
                cloth["render_material"] = target.relative_to(folder).as_posix()
                if read(target/"material.json").get("uv_reference")=="rest_xyz":
                    if "rest_xyz" not in cloth:
                        raise ValueError(f"{name} material requires a separate material rest surface")
                    cloth["render_uv_reference_xyz"] = cloth["rest_xyz"]
            if policy:
                from .cloth_validation import overlapping_parts
                validation=policy["validation"]
                near=policy.get("geometry_assets",[support])
                if contacts:
                    cloth["contact_boxes"]=cloth_contact_boxes(assets,near,support,contacts)
                for nearby in near:
                    if hits:=overlapping_parts(assets[nearby],xyz):
                        raise ValueError(f"{name} rest mesh intersects visible asset {nearby}: {hits}")
                appearance=validation.get("appearance_mode",
                              "measured_pattern" if validation.get("require_measured_stripes") else "reviewed")
                if appearance!="reviewed":
                    provenance=appearances/"source-provenance.json"
                    if "render_material" not in cloth or not provenance.is_file():
                        raise ValueError(f"{name} requires a source-referenced material")
                    receipt=read(provenance)
                    expected=options.get("source_fit_sha256")
                    if expected and receipt["rest_fit_sha256"]!=expected:
                        raise ValueError(f"{name} material does not match its frozen rest mesh")
                    if appearance=="measured_pattern" and (not read(appearances/"material.json").get("measured_stripes")
                                                           or not receipt.get("stripe_reference")):
                        raise ValueError(f"{name} pattern requires a measured close-up reference")
                cloth["geometry_clearance_checked"]=list(near)
                if "max_visual_overlap_fraction" in validation:
                    cloth["static_visual_geometry"]={asset_id:assets[asset_id] for asset_id in near
                                                      if not assets[asset_id].get("dynamic",False)}
                    if not cloth["static_visual_geometry"]:
                        raise ValueError(f"{name} trajectory clearance needs a reviewed static support or obstacle")
            elif contacts:
                raise ValueError(f"{name} needs a geometry review before adding cloth contact obstacles")
            records.append(cloth | options)
        elif mode=="fluid":
            import trimesh
            review = root/"visual-review.json"
            choices = read(review)["assets"] if review.is_file() else {}
            vessels = []
            for role in ("container","receiver"):
                vessel = model[role]
                template = assets[vessel]
                path = root/"meshes"/(vessel+".glb")
                use_mesh = choices.get(vessel,{}).get("mode")=="mesh" and path.is_file()
                raw = trimesh.load_scene(path,process=False).to_mesh() if use_mesh else None
                points,faces,z,radii,geometry = vessel_profile(template,raw,bottle="bottle" in vessel)
                floor = local_bounds(template)[0][2]
                vessels.append({"path":"/World/Assets/"+vessel,"points":(points+[0,0,floor]).tolist(),
                                "faces":faces.tolist(),"local_floor_m":float(floor),"z_m":z.tolist(),
                                "r_m":radii.tolist(),"geometry":geometry,"tool_geometry":use_mesh,
                                "template_pose":template["position_m"]+
                                    Rotation.from_euler("XYZ",template["rotation_rad"]).as_quat().tolist()})
            spacing = parameters["particle_spacing_m"]
            cavity = vessels[0]
            radii = cavity["r_m"]
            x = np.arange(-max(radii),max(radii)+spacing,spacing)
            z = np.arange(2.5*spacing,cavity["z_m"][-1]-2*spacing,spacing)
            seed = np.stack(np.meshgrid(x,x,z,indexing="ij"),axis=-1).reshape(-1,3)
            interior = np.interp(seed[:,2],cavity["z_m"],radii)
            seed = seed[np.linalg.norm(seed[:,:2],axis=1)<interior-1.8*spacing]
            count = min(len(seed),round(parameters["initial_volume_ml"]/(spacing**3*1e6)))
            if count<16:
                raise ValueError("The source liquid lacks a valid interior seed region")
            seed = seed[np.argsort(seed[:,2],kind="stable")][:count]
            seed[:,2] += cavity["local_floor_m"]
            observation=model.get("observations") or {}
            reference={key:observation[key] for key in ("transfer_confirmed","transferred_volume_ml","note") if key in observation}
            records.append({"name":name,"kind":mode,"initial_local_xyz":seed.tolist(),"parameters":parameters,
                            "vessels":vessels,"volume_ml":count*spacing**3*1e6,
                            "color":asset.get("display_rgb",[.28,.65,.82]),
                            "floor_z_m":float(asset_bounds(assets[supports[name]])[1][2])}
                           | ({"source_transfer_observation":reference} if reference else {}) | (fluid_discretization or {}))
        else:
            raise ValueError(f"Scene particle asset has unsupported kind {mode}")
        if prior := asset.get("material_prior"):
            records[-1]["material_prior"] = prior
    write_json(folder/"particle-scene.json",{"particles":records})
