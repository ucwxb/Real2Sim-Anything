"""Measure geometry and run controlled cloth and liquid A/B probes before scene qualification."""
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from r2s_newton import host
from r2s_newton.contract import digest
from .physics_modeling import kind
from .pipeline import read
from .provider import save
from .sam_embodiedgen import file_digest
from .usd_assets import asset_bounds
from .usd_visual_assets import cup_opening_height


def centered_pca(mesh):
    vertices = np.asarray(mesh.vertices)
    centered = vertices-vertices.mean(axis=0)
    _,_,axes = np.linalg.svd(centered,full_matrices=False)
    return centered @ axes.T


def cloth_inputs(root, name, asset):
    model = asset["physics"]
    vertices = np.asarray(model["vertices_m"],dtype=float)
    vertices = vertices-vertices.mean(axis=0)
    radius = model["parameters"]["particle_radius_m"]
    faces = np.asarray(model["triangles"],dtype=np.int32)
    baseline = vertices.copy()
    baseline[:,2] += radius-vertices[:,2].min()
    params = model["parameters"]
    parameters = [params[key] for key in ("areal_density_kg_m2","stretch","bend","damping","particle_radius_m")]
    corner = np.argmax(vertices[:,0]+vertices[:,1])
    shared = {"cloth_faces":faces,"parameters":np.asarray(parameters),"corner":np.asarray(corner)}
    arms = {"procedural":shared|{"cloth_vertices":baseline}}
    mesh = root/"meshes"/(name+".glb")
    evidence = {"method":"Newton VBD with the same material and procedural landmark topology. Prescribed 80 mm corner lift over a horizontal support."}
    if not mesh.is_file():
        return arms,evidence|{"tool_geometry_status":"no_masked_mesh"}
    generated = trimesh.load_scene(mesh,process=False).to_mesh()
    points = centered_pca(generated)
    extent = np.ptp(points,axis=0)
    evidence.update(tool_raw_extent_ratio=(extent/extent[0]).tolist(),tool_raw_watertight=bool(generated.is_watertight),
                    tool_source_mesh_sha256=file_digest(mesh))
    if extent[2] > .25*min(extent[:2]) or min(extent[:2])<=1.e-6:
        return arms,evidence|{"tool_geometry_status":"candidate_has_no_identifiable_thin_rest_surface"}
    span = np.ptp(vertices[:,:2],axis=0)
    horizontal = np.argsort(-span)
    points[:,:2] = (points[:,:2]-points[:,:2].min(0))/extent[:2] * span[horizontal] + vertices[:,horizontal].min(0)
    _,near = cKDTree(points[:,:2]).query(vertices[:,horizontal],k=min(12,len(points)))
    mid = np.median(points[near,2],axis=1)
    change = (mid-np.median(mid))*(span[horizontal][0]/extent[0])
    fitted = vertices.copy()
    fitted[:,2] += np.clip(change,-.012,.012)
    fitted[:,2] += radius-fitted[:,2].min()
    arms["embodiedgen"] = shared|{"cloth_vertices":fitted}
    if generated.visual.defined:
        visual = generated.visual.to_color() if generated.visual.kind=="texture" else generated.visual
        colors = np.asarray(visual.vertex_colors)[:,:3]
        arms["embodiedgen"]["vertex_rgb"] = np.median(colors[near],axis=1)/255
    evidence["tool_geometry_status"] = "rest_surface_adapted_to_source_scale"
    evidence["adapted_surface_delta_mm"] = float(np.max(np.abs(fitted-baseline))*1000)
    return arms,evidence


def vessel_shell(z, outer, thickness):
    """Create an open-mouth thick shell with continuous watertight wall faces."""
    count = 48
    angles = np.linspace(0,2*np.pi,count,endpoint=False)
    direction = np.stack((np.cos(angles),np.sin(angles)),axis=1)
    inner = np.maximum(outer-thickness,thickness)
    inner_z = z.copy()
    inner_z[0] = thickness
    rings = np.r_[np.column_stack((outer,z)),np.column_stack((inner[::-1],inner_z[::-1]))]
    vertices = np.concatenate([np.column_stack((direction*r,np.full(count,h))) for r,h in rings])
    faces = []
    for ring in range(len(rings)-1):
        for i in range(count):
            a,b = ring*count+i,ring*count+(i+1)%count
            faces.extend(((a,b,a+count),(b,b+count,a+count)))
    low_cap,high_cap = len(vertices),len(vertices)+1
    vertices = np.vstack((vertices,[0,0,0],[0,0,inner_z[0]]))
    for i in range(count):
        following = (i+1)%count
        final = (len(rings)-1)*count
        faces.extend(((i,low_cap,following),(final+i,final+following,high_cap)))
    mesh = trimesh.Trimesh(vertices=vertices,faces=np.asarray(faces),process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:
        raise ValueError("Vessel walls failed closed-shell orientation or containment checks")
    return np.asarray(mesh.vertices),np.asarray(mesh.faces,dtype=np.int32),inner


def vessel_profile(asset, raw, *, bottle):
    low,high = asset_bounds(asset|{"position_m":[0,0,0],"rotation_rad":[0,0,0]})
    height = high[2]-low[2]
    radius = min((high-low)[:2])/2
    z = np.linspace(0,height,25)
    fraction = z/height
    if raw is None:
        outer = np.zeros_like(z)
        level = z+low[2]
        for part in asset["parts"]:
            size = np.asarray(part["size"])
            offset = np.asarray(part["offset_m"])
            if part["shape"]=="box":
                signs = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
                corners = np.column_stack((signs*size[:2],np.zeros(4)))
                corners = Rotation.from_euler("XYZ",part["rotation_rad"]).apply(corners)+offset
                extent = float(np.linalg.norm(corners[:,:2],axis=1).max())
                profile = np.full_like(z,extent)
            elif part["shape"]=="cylinder":
                extent = float(np.linalg.norm(offset[:2])+size[0])
                size = size[[0,0,1]]
                profile = np.full_like(z,extent)
            elif part["shape"]=="ellipsoid" and bottle:
                profile = np.linalg.norm(offset[:2])+max(size[:2])*np.sqrt(
                    np.maximum(0,1-((level-offset[2])/size[2])**2))
            else:
                continue # Exclude handles and applied decoration from the cavity.
            hit = abs(level-offset[2])<=size[2]+1.e-9
            outer = np.maximum(outer,np.where(hit,profile,0))
        existing = outer>0
        if existing.sum()<3:
            raise ValueError("Procedural geometry lacks a measurable wall profile")
        outer = np.interp(z,z[existing],outer[existing])
    else:
        points = np.asarray(raw.vertices)
        y = points[:,1]
        y = (y-y.min())/np.ptp(y)
        horizontal = points[:,[0,2]]
        r = np.linalg.norm(horizontal-np.median(horizontal,axis=0),axis=1)
        zs,rs = [],[]
        for index in range(25):
            here = np.abs(y-fraction[index])<=.032
            if here.sum()>=4:
                zs.append(fraction[index])
                rs.append(np.quantile(r[here],.77))
        if len(zs)<12 or max(rs)<=0:
            raise ValueError("Insufficient generated vessel cross sections")
        outer = radius*np.clip(np.interp(fraction,zs,rs)/max(rs),.18,1.10)
    thickness = min(.0025,radius*.12,height/50.)
    vertices,faces,inner = vessel_shell(z,outer,thickness)
    opening = cup_opening_height(vertices,faces)
    receipt = {"height_mm":float(height*1000),"rim_internal_diameter_mm":float(2000*inner[-1]),
               "capacity_ml":float(1.e6*np.trapz(np.pi*inner**2,z)),
               "engine_collision_shell_is_open":opening is not None and opening<.15}
    return vertices,faces,z,inner,receipt


def fluid_inputs(root, name, asset, inventory):
    model = asset["physics"]
    src,recv = model["container"],model["receiver"]
    geometry = {}
    evidence = {"method":"Newton implicit MPM with matched water parameters and an identical prescribed 125-degree tilt. "
                         "Collision shells reconstructed from radial profiles in calibrated metric bounds. "
                         "Pour and spill are diagnostic and do not establish the episode's physical accuracy.",
                "container":src,"receiver":recv}
    for arm in ("procedural","embodiedgen"):
        profiles = []
        for name in (src,recv):
            path = root/"meshes"/(name+".glb")
            if arm=="embodiedgen" and not path.is_file():
                break
            raw = trimesh.load_scene(path,process=False).to_mesh() if arm=="embodiedgen" else None
            try:
                profiles.append(vessel_profile(inventory[name],raw,bottle="bottle" in name))
            except ValueError as exc:
                evidence[f"{arm}_{name}_failure"] = str(exc)
                break
        if len(profiles)==2:
            geometry[arm] = profiles
            evidence[arm+"_vessels"] = {n:row[-1] for n,row in zip((src,recv),profiles)}
    if not geometry:
        return {},evidence
    if "procedural" not in geometry:
        raise ValueError("Procedural fluid asset could not produce a valid comparison shell")
    reference,receiver = geometry["procedural"]
    height = reference[2][-1]
    receiver_height = receiver[2][-1]
    spacing = float(np.clip(model["parameters"]["particle_spacing_m"],.003,.005))
    location = np.asarray([0,0,receiver_height+.63*height+.04])
    receiver_x = .82*height
    initial_volume = min(float(model["parameters"]["initial_volume_ml"]),30)
    candidates = np.arange(-max(reference[3]),max(reference[3])+spacing,spacing)
    vertical = np.arange(2*spacing,min(.40*height,.085),spacing)
    local = np.stack(np.meshgrid(candidates,candidates,vertical,indexing="ij"),axis=-1).reshape(-1,3)
    for profiles in geometry.values():
        profile = profiles[0]
        radius = np.interp(local[:,2],profile[2],profile[3])
        local = local[np.linalg.norm(local[:,:2],axis=1)<radius-1.6*spacing]
    count = min(len(local),int(initial_volume/1.e6/spacing**3))
    if count<16:
        return {},evidence|{"probe_status":"no_shared_seed_volume","shared_seed_particles":count}
    local = local[np.argsort(local[:,2],kind="stable")][:count]
    params = model["parameters"]
    evidence["seed_volume_ml"] = float(count*spacing**3*1.e6)
    evidence["first_attempt"] = {"voxel_size_m":2*spacing,"rest_seconds":.25,"source_cavity_margin_m":1.6*spacing}
    arms = {}
    for arm,(vessel,target) in geometry.items():
        arms[arm] = {"source_vertices":vessel[0],"source_faces":vessel[1],
                     "vessel_location":location,"receiver_vertices":target[0]+[receiver_x,0,0],
                     "receiver_faces":target[1],"seed":local+location,
                     "parameters":np.array([spacing,params["density_kg_m3"],params["viscosity_pa_s"]]),
                     "source_z":vessel[2],"source_r":vessel[3],"receiver_z":target[2],"receiver_r":target[3],
                     "receiver_x":np.asarray(receiver_x)}
    return arms,evidence


def measure(path, mode, inputs):
    with np.load(path,allow_pickle=False) as archive:
        data = {key:archive[key] for key in archive.files}
    points = data["positions"]
    if mode=="deformable":
        edges = np.unique(np.sort(data["faces"][:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        lengths = np.linalg.norm(points[:,edges[:,0]]-points[:,edges[:,1]],axis=-1)
        return {"max_p95_edge_strain":float(np.max(np.quantile(abs(lengths/lengths[0]-1),.95,axis=1))),
                "min_support_z_mm":float(points[:,:,2].min()*1000),
                "peak_z_mm":float(points[:,:,2].max()*1000),
                "end_p95_height_mm":float(np.quantile(points[-1,:,2],.95)*1000)}
    pose = data["vessel_poses"]
    local_src = np.array([Rotation.from_quat(row[3:]).inv().apply(xyz-row[:3]) for xyz,row in zip(points,pose)])
    local_recv = points-np.array([inputs["receiver_x"].item(),0,0])

    def in_cavity(local,z,r):
        return ((local[:,:,2]>=0)&(local[:,:,2]<z[-1])
                &(np.linalg.norm(local[:,:,:2],axis=2)<np.interp(local[:,:,2],z,r)))

    source = in_cavity(local_src,inputs["source_z"],inputs["source_r"])
    receiver = in_cavity(local_recv,inputs["receiver_z"],inputs["receiver_r"])&~source
    spill = ~source&~receiver&(points[:,:,2]<2*inputs["parameters"][0])
    flight = ~(source|receiver|spill)
    factor = inputs["parameters"][0]**3*1.e6
    return {"retained_after_rest_fraction":float(source[7].mean()),
            "min_world_height_m":float(points[:,:,2].min()),
            "terminal_ml":{"source":float(source[-1].sum()*factor),"receiver":float(receiver[-1].sum()*factor),
                           "spill":float(spill[-1].sum()*factor),"in_flight":float(flight[-1].sum()*factor)}}


def run_probe(folder, mode):
    script = Path(__file__).resolve().parents[1] / "particle_asset_probe.py"
    pins = "/isaac-sim/exts/isaacsim.pip.newton/pip_prebundle:/isaac-sim/extscache/omni.warp.core-1.13.0+lx64"
    with host.queued_gpu(folder,1800) as gpu:
        command = ["/diagnostic/particle_asset_probe.py",mode,"/output"]
        mounts = [*host.bind(script,"/diagnostic/particle_asset_probe.py"),*host.bind(folder,"/output",readonly=False),*host.cache_mounts("/cache/")]
        status = host.run_container(host.image_id(),"/isaac-sim/python.sh",command,folder/"probe.log",1800,
                                    mounts=mounts,gpu=gpu,env={"PYTHONPATH":pins,"WARP_CACHE_PATH":"/cache/warp",
                                                               "PYTHONDONTWRITEBYTECODE":"1","HOME":"/tmp"})
    if status:
        raise RuntimeError(f"Newton particle probe exited {status}. See {folder/'probe.log'}")


def evaluate_probe(root, name, mode, source, arms):
    backend = Path(__file__).parents[1]/"particle_asset_probe.py"
    key = digest({"kind":mode,"geometry":{arm:{k:v.tolist() for k,v in fields.items()} for arm,fields in arms.items()},
                  "source":source["trajectory_sha256"],"solver_driver_sha256":file_digest(backend)})[:16]
    folder = root/"particle-probes"/name/key
    folder.mkdir(parents=True,exist_ok=True)
    for arm,inputs in arms.items():
        destination = folder/(arm+".npz")
        if not destination.is_file():
            temporary = folder/(arm+".tmp.npz")
            np.savez_compressed(temporary,**inputs)
            os.replace(temporary,destination)
    if arms and any(not (folder/(arm+"-trace.npz")).is_file() for arm in arms):
        run_probe(folder,mode)
    metrics = {arm:measure(folder/(arm+"-trace.npz"),mode,inputs) for arm,inputs in arms.items()}
    return folder,metrics


def reviewed_fluid_input(root, evidence, arms):
    """Use GPT's validated vessel decisions while preserving the common fluid and motion."""
    review = root/"visual-review.json"
    if not review.is_file() or arms.keys()!={"procedural","embodiedgen"}:
        return None
    decisions = read(review)["assets"]
    source,receiver = evidence["container"],evidence["receiver"]
    accepted = {name for name in (source,receiver) if decisions.get(name,{}).get("mode")=="mesh"}
    if len(accepted)!=1:
        return None
    old,new = arms["procedural"],arms["embodiedgen"]
    region = "source_" if source in accepted else "receiver_"
    return old | {key:value for key,value in new.items() if key.startswith(region)}


def compare(procedural, root, source, assets, *, targets=None):
    candidates = {}
    for name,asset in assets.items():
        mode = kind(asset)
        if mode not in ("fluid","deformable") or targets and name not in targets:
            continue
        arms,evidence = cloth_inputs(root,name,asset) if mode=="deformable" else fluid_inputs(root,name,asset,assets)
        folder,metrics = evaluate_probe(root,name,mode,source,arms)
        selected_inputs = arms
        if mode=="fluid" and metrics:
            retained = min(row["retained_after_rest_fraction"] for row in metrics.values())
            if retained<.98:
                evidence["initial_probe"] = {"directory":str(folder),"metrics":metrics}
                finer = {arm:inputs|{"voxel_size":np.array(float(inputs["parameters"][0]*1.5))}
                         for arm,inputs in arms.items()}
                revised,revised_metrics = evaluate_probe(root,name,mode,source,finer)
                revised_retained = min(row["retained_after_rest_fraction"] for row in revised_metrics.values())
                evidence["resolution_recheck"] = {"directory":str(revised),"metrics":revised_metrics}
                if revised_retained>retained:
                    folder,metrics = revised,revised_metrics
                    selected_inputs = finer
            evidence["hydrostatic_gate_passed"] = all(row["retained_after_rest_fraction"]>=.98 for row in metrics.values())
            initial = metrics.get("procedural",{}).get("terminal_ml",{}).get("receiver")
            generated = metrics.get("embodiedgen",{}).get("terminal_ml",{}).get("receiver")
            if evidence["hydrostatic_gate_passed"] and initial is not None and generated is not None and generated<initial:
                correction = reviewed_fluid_input(root,evidence,selected_inputs)
                if correction is not None:
                    reviewed,final_checks = evaluate_probe(root,name,mode,source,{"reviewed":correction})
                    evidence["reviewed_vessel_repair"] = {"directory":str(reviewed),"same_trial_conditions":True}
                    metrics.update(final_checks)
        checks = read(procedural/"source_checks.json").get("physical",[])
        row = {"kind":mode,"status":"diagnostic","evidence":evidence,"metrics":metrics,
               "probe_directory":str(folder),"source_frozen_checks":[check for check in checks if check["body"]==name]}
        save(folder/"report.json",row)
        candidates[name] = row
    return {"status":"particle_diagnostics","coupled_source_replay_verified":False,"assets":candidates}
