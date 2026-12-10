"""Turn source clips and a metric asset inventory into reviewed EmbodiedGen bindings."""
import io
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import trimesh

from r2s_newton import host
from . import provider
from .physics_modeling import kind
from .pipeline import cached, read
from .sam_embodiedgen import file_digest
from .sources import sheet
from .usd_visual_assets import cup_opening_height, fitted_vertices
from .visual_review import review_visual_assets


def source_masks(root, source, plan):
    assets = {row["id"]:row for row in plan["assets"]}
    frames = np.linspace(0,source["frames"]-1,12,dtype=int)
    allowed_frames = set(frames.tolist())
    videos = source["videos"]

    def validate(result):
        boxes = result.get("assets")
        if not isinstance(boxes,dict) or boxes.keys()!=assets.keys():
            raise ValueError("Return one crop choice for every supplied asset ID")
        for name,row in boxes.items():
            if row is None:
                continue
            values = row.get("box",[])
            if (row.get("view") not in videos or row.get("frame") not in allowed_frames
                    or type(row.get("frame")) is not int or len(values)!=4
                    or not all(type(value) in (int,float) and 0<=value<=1 for value in values)
                    or not values[0]+.008<values[2] or not values[1]+.008<values[3]
                    or not isinstance(row.get("prompt"),str)):
                raise ValueError(f"Invalid source crop for {name}")

    def locate(error):
        images = {key:sheet(path,frames) for key,path in videos.items()}
        return provider.request(root,"assets",
            "Select a useful source crop of each named rigid or particle asset for SAM segmentation. "
            "Prefer the most complete unobstructed view. For cloth favor the most spread-out visible state. "
            "For a transparent vessel favor the rim, outer walls and base in one view. Do not include robot or "
            "neighboring objects. Return JSON {assets:{id:{view,frame,box:[xmin,ymin,xmax,ymax],prompt}}}. "
            "The box is normalized within one numbered tile, not the montage. Use null for an asset that is "
            "fully occluded or not visually separable, such as a liquid behind an opaque vessel. "
            f"Views: {list(videos)}. Inventory: {assets}. Validation feedback: {error}",images,asset="source_crop_selection")

    selected = cached(root/"visual-source-crops.json",locate,validate,attempts=2)
    folder = root/"asset-candidates"
    folder.mkdir(exist_ok=True)
    provider.save(folder/"source-crops.json",selected)
    manifest = {}
    decoded = {}
    for name,row in selected["assets"].items():
        if row is None:
            continue
        view,frame = row["view"],row["frame"]
        key = view,frame
        filename = f"{view}-{frame:06}.png"
        if key not in decoded:
            cap = cv2.VideoCapture(str(videos[view]),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image = cap.read()
            finally:
                cap.release()
            if not ok or not cv2.imwrite(str(folder/filename),image):
                raise ValueError(f"Failed to extract {view} frame {frame}")
            decoded[key] = image.shape[:2]
        height,width = decoded[key]
        box = [int(round(value*scale)) for value,scale in zip(row["box"],(width,height,width,height))]
        manifest[name] = row | {"box":box,"image":filename}
    path = folder/"masks.json"
    provider.save(path,manifest)
    return path


def run_models(root, manifest, runtime):
    folder = manifest.parent
    masks,meshes = folder/"masks",folder/"raw-meshes"
    masks.mkdir(exist_ok=True)
    meshes.mkdir(exist_ok=True)
    wanted = read(manifest)
    if not wanted:
        return masks,meshes
    def valid_mask(name):
        receipt = masks/(name+".json")
        image = masks/(name+".png")
        if not receipt.is_file():
            return False
        record = read(receipt)
        return (all(record.get(key)==value for key,value in wanted[name].items())
                and record["frame_sha256"]==file_digest(manifest.parent/wanted[name]["image"])
                and (record.get("status")=="no_mask" or image.is_file() and record["rgba_sha256"]==file_digest(image)))

    missing_masks = {name:row for name,row in wanted.items() if not valid_mask(name)}
    def valid_mesh(image):
        mesh = meshes/(image.stem+".glb")
        receipt = mesh.with_suffix(".json")
        if not mesh.is_file() or not receipt.is_file():
            return False
        evidence = read(receipt)
        return evidence["input_sha256"]==file_digest(image) and evidence["mesh_sha256"]==file_digest(mesh)

    if not missing_masks and all(valid_mesh(masks/(name+".png")) for name in wanted if (masks/(name+".png")).is_file()):
        return masks,meshes
    with host.queued_gpu(folder,runtime["gpu_wait_seconds"]) as gpu:
        paths = os.pathsep.join([str(Path.cwd()),*runtime["python_path"]])
        env = os.environ | {"CUDA_VISIBLE_DEVICES":gpu,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
                            "PYTHONPATH":paths,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        for script,arguments in (
            ("segment",[str(manifest),str(masks),"--weights",runtime["sam_weights"]]),
            ("generate",None),
        ):
            if script=="segment":
                if not missing_masks:
                    continue
                pending_manifest = folder/"masks-pending.json"
                provider.save(pending_manifest,missing_masks)
                arguments[0] = str(pending_manifest)
            if script=="generate":
                pending = sorted(masks/(name+".png") for name in wanted if (masks/(name+".png")).is_file()
                                 and read(masks/(name+".json")).get("status")!="no_mask"
                                 and not valid_mesh(masks/(name+".png")))
                if not pending:
                    continue
                arguments = [str(meshes),*(str(path) for path in pending),"--model",runtime["embodied_model"]]
            python = [runtime["python"]]
            if script=="generate" and runtime.get("embodied_no_site"):
                python.append("-S")
            with (folder/(script+".log")).open("ab") as log:
                subprocess.run([*python,"-u","-m","r2s_newton.workflows.sam_embodiedgen",script,*arguments],
                               env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600,check=True)
    return masks,meshes


def mesh_preview(mesh, vertices):
    canvas = np.full((210,280,3),38,np.uint8)
    depth = np.array([1.5,-3.,2.2])
    depth /= np.linalg.norm(depth)
    horizontal = np.cross(depth,[0,0,1])
    horizontal /= np.linalg.norm(horizontal)
    centered = vertices-(vertices.max(0)+vertices.min(0))/2
    uv = centered @ np.stack([horizontal,-np.cross(horizontal,depth)],axis=1)
    uv = np.rint(uv/np.ptp(uv,axis=0).max()*182+[140,105]).astype(np.int32)
    faces = np.asarray(mesh.faces)
    rgb = mesh.visual.vertex_colors[faces,:3].mean(axis=1)
    for index in np.argsort((centered @ depth)[faces].mean(1)):
        cv2.fillConvexPoly(canvas,uv[faces[index]],rgb[index].tolist())
    return Image.fromarray(canvas)


def review_candidates(root, assets, raw, masks, hints):
    reviewed = root/"meshes"
    reviewed.mkdir(exist_ok=True)
    candidates, rows, bindings, evidence = {}, [], {}, {}
    for name,spec in assets.items():
        image,model = masks/(name+".png"),raw/(name+".glb")
        if not image.is_file() or not model.is_file():
            evidence[name] = {"status":"no_visible_candidate"}
            continue
        hint = hints.get(name,{})
        photo = Image.open(image).convert("RGBA")
        pixels = np.asarray(photo)
        rgb = np.median(pixels[pixels[:,:,3]>127,:3],axis=0)/255.
        linear = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        mesh = trimesh.load_scene(model,process=False).to_mesh()
        visual = mesh.visual.to_color() if mesh.visual.kind=="texture" else mesh.visual
        if len(mesh.faces)>36000:
            reduced = mesh.simplify_quadric_decimation(face_count=36000)
            reduced.visual.vertex_colors = visual.vertex_colors[cKDTree(mesh.vertices).query(reduced.vertices)[1]]
            mesh = reduced
        elif mesh.visual.kind=="texture":
            mesh.visual = visual
        if not mesh.visual.defined or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            evidence[name] = {"status":"invalid_generated_geometry","sha256":file_digest(model)}
            continue
        path = reviewed/(name+".glb")
        mesh.export(path)
        axis = hint.get("axis","bounds")
        rigid = kind(spec)=="rigid"
        allowed = rigid and hint.get("mesh_permitted",True)
        if rigid:
            positions = fitted_vertices(mesh,spec,axis)
        else:
            positions = np.asarray(mesh.vertices)
        if hint.get("open_cup"):
            opening = cup_opening_height(positions,np.asarray(mesh.faces))
            allowed = allowed and opening is not None and opening<.8
        candidates[name] = {"mesh_permitted":allowed,"kind":kind(spec),
                            "geometry_check":hint.get("reason","Candidate reviewed against the source crop and metric inventory")}
        evidence[name] = {"status":"generated","source_sha256":file_digest(image),"raw_mesh_sha256":file_digest(model),
                          "reviewed_mesh_sha256":file_digest(path),"linear_rgb":linear.tolist(),"faces":len(mesh.faces)}
        rows.append((name,photo.crop(photo.getchannel("A").getbbox()),mesh_preview(mesh,positions)))
    images = {}
    for index in range(0,len(rows),4):
        group = rows[index:index+4]
        canvas = Image.new("RGB",(880,len(group)*244),"#252630")
        draw = ImageDraw.Draw(canvas)
        for offset,(name,photo,preview) in enumerate(group):
            y = offset*244
            draw.text((10,y+7),name+"    Source mask",fill="white")
            draw.text((452,y+7),"EmbodiedGen candidate",fill="white")
            photo.thumbnail((418,209))
            canvas.paste(photo,((440-photo.width)//2,y+30),photo)
            canvas.paste(preview,(520,y+29))
        with io.BytesIO() as stream:
            canvas.save(stream,format="JPEG",quality=91)
            images[f"source_mesh_{index//4+1}"] = stream.getvalue()
    decisions = review_visual_assets(root,images,candidates) if candidates else {}
    for name,decision in decisions.items():
        evidence[name]["review"] = decision
        if kind(assets[name])!="rigid":
            continue
        hint = hints.get(name,{})
        if decision["mode"]=="mesh":
            bindings[name] = {k:hint[k] for k in ("open_cup","opacity","roughness") if k in hint}
            bindings[name].update(mode="mesh",axis=hint.get("axis","bounds"),file=f"meshes/{name}.glb",
                                  sha256=evidence[name]["reviewed_mesh_sha256"],rgb_gain=decision["rgb_gain"])
        else:
            rgb = np.clip(np.asarray(evidence[name]["linear_rgb"])*decision["rgb_gain"],0,1)
            bindings[name] = {"mode":"source_color","rgb":rgb.tolist(),"weight":.55}
    provider.save(root/"asset-candidate-evidence.json",evidence)
    provider.save(root/"visual-assets.json",bindings)
    return bindings


def selected_inventory(plan, names):
    if names is None:
        return plan
    selected = set(names)
    if not selected<=set(row["id"] for row in plan["assets"]):
        raise ValueError("Configured visual targets differ from the frozen asset inventory")
    return plan | {"assets":[row for row in plan["assets"] if row["id"] in selected]}


def prepare(root, source, runtime, hints, *, names=None):
    final = root/"visual-assets.json"
    if final.is_file():
        return read(final)
    plan = selected_inventory(read(root/"plan.json"),names)
    assets = {row["id"]:read(root/"assets"/(row["id"]+".json")) for row in plan["assets"]}
    manifest = source_masks(root,source,plan)
    masks,raw = run_models(root,manifest,runtime)
    return review_candidates(root,assets,raw,masks,hints)
