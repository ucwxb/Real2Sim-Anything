"""Bake source-aligned textile shading without changing the rest mesh."""
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt

from r2s_newton.contract import read_json, write_json
from .cloth_reconstruction import lift, project, source_camera
from .sam_embodiedgen import file_digest


def measured_stripes(photo, view, review, plane_z):
    peaks=np.asarray(review["cream_peak_rows_px"],dtype=int)
    column=review["sample_column_px"]
    if len(peaks)<5 or (np.diff(peaks)<3).any():
        raise ValueError("Record five or more consecutive visible cream stripes")
    match=lift(np.asarray(review["same_stripe_points_px"]),view,plane_z)
    tangent=match[1,:2]-match[0,:2]
    normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
    locations=lift(np.c_[np.full(len(peaks),column),peaks],view,plane_z)[:,:2]@normal
    pitch=float(np.median(np.abs(np.diff(locations))))
    if not .002<=pitch<=.035 or not np.isfinite(normal).all():
        raise ValueError("Stripe pitch or direction is inconsistent with the calibrated cloth plane")
    lows=(peaks[1:]+peaks[:-1])//2
    return {"axis_xy":normal.tolist(),"pitch_m":pitch,"phase_m":float(np.median(
                locations-locations[0]-np.rint((locations-locations[0])/pitch)*pitch)+locations[0]),
            "cream_rgb":np.median(photo[peaks,column],axis=0).tolist(),
            "yellow_rgb":np.median(photo[lows,column],axis=0).tolist()}


def bake_terry(output, rest, optics, rgb, mask, *, gain=2.25, resolution=768, stripes=None):
    if rgb.shape[:2]!=mask.shape or rgb.ndim!=3 or rgb.shape[-1]!=3:
        raise ValueError("Cloth reference and its mask must share the source image grid")
    valid = cv2.erode((mask>0).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    if valid.sum()<100 or not .5<=gain<=3.:
        raise ValueError("A visible, calibrated textile reference and a bounded color gain are required")
    rest = np.asarray(rest)
    lo = rest[:,:2].min(0)
    spans = np.ptp(rest[:,:2],axis=0)
    if np.any(spans<=0.):
        raise ValueError("Cloth needs a nondegenerate horizontal rest surface")
    nx,ny = np.maximum(128,np.round(resolution*spans/spans.max()).astype(int))
    grid_x,grid_y = np.meshgrid(np.linspace(lo[0],lo[0]+spans[0],nx),
                                np.linspace(lo[1]+spans[1],lo[1],ny))
    world = np.c_[grid_x.ravel(),grid_y.ravel(),np.full(nx*ny,np.median(rest[:,2]))]
    uv = project(world,optics).reshape(ny,nx,2).astype(np.float32)
    image = rgb.astype(np.float32)/255.
    # Reject cold edge samples when the reviewed textile is warm. They usually
    # come from the metal support bleeding into the video mask.
    photo_lab = cv2.cvtColor(image,cv2.COLOR_RGB2Lab)
    hue_floor = float(max(0.,np.quantile(photo_lab[...,2][valid],.10)*.6))
    clean = valid & (photo_lab[...,2]>=hue_floor)
    if clean.sum()>=.8*valid.sum():
        valid = clean
    linear = np.where(image<=.04045,image/12.92,((image+.055)/1.055)**2.4)
    lum = linear @ np.array([.2126,.7152,.0722],dtype=np.float32)
    blur = lambda a:cv2.GaussianBlur(a,(0,0),7)
    # Remove part of the broad baked shadow; preserve smaller tonal changes and the stripe boundaries.
    local = blur(lum*valid)/np.maximum(blur(valid.astype(np.float32)),1.e-4)
    flat = np.clip((np.median(lum[valid])/np.maximum(local,.025))**.62,.78,1.52)
    linear = (linear*.93+lum[...,None]*.07)*(flat*gain)[...,None]
    nearest = distance_transform_edt(~valid,return_distances=False,return_indices=True)
    padded = linear[tuple(nearest)]
    base = cv2.remap(padded,uv[...,0],uv[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if stripes is not None:
        sx,sy=stripes["axis_xy"]
        phase=(grid_x*sx+grid_y*sy-stripes["phase_m"])/stripes["pitch_m"]
        continuous=np.abs(phase-np.round(phase))
        cream=np.clip((.205-continuous)/.08+.5,0.,1.)
        colors=np.array([stripes["yellow_rgb"],stripes["cream_rgb"]],dtype=np.float32)/255.
        colors=np.where(colors<=.04045,colors/12.92,((colors+.055)/1.055)**2.4)*gain
        repeated=colors[0]+cream[...,None]*(colors[1]-colors[0])
        # Keep a little of the overview's tonal variation, without painting in its large shadows.
        base=.93*repeated+.07*base

    # Low relief models the unresolved loops, not geometry measured from the video.
    rng = np.random.default_rng(408)
    detail = rng.normal(size=(ny,nx)).astype(np.float32)
    detail = cv2.GaussianBlur(detail,(0,0),1.15)
    detail /= max(float(detail.std()),1.e-6)
    pitch = .004
    phase_x = 2*np.pi*(grid_x-lo[0])/pitch
    phase_y = 2*np.pi*(grid_y-lo[1])/pitch
    loop = np.sin(phase_x+.45*np.sin(phase_y))*np.cos(phase_y*.72)
    bump = .55*loop+.45*detail
    dy,dx = np.gradient(bump)
    normal = np.stack((-dx*.34,-dy*.34,np.ones_like(dx)),axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    base = np.clip(base*(1.+.028*np.clip(bump,-2,2))[...,None],0.,1.)
    color = np.where(base<=.0031308,12.92*base,1.055*base**(1/2.4)-.055)
    roughness = np.clip(.86+.035*bump,.74,.97)
    folder = Path(output)
    folder.mkdir(parents=True,exist_ok=True)
    for filename,data in (("albedo.png",color[...,::-1]),("normal.png",.5*(normal[...,::-1]+1)),
                          ("roughness.png",roughness)):
        if not cv2.imwrite(str(folder/filename),np.rint(255*data[::-1]).astype(np.uint8)):
            raise OSError(f"Could not write cloth material map {filename}")
    write_json(folder/"material.json",{"schema":"terry_uv_v1","origin_xy_m":lo.tolist(),
               "span_xy_m":spans.tolist(),"base_color_gain":gain,"lab_b_sample_floor":hue_floor,
               "detail":"synthetic terry normal and roughness","measured_stripes":stripes})


def bake_brushed_pile(output, rest, optics, rgb, mask, *, base_rgb, resolution=1024):
    """Project visible textile detail onto the rest surface and add matte short pile."""
    rest = np.asarray(rest, dtype=float)
    base = np.asarray(base_rgb, dtype=float)
    if (rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(rest).all()
            or rgb.shape != (*mask.shape, 3) or base.shape != (3,)
            or not np.isfinite(base).all() or (base < 0).any() or (base > 255).any()):
        raise ValueError("Brushed pile needs a calibrated textile image and a valid base color")
    origin = rest[:, :2].min(0)
    span = np.ptp(rest[:, :2], axis=0)
    if (span <= 0).any():
        raise ValueError("Brushed pile needs a nondegenerate rest surface")
    width, height = np.maximum(128, np.rint(resolution * span / span.max()).astype(int))
    x, y = np.meshgrid(np.linspace(origin[0], origin[0] + span[0], width),
                       np.linspace(origin[1], origin[1] + span[1], height))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, np.median(rest[:, 2]))))
    uv = project(points, optics).reshape(height, width, 2).astype(np.float32)
    visible = cv2.erode((mask > 0).astype(np.uint8), np.ones((11, 11), dtype=np.uint8))
    if visible.sum() < 100:
        raise ValueError("Insufficient unobscured pile in the source image")
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(luma * visible, (0, 0), 7)
    weight = cv2.GaussianBlur(visible.astype(np.float32), (0, 0), 7)
    residual = np.clip(luma - blurred / np.maximum(weight, .01), -13., 13.) * visible
    fade = np.minimum(1., cv2.distanceTransform(visible, cv2.DIST_L2, 5) / 18.)
    # Fade source detail before occlusion boundaries and edges. Nearest-pixel fill
    # can pull shadows or hardware several centimeters along the cloth edge.
    detail = cv2.remap(residual * fade, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    rng = np.random.default_rng(7844)
    noise = rng.normal(size=(height, width)).astype(np.float32)
    tuft = cv2.GaussianBlur(noise, (0, 0), .72, 1.85)
    tuft /= max(float(tuft.std()), 1.e-6)
    nap = cv2.GaussianBlur(noise, (0, 0), 3.8, 11.)
    nap /= max(float(nap.std()), 1.e-6)
    relief = np.clip(.68 * tuft + .32 * nap, -2.5, 2.5)
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx * .22, -dy * .22, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    albedo = np.clip(base + (.72 * detail + 3.5 * relief)[..., None], 0, 255)
    roughness = np.clip(.92 + .024 * relief, .85, .98)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    textures = {"albedo.png": albedo[..., ::-1], "normal.png": 127.5 * (1 + normal[..., ::-1]),
                "roughness.png": 255 * roughness}
    for name, pixels in textures.items():
        if not cv2.imwrite(str(folder / name), np.rint(pixels[::-1]).astype(np.uint8)):
            raise OSError(f"Could not write pile texture {name}")
    write_json(folder / "material.json", {
        "schema": "terry_uv_v1", "origin_xy_m": origin.tolist(), "span_xy_m": span.tolist(),
        "profile": "short_pile", "base_rgb_srgb": base.tolist(),
        "detail": "source microcontrast and synthetic short-pile normal and roughness",
    })


def export_rest_usd(output, fit, material_dir):
    """Write the editable rest mesh, with portable references to its baked textures."""
    import os

    from pxr import Gf, Sdf, Usd, UsdGeom
    from r2s_newton.cloth_material import bind_terry

    points, faces = np.asarray(fit["xyz_m"]), np.asarray(fit["faces"])
    output = output.resolve()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    mesh = UsdGeom.Mesh.Define(stage,"/Cloth")
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    stage.SetDefaultPrim(mesh.GetPrim())
    bind_terry(stage,mesh,points,material_dir)
    for shader in stage.Traverse():
        attr = shader.GetAttribute("inputs:file")
        if attr:
            path = os.path.relpath(attr.Get().path,output.parent)
            attr.Set(Sdf.AssetPath("./"+path))
    if not stage.GetRootLayer().Export(str(output)):
        raise OSError(f"Could not export cloth USD to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit",type=Path,help="Approved cloth-source-fit JSON")
    p.add_argument("calibration",type=Path,help="Recorded camera calibration JSON")
    p.add_argument("episode",type=Path,help="Acquired DROID episode folder")
    p.add_argument("output",type=Path,help="Destination for the textile material pack")
    p.add_argument("--gain",type=float,default=2.25)
    pattern = p.add_mutually_exclusive_group()
    pattern.add_argument("--stripe-reference",type=Path,help="Reviewed close-up with matching stripe pixel landmarks")
    pattern.add_argument("--short-pile-rgb", type=float, nargs=3, metavar=("R", "G", "B"),
                         help="Render-calibrated sRGB base color (0–255) for a matte short-pile textile")
    p.add_argument("--usd-output",type=Path,help="Also export the editable rest mesh with its source material")
    args=p.parse_args()
    directory = args.fit.parent
    fit,calibrated = read_json(args.fit),read_json(args.calibration)
    anchor = read_json(directory/"observations.json")["anchor"]
    prompt = read_json(directory/"mask-prompts.json")[anchor]
    receipt = read_json(directory/"masks"/f"{anchor}.json")
    image_path = directory/prompt["image"]
    raw = args.episode/"raw-calibration/trajectory.h5"
    if (file_digest(raw)!=calibrated["raw_sources"]["trajectory.h5"]["sha256"] or
            receipt["status"]!="segmented" or receipt["frame"]!=prompt["frame"]
            or receipt["view"]!=prompt["view"] or file_digest(image_path)!=receipt["frame_sha256"]):
        raise ValueError("Cloth material requires the original source fit image and camera poses")
    mask_path = directory/"masks"/f"{anchor}-source-mask.png"
    photo = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
    if photo is None or mask is None:
        raise ValueError("Missing source cloth image or foreground mask")
    with h5py.File(raw) as tracks:
        view = source_camera(calibrated["cameras"][prompt["view"]],tracks,prompt["frame"],photo.shape)
    stripes=None
    provenance={"view":prompt["view"],"frame":prompt["frame"],
               "image_sha256":file_digest(image_path),"mask_sha256":file_digest(mask_path),
               "rest_fit_sha256":file_digest(args.fit)}
    if args.stripe_reference:
        ref=read_json(args.stripe_reference)
        key=f'{ref["view"]}-{ref["frame"]:03d}'
        observed=read_json(directory/"masks"/f"{key}.json")
        closeup=directory/observed["image"]
        if observed["status"]!="segmented" or file_digest(closeup)!=observed["frame_sha256"]:
            raise ValueError("Stripe reference does not match the reviewed source artifact")
        closeup_photo=cv2.imread(str(closeup))
        if closeup_photo is None:
            raise ValueError("Missing cloth stripe reference image")
        with h5py.File(raw) as tracks:
            near=source_camera(calibrated["cameras"][ref["view"]],tracks,ref["frame"],closeup_photo.shape)
        support=fit["support"]
        stripes=measured_stripes(cv2.cvtColor(closeup_photo,cv2.COLOR_BGR2RGB),near,ref,
                                 support["center_m"][2]+support["half_size_m"][2])
        provenance["stripe_reference"]={"view":ref["view"],"frame":ref["frame"],
                                         "image_sha256":observed["frame_sha256"]}
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    rest = np.asarray(fit["xyz_m"])
    if args.short_pile_rgb is not None:
        bake_brushed_pile(args.output, rest, view, rgb, mask, base_rgb=args.short_pile_rgb)
        provenance["appearance_prior"] = "matte short pile"
    else:
        bake_terry(args.output, rest, view, rgb, mask, gain=args.gain, stripes=stripes)
    write_json(args.output/"source-provenance.json",provenance)
    if args.usd_output:
        export_rest_usd(args.usd_output,fit,args.output)


if __name__=="__main__":
    main()
