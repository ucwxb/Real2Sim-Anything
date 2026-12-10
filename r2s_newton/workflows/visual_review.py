"""Review source-bound generated meshes with a constrained, metered GPT edit."""

import json
import math

from . import provider
from .pipeline import cached


def review_visual_assets(root, sheet_images, candidates):
    """Allow a color correction or source-material fallback on each rigid asset."""
    def validate(value):
        if not isinstance(value.get("assets"), dict) or value["assets"].keys() != candidates.keys():
            raise ValueError("Return one decision for every candidate id")
        for name, item in value["assets"].items():
            if item["mode"] not in ("mesh", "source_color"):
                raise ValueError(f"Unsupported revision for {name}")
            if item["mode"] == "mesh" and not candidates[name]["mesh_permitted"]:
                raise ValueError(f"{name} requires the calibrated surface")
            gain = item["rgb_gain"]
            if (len(gain) != 3 or not all(type(x) in (int,float) and math.isfinite(x) and .65 <= x <= 1.45
                                         for x in gain)):
                raise ValueError(f"Invalid RGB gain for {name}")
            if not isinstance(item.get("reason"), str) or not item["reason"].strip():
                raise ValueError(f"Provide a source-grounded reason for {name}")
    def ask(feedback):
        return provider.request(root, "assets",
            "Compare the source crops and generated USD-aligned mesh previews. Review each named rigid asset once. "
            "Return JSON {assets:{id:{mode:'mesh'|'source_color',rgb_gain:[r,g,b],reason:string}}}. "
            "Select source_color for a wrong silhouette, missing thin features, fused occluders, or an unobserved "
            "support or group extent. This retains the calibrated surface and changes colors from the source mask. "
            "For a credible mesh, adjust RGB multipliers in [.65,1.45] only to fix an observed color error. Use "
            "[1,1,1] when there is no clear issue. Preserve all collision geometry, camera calibration and controls. "
            "The real view and virtual preview may have different camera and lighting, so prefer moderate corrections. "
            "Use source_color whenever mesh_permitted is false. Candidates: " + json.dumps(candidates)
            + "\nPrevious validation feedback: " + feedback,
            sheet_images, asset="scene_visual_review")
    return cached(root/"visual-review.json", ask, validate, attempts=2)["assets"]


def review_rendered(root, candidate, source, output, round_index):
    """Apply a single bounded material revision based on source-aligned rendering."""
    import numpy as np
    from .pipeline import read
    from .sources import sheet

    manifest = root/"visual-assets.json"
    if not manifest.is_file():
        return False
    frozen = candidate/"visual-before-review.json"
    active = read(frozen) if frozen.is_file() else read(manifest)
    meshes = {asset:row for asset,row in active.items() if row.get("mode")=="mesh"}
    if not meshes:
        return False
    if not frozen.is_file():
        provider.save(frozen,active)
    frames = np.linspace(0,source["frames"]-1,6,dtype=int)
    images = {}
    for view,video in source["videos"].items():
        images[f"source {view}"] = sheet(video,frames)
        images[f"render {view}"] = sheet(output/(view+".mp4"),frames)

    def validate(result):
        if not isinstance(result.get("assets"),dict) or result["assets"].keys()-meshes.keys():
            raise ValueError("Only supplied mesh assets may receive a render material correction")
        for asset,row in result["assets"].items():
            if not isinstance(row, dict):
                raise ValueError(f"Invalid review for {asset}")
            gain = row.get("rgb_gain")
            if (not isinstance(gain,list) or len(gain)!=3 or not all(type(value) in (int,float)
                    and math.isfinite(value) and .65<=value<=1.45 for value in gain)
                    or not isinstance(row.get("reason"),str) or not row["reason"].strip()):
                raise ValueError(f"Missing bounded RGB correction or observable reason for {asset}")
            for field in ("opacity", "roughness"):
                if field in row and (type(row[field]) not in (int, float) or not 0 <= row[field] <= 1):
                    raise ValueError(f"Invalid {field} for {asset}")
            if "opacity" in row or "roughness" in row:
                observations = row.get("surface_evidence", [])
                if not isinstance(observations, list) or not observations:
                    raise ValueError(f"Optical correction needs source-view evidence for {asset}")
                for item in observations:
                    if (not isinstance(item, dict) or item.get("view") not in source["videos"]
                            or type(item.get("frame")) is not int or item["frame"] not in frames
                            or not isinstance(item.get("wall_cue"), str)
                            or not item["wall_cue"].strip()):
                        raise ValueError(f"Invalid optical evidence for {asset}")

    def ask(feedback):
        return provider.request(root,"assets",
            "Compare rendered materials to the matching original source frames. Only report observable changes "
            "to the listed meshes. Ignore pose, physics, lighting differences shared by the environment and all "
            "occluded items. Return {assets:{id:{rgb_gain:[r,g,b],reason:string,opacity?:number,roughness?:number,surface_evidence?:[{view,frame,wall_cue}]}}}; use an empty "
            "map when no clear material error exists. RGB gains are absolute within [.65,1.45]. Opacity is coverage and roughness controls highlight and transmitted-detail sharpness. "
            "Compare background contrast through the surface across available camera angles. Distinguish "
            "looking through an opening from seeing through a wall. Use a side or oblique surface view "
            "for optical edits; omit uncertain edits when the wall is occluded. Cite the source view, frame "
            f"and wall cue for each optical edit. Frame indices in sheet order: {frames.tolist()}. "
            f"Current bindings: {json.dumps(meshes)}. Validation feedback: {feedback}",images,
            asset="rendered_material_review",round_index=round_index)

    reviewed = cached(candidate/"rendered-optical-material-review.json",ask,validate,attempts=2)["assets"]
    updated = active | {name:active[name]|{key:row[key] for key in ("rgb_gain","opacity","roughness") if key in row}
                        for name,row in reviewed.items()}
    if updated!=active:
        provider.save(manifest,updated)
    return updated!=active
