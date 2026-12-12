"""Infer source-supported material and physical structure before generating a particle asset."""
import json

import cv2
import numpy as np

from r2s_newton.contract import digest
from . import provider
from .material_priors import LIQUIDS, SOLIDS, TEXTILES, ranges
from .sources import read_video_frames, sheet


PROFILES = {
    "rigid": (*SOLIDS, "mixed", "unknown"),
    "hinge": (*SOLIDS, "mixed", "unknown"),
    "deformable": (*TEXTILES, "unknown"),
    "fluid": (*LIQUIDS, "unknown"),
}


def inspect(root, plan, source, *, ask=None, images=None, frames=None, hints=None):
    """Cache a scene-wide annotation against the exact video, inventory and human priors."""
    from .pipeline import cached, read

    assets = {row["id"]: row for row in plan["assets"] if row.get("kind", "rigid") in PROFILES}
    if not assets:
        return {}
    hints = {name: hint for name, hint in (hints or {}).items() if name in assets}
    views = source["videos"]
    if frames is None:
        frames = np.linspace(0, source["frames"] - 1, 12).astype(int)
    indices = [int(frame) for frame in frames]
    model, effort = provider.model_settings()
    inputs = {"inventory": assets, "events": plan["events"], "source": digest(read(root / "input.json")),
              "material_profiles": PROFILES, "frames": indices, "hints": hints, "model": model, "effort": effort}
    key = digest(inputs)

    def validate(response):
        rows = response.get("assets")
        if not isinstance(rows, dict) or rows.keys() != assets.keys():
            raise ValueError("Return one material hypothesis for every supplied asset")
        for name, row in rows.items():
            if not isinstance(row, dict):
                raise ValueError(f"Invalid material hypothesis for {name}")
            profile = row.get("profile")
            if profile not in PROFILES[assets[name].get("kind", "rigid")]:
                raise ValueError(f"Unsupported material profile for {name}")
            if profile == "mixed":
                components = row.get("components")
                if (not isinstance(components, dict) or len(components) < 2
                        or any(not k.strip() or v not in (*SOLIDS, "unknown") for k, v in components.items())):
                    raise ValueError("Identify each visible component and its material for a mixed asset")
            for field in ("appearance", "structure", "motion", "uncertainty"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"Missing {name} material {field}")
            evidence = row.get("evidence")
            if not isinstance(evidence, list) or (not evidence and profile != "unknown"):
                raise ValueError(f"Material classification for {name} needs original-view evidence")
            for item in evidence:
                if (not isinstance(item, dict) or item.get("view") not in views or type(item.get("frame")) is not int
                        or item["frame"] not in indices or not isinstance(item.get("observation"), str)
                        or not item["observation"].strip()):
                    raise ValueError(f"Material evidence for {name} must name a supplied frame and view")

    def request(error):
        nonlocal images
        if images is None:
            images = {view: sheet(path, indices) for view, path in views.items()}
        prompt = (
            "Classify the visually supported material/structure of each named asset before reconstruction. "
            "Use mixed for multi-material rigid objects, with components mapping visible part descriptions to solid "
            "profiles or unknown. Use rigid_plastic for unidentified rigid polymers. Use a specific resin/alloy "
            "only with source support such as a visible marking. Transparency alone cannot identify glass. "
            "Inspect its appearance at rest and motion across views. For cloth describe pile, hem, free edge, "
            "layer count and drape only where visible. For liquid inspect fill visibility, stream, adhesion "
            "and splashes. Use unknown or explicit uncertainty if cues are obscured or unsupported, including "
            "materials outside the listed profiles. Human hints are priors, record any disagreement. "
            "Do not claim measured mass, viscosity, stiffness or friction from video. "
            "Return {assets:{id:{profile,appearance,structure,motion,uncertainty,evidence:"
            "[{view,frame,observation}]}}}. Use these exact view and frame names. "
            f"Profiles: {PROFILES}. Views: {list(views)}. Frames: {indices}. "
            f"Inventory and hints: {json.dumps(inputs, ensure_ascii=False)}. Validation: {error}"
        )
        if ask is not None:
            return ask("assets", prompt, images, asset="source_material_review")
        return provider.request(root, "assets", prompt, images, asset="source_material_review")

    snapshots = root / "source-material-reviews"
    snapshots.mkdir(exist_ok=True)
    result = cached(snapshots / f"{key}.json", request, validate)
    reviewed = {name: dict(row, ranges_low_start_high=ranges(row["profile"])) for name, row in result["assets"].items()}
    provider.save(root / "source-material-review.json", {"key": key, "inputs": inputs, "assets": reviewed})
    return reviewed


def audit_colors(root, replay, source, tuning):
    """Compare source and render color in the same reviewed frame-zero cloth interior."""
    from .pipeline import read, sha

    folder = root / "cloth-source-fit"
    fit_path = folder / tuning.get("source_cloth_fit_file", "fit.json")
    files = (fit_path, folder / "observations.json", folder / "mask-prompts.json")
    if not tuning.get("source_cloth_fit_sha256") or not all(path.is_file() for path in files):
        return
    if sha(fit_path) != tuning["source_cloth_fit_sha256"]:
        return
    fit, observations, prompts = (read(path) for path in files)
    views = {}
    for key in dict.fromkeys([observations["anchor"], *observations["views"]]):
        prompt = prompts[key]
        view, frame = prompt["view"], prompt["frame"]
        if frame != 0 or view not in source["videos"] or view in views:
            continue
        segmentation = folder / "masks" / f"{key}.json"
        mask_file = folder / "masks" / f"{key}-source-mask.png"
        image_file = folder / prompt["image"]
        if not all(path.is_file() for path in (segmentation, mask_file, image_file)):
            continue
        receipt = read(segmentation)
        if (receipt.get("status") != "segmented" or receipt.get("frame") != frame
                or receipt.get("view") != view or receipt.get("frame_sha256") != sha(image_file)):
            continue
        original = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if original is None or mask is None or mask.shape != original.shape[:2]:
            continue
        interior = cv2.erode(mask, np.ones((17, 17), dtype=np.uint8)) > 0
        if interior.sum() < 100:
            continue
        rendered = read_video_frames(replay / f"{view}.mp4", [frame])[frame]
        rendered = cv2.resize(rendered, (mask.shape[1], mask.shape[0]))
        rgb = [np.median(np.asarray(image)[interior, ::-1], axis=0).tolist() for image in (original, rendered)]
        lab = cv2.cvtColor(np.asarray([rgb], dtype=np.float32) / 255., cv2.COLOR_RGB2LAB)[0]
        views[view] = {"frame": frame, "source_rgb_median": rgb[0], "render_rgb_median": rgb[1],
                       "delta_e76": float(np.linalg.norm(lab[0] - lab[1]))}
    if views:
        provider.save(replay.parent / "material-appearance-metrics.json", {fit["asset"]: views})
