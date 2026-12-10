"""Produce offline, source-bound GLB candidates from reviewed frame boxes."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def segment(manifest, output, weights):
    import numpy as np
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    prompts = json.loads(manifest.read_text())
    output.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor = Sam3Processor(
            build_sam3_image_model(checkpoint_path=str(weights), load_from_HF=False,
                                   device="cuda", eval_mode=True, compile=False),
            confidence_threshold=.2,
        )
        for name, record in prompts.items():
            frame = manifest.parent / record["image"]
            image = Image.open(frame).convert("RGB")
            x1, y1, x2, y2 = record["box"]
            if not 0 <= x1 < x2 <= image.width or not 0 <= y1 < y2 <= image.height:
                raise ValueError(f"Invalid source box for {name}")
            # A square crop retains the original pixel aspect ratio during model resize.
            side = round(1.45 * max(x2-x1, y2-y1))
            left = (x1+x2-side)//2
            top = (y1+y2-side)//2
            if side <= image.width:
                left = min(max(0, left), image.width-side)
            if side <= image.height:
                top = min(max(0, top), image.height-side)
            crop = image.crop((left, top, left+side, top+side))
            rx1, ry1, rx2, ry2 = x1-left, y1-top, x2-left, y2-top
            state = predictor.set_image(crop)
            if record["prompt"]:
                state = predictor.set_text_prompt(record["prompt"], state)
            prompt_box = [(rx1+rx2)/(2*side), (ry1+ry2)/(2*side), (rx2-rx1)/side, (ry2-ry1)/side]
            box = np.zeros((side, side), dtype=bool)
            box[ry1:ry2, rx1:rx2] = True
            for prompt in ("text_and_box" if record["prompt"] else "box", "box_fallback"):
                if prompt == "box_fallback":
                    predictor.reset_all_prompts(state)
                state = predictor.add_geometric_prompt(prompt_box, True, state)
                masks = state["masks"].detach().cpu().numpy().reshape(-1, side, side).astype(bool)
                scores = state["scores"].float().cpu().numpy()
                ranked = [(float(score) * ((mask & box).sum() / mask.sum()), i)
                          for i, (mask, score) in enumerate(zip(masks, scores))
                          if mask.sum() >= 40 and (mask & box).sum() >= .35*mask.sum()]
                if ranked:
                    break
            if not ranked:
                (output / f"{name}.png").unlink(missing_ok=True)
                (output / f"{name}-source-mask.png").unlink(missing_ok=True)
                (output / f"{name}.json").write_text(json.dumps(record | {
                    "status": "no_mask", "frame_sha256": file_digest(frame),
                    "backend": "SAM3", "api_requests": 0, "api_tokens": 0,
                }, indent=2) + "\n")
                continue
            _, best = max(ranked)
            mask = masks[best]
            rgba = crop.convert("RGBA")
            rgba.putalpha(Image.fromarray(mask.astype(np.uint8)*255))
            path = output / f"{name}.png"
            rgba.save(path)
            full_mask = Image.new("L", image.size)
            full_mask.paste(rgba.getchannel("A"), (left,top))
            full_mask.save(output / f"{name}-source-mask.png")
            (output / f"{name}.json").write_text(json.dumps(record | {
                "frame_sha256": file_digest(frame), "rgba_sha256": file_digest(path),
                "mask_score": float(scores[best]), "foreground_pixels": int(mask.sum()),
                "foreground_in_box": float((mask & box).sum() / mask.sum()),
                "crop_xywh": [left,top,side,side], "backend": "SAM3", "prompt_mode": prompt, "status": "segmented",
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "elapsed_seconds_since_shared_start": monotonic()-start,
                "api_requests": 0, "api_tokens": 0,
            }, indent=2) + "\n")


def generate(inputs, output, model, steps):
    import torch
    from PIL import Image
    from embodied_gen.models.sam3d import Sam3dInference

    def local_weight(url, *args, **kwargs):
        if url != "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth":
            raise ValueError("Unrecognized model checkpoint URL")
        return torch.load(model/"aux/dino/dinov2_vitl14_reg4_pretrain.pth",
                          map_location="cpu", weights_only=True)

    torch.hub.load_state_dict_from_url = local_weight
    output.mkdir(parents=True, exist_ok=True)
    initialized = monotonic()
    pipeline = Sam3dInference(local_dir=str(model), compile=False, device="cuda")
    init_seconds = monotonic() - initialized
    for image_path in inputs:
        path = output / (image_path.stem + ".glb")
        start = monotonic()
        torch.cuda.reset_peak_memory_stats()
        with Image.open(image_path) as image, torch.inference_mode():
            result = pipeline.run(image, seed=42, stage1_inference_steps=steps, stage2_inference_steps=steps)
        result["glb"].export(path)
        record = {
            "backend": "EmbodiedGen v2.1.0 SAM3D geometry adapter", "input_sha256": file_digest(image_path),
            "mesh_sha256": file_digest(path), "gpu": torch.cuda.get_device_name(),
            "seed": 42, "steps_per_stage": steps, "shared_initialization_seconds": init_seconds,
            "inference_and_export_seconds": monotonic()-start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "api_requests": 0, "api_tokens": 0,
        }
        for key in ("rotation", "translation", "scale"):
            if key in result and torch.is_tensor(result[key]):
                record[key] = result[key].detach().cpu().tolist()
        path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        del result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    masks = commands.add_parser("segment")
    masks.add_argument("manifest", type=Path)
    masks.add_argument("output", type=Path)
    masks.add_argument("--weights", type=Path, required=True)
    meshes = commands.add_parser("generate")
    meshes.add_argument("output", type=Path)
    meshes.add_argument("inputs", type=Path, nargs="+")
    meshes.add_argument("--model", type=Path, required=True)
    meshes.add_argument("--steps", type=int, default=25, choices=range(1,26))
    args = parser.parse_args()
    if args.command == "segment":
        segment(args.manifest, args.output, args.weights)
    else:
        generate(args.inputs, args.output, args.model, args.steps)


if __name__ == "__main__":
    main()
