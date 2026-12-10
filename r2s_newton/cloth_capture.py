"""Bind an externally solved cloth recording to the original rigid scene and render clock."""
import hashlib

from .contract import read_json, solver_substeps


CAPTURE_FILES = {"render_trajectory.npz", "scene-particle-trajectory.npz", "full-cloth-boundary.json"}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_external_capture(folder, manifest):
    receipt = read_json(folder/"external-cloth-capture.json")
    boundary = read_json(folder/"full-cloth-boundary.json")
    spec = manifest["inputs"]["task"]
    fps = spec["render_fps"]
    stride = spec["physics_hz"]//fps
    expected = 1+spec["steps"]//stride
    steps = spec["steps"]+spec["settle_steps"]
    if (receipt.get("solver")!="nedo" or receipt.get("qualification")!="repair_record"
            or receipt.get("compiled_key")!=manifest["key"]
            or boundary.get("compiled_key")!=receipt.get("boundary_key")
            or not spec["render_initial"] or spec["steps"]%stride or receipt.get("frames")!=expected
            or boundary.get("source_frames")!=expected or receipt.get("fps")!=fps
            or boundary.get("finite") is not True or boundary.get("steps")!=steps
            or boundary.get("solver_samples")!=steps*solver_substeps(spec)
            or boundary.get("contacts_peak",float("inf"))>=boundary.get("contacts_capacity",0)
            or set(receipt.get("files",{}))!=CAPTURE_FILES
            or any(file_hash(folder/name)!=sha for name,sha in receipt["files"].items())):
        raise ValueError("External cloth render inputs do not match the sealed source-clocked recording")
    views=receipt.get("views",[])
    if not views or len(set(views))!=len(views) or any(view not in spec["cameras"] for view in views):
        raise ValueError("External cloth rendering needs a subset of the original calibrated cameras")
    return receipt
