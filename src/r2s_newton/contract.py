"""Portable delivery, compiler manifest and integrity checks."""

import hashlib
import json
import math
from pathlib import Path


CONTACT_PRESETS = {"default": None, "grasp": 4, "grasp-sliding": 3}
SLIDING_MIN_SOLVER_HZ = 480


def solver_substeps(spec):
    substeps = spec["solver_substeps"]
    if spec["preset"] == "grasp-sliding":
        hz = spec["physics_hz"]
        substeps = max(substeps, (SLIDING_MIN_SOLVER_HZ + hz - 1) // hz)
    return substeps


class Blocked(RuntimeError):
    """Required runtime or inputs are unavailable."""


def contact_time_constant(spec):
    minimum = 2 / (spec["physics_hz"] * solver_substeps(spec))
    if "grasp_contact_time_s" not in spec:
        return minimum
    value = spec["grasp_contact_time_s"]
    if (spec["preset"] != "grasp" or type(value) not in (float,int)
            or not math.isfinite(value) or value < minimum):
        raise ValueError("grasp_contact_time_s requires a finite grasp contact time of at least two solver substeps")
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root, *, omit=()):
    files = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise Blocked(f"Non-regular asset {name}")
        if path.is_file() and name not in omit:
            files[name] = file_digest(path)
    return files


def relative_file(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not (root / path).is_file():
        raise Blocked(f"Missing or non-portable input {name!r}")
    return root / path


def read_spec(root):
    data = read_json(relative_file(root, "task_spec.json"))
    if not isinstance(data, dict):
        raise ValueError("task_spec.json must contain an object")
    defaults = dict(preset="default", physics_hz=240, render_fps=24, solver_substeps=1,
                    nconmax=2048, settle_steps=0, steps=240, max_penetration_m=0.01,
                    objects={}, robots=[], cameras={}, controls=None, default_contact_2dt=False,
                    control_stride=1, evidence={}, initial_state=None, render_initial=False)
    unknown = data.keys() - defaults.keys() - {"grasp_contact_time_s","contact_generation","render_rt_subframes"}
    if unknown:
        raise ValueError(f"Unknown task parameters: {sorted(unknown)}")
    spec = defaults | data
    if "render_rt_subframes" in spec and (type(spec["render_rt_subframes"]) is not int
                                         or not 1<=spec["render_rt_subframes"]<=32):
        raise ValueError("render_rt_subframes must be an integer between 1 and 32")
    if spec.get("contact_generation","default") not in ("default","solver_native","newton_sorted","newton_ordered_transfer"):
        raise ValueError("Unknown Newton contact generator")
    for key in ("physics_hz", "render_fps", "solver_substeps", "nconmax", "settle_steps", "steps", "control_stride"):
        if type(spec[key]) is not int or spec[key] < (0 if key == "settle_steps" else 1):
            raise ValueError(f"Invalid {key}: {spec[key]!r}")
    if spec["preset"] not in CONTACT_PRESETS:
        raise ValueError("preset must be default, grasp or grasp-sliding")
    if spec["render_fps"] not in (15, *range(20, 31)) or spec["physics_hz"] % spec["render_fps"]:
        raise ValueError("physics_hz must be divisible by render_fps (15 or 20 through 30)")
    if not math.isfinite(spec["max_penetration_m"]) or spec["max_penetration_m"] <= 0:
        raise ValueError("max_penetration_m must be finite and positive")
    contact_time_constant(spec)
    if not spec["objects"] or not spec["cameras"]:
        raise ValueError("Declare observed objects and at least one render camera")
    if spec["steps"] % spec["control_stride"]:
        raise ValueError("steps must be divisible by control_stride")
    relative_file(root, "scene.usda")
    relative_file(root, "run.py")
    if spec["controls"]:
        relative_file(root, spec["controls"])
    if spec["initial_state"]:
        relative_file(root, spec["initial_state"])
    if type(spec["render_initial"]) is not bool:
        raise ValueError("render_initial must be a boolean")
    for name in spec["evidence"].get("binding_files", []):
        if Path(name).name != name or name in {"scene.usda", "robot_trajectory.npz", "physics.json"}:
            raise ValueError(f"Invalid evidence binding filename: {name}")
        relative_file(root, name)
    particles = spec["evidence"].get("particle_scene")
    if particles is not None and (particles not in spec["evidence"].get("binding_files",[])
                                  or not spec["evidence"].get("record_all_bodies")
                                  or not spec["render_initial"]):
        raise ValueError("A particle scene requires bound geometry and a complete rendered clock")
    return spec


def checked_compiled(root):
    manifest = read_json(root / "manifest.json")
    if manifest["key"] != digest(manifest["inputs"]):
        raise Blocked("Compiled cache key mismatch")
    if manifest["files"] != inventory(root, omit=("manifest.json",)):
        raise Blocked("Compiled files failed integrity checks")
    return manifest
