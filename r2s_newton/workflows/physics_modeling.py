"""Evidence and editable model contracts for native Real2Sim assets."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


KINDS = ("rigid", "hinge", "deformable", "fluid")
METRICS = {
    "hinge": {"angle_deg"},
    "deformable": {"landmark_distance_m", "landmark_height_m"},
    "fluid": {"source_volume_ml", "receiver_volume_ml"},
}
REPAIR_GUIDANCE = (
    "Identify the earliest divergence in the full original-action replay. Check camera/scale, then "
    "contact clearance and commanded versus measured hand motion, then the mechanism response. "
    "Separate projection error, physical task failure and independent replay disagreement. Check "
    "source-supported dimensions, initial pose, composed collision geometry and named pad/object and "
    "asset/asset contact before editing dynamics. Treat unmeasured material values as bounded priors. "
    "If earlier trial evidence is supplied, check whether the latest trial regressed. "
    "Change one implicated parameter group and give the predicted change in an observable, its frame and "
    "the retained checks. Treat brief probes as diagnostic only. Recheck all ordered events continuously, "
    "including source frames/views outside the fitted subset. For release, locate the actual end of grasp "
    "contact in the full trace before comparing its time to a source window. Preserve each typed physics "
    "model and its referenced source measurements. Do not turn an unsupported mechanism into a rigid proxy."
)

ASSET_GUIDANCE = {
    "hinge": (
        "Set dynamic:true and add physics:{kind:'hinge', moving_parts:[zero-based part indices], "
        "pivot_m:[x,y,z], axis:[x,y,z], limits_deg:[min,max]}. Static base parts are the complement. "
        "All part transforms, pivot and signed unit axis use the asset frame at source frame zero. "
        "The frame-zero angle is 0 degrees relative to the measured rest pose. "
        "Resolve the split, axis, travel, clearances and intended contact from multiple source poses."
    ),
    "deformable": (
        "Use physics:{kind:'deformable', vertices_m:[[x,y,z],...], triangles:[[i,j,k],...], "
        "pins:[indices], parameters:{areal_density_kg_m2,stretch,bend,damping,particle_radius_m}}. "
        "Use a triangulated cloth or thin-shell rest surface in asset coordinates, dynamic:true, parts:[]. "
        "For a pre-folded or draped start provide physics.initial_vertices_m with the same vertex order "
        "and topology as vertices_m. Keep vertices_m in the material rest shape. "
        "Pins are only for observed fixed attachments. Keep separate candidate bounds for uncertain parameters. "
        "Solver coefficients stretch, bend and damping are provisional Newton VBD coefficients."
    ),
    "fluid": (
        "Use physics:{kind:'fluid', container:'source asset id', receiver:'receiver asset id', "
        "fill_min_m:[x,y,z],fill_max_m:[x,y,z],parameters:{initial_volume_ml,density_kg_m3,"
        "viscosity_pa_s,particle_spacing_m}}. Use dynamic:true and parts:[]. "
        "Fill is an occupied rectangular cuboid in its own asset frame; use only where consistent with the "
        "source vessel interior. Model actual vessel wall, rim, cavity and receiver assets independently. "
        "Treat viscosity and unobservable fill as priors, with bounds and provenance."
    ),
}

SOURCE_GUIDANCE = (
    "For each non-rigid asset record its independently observable physical measurements in a separate "
    "physical array. Each item is {body,frame,view,metric,value,tolerance,role} where frame and view "
    "are printed source references, tolerance is positive in the metric's units, role is fit or holdout. "
    "Use disjoint fit and holdout observations and preserve at least two source frames for each visible mechanism. "
    "For hinges, use signed angle_deg relative to the frame-zero pose and supplied axis. Check the "
    "initial moving-link orientation against the fixed housing separately using visible hinge-side and "
    "free-edge landmarks in matched views. Relative travel at frame zero does not measure opening. For cloth use "
    "landmark_distance_m (add landmarks:[i,j]) or landmark_height_m (add landmarks:[i]), using stable "
    "rest-mesh vertex IDs. For liquids use source_volume_ml or receiver_volume_ml from calibrated vessel "
    "interior and fill height. Never infer a value from simulation. Omit unobservable measurements. "
    "For the hinge body silhouette center use only the moving link."
)

PARAMETERS = {
    "deformable": ("areal_density_kg_m2", "stretch", "bend", "damping", "particle_radius_m"),
    "fluid": ("initial_volume_ml", "density_kg_m3", "viscosity_pa_s", "particle_spacing_m"),
}


def kind(asset):
    model = asset.get("physics", {})
    if not isinstance(model, dict) or model.get("kind", "rigid") not in KINDS:
        raise ValueError("Invalid asset physics model")
    return model.get("kind", "rigid")


def number(value, *, minimum=None, exclusive=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite physical quantity")
    if minimum is not None and (value < minimum or (exclusive and value == minimum)):
        raise ValueError(f"Physical quantity must be {'>' if exclusive else '>='} {minimum}")
    return float(value)


def vector(values, size):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"Expected a {size}-component physical vector")
    return np.array([number(v) for v in values])


def indices(values, count):
    if (not isinstance(values, list) or any(type(v) is not int or not 0 <= v < count for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("Expected distinct physical model indices in range")
    return values


def validate_asset(asset, expected="rigid", *, inventory=()):
    from .scene import ident, make_body

    if kind(asset) != expected:
        raise ValueError(f"{asset['id']} requires physics kind {expected}")
    if expected in ("rigid", "hinge"):
        make_body(asset)
    else:
        ident(asset["id"])
        vector(asset["position_m"], 3)
        vector(asset["rotation_rad"], 3)
        if asset["parts"] != []:
            raise ValueError("Particle assets cannot have placeholder rigid collision parts")
    if expected == "rigid":
        return
    if asset["dynamic"] is not True or asset.get("wrist_attachment"):
        raise ValueError("Typed physics requires a dynamic, independently placed asset")
    model = asset["physics"]
    if expected == "hinge":
        moving = indices(model["moving_parts"], len(asset["parts"]))
        if not 0 < len(moving) < len(asset["parts"]):
            raise ValueError("A hinge needs both moving parts and a fixed base")
        vector(model["pivot_m"], 3)
        axis = vector(model["axis"], 3)
        if not np.isclose(np.linalg.norm(axis), 1., atol=1e-3):
            raise ValueError("Hinge axis must be a unit vector")
        low, high = vector(model["limits_deg"], 2)
        if not -360 <= low <= 0 <= high <= 360 or not 0 < high-low <= 360:
            raise ValueError("Hinge travel must include the initial zero angle and span at most one turn")
        return
    for parameter in PARAMETERS[expected]:
        number(model["parameters"][parameter], minimum=0, exclusive=parameter != "damping")
    if expected == "deformable":
        points = np.array([vector(p, 3) for p in model["vertices_m"]])
        if not 3 <= len(points) <= 10000 or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Cloth needs 3 to 10000 distinct rest vertices")
        faces = model["triangles"]
        if not 1 <= len(faces) <= 20000 or any(len(indices(f, len(points))) != 3 for f in faces):
            raise ValueError("Cloth needs nonempty triangular connectivity")
        face_keys = {tuple(sorted(f)) for f in faces}
        edge_counts = {}
        for a, b, c in faces:
            for u, v in ((a, b), (b, c), (c, a)):
                key = tuple(sorted((u, v)))
                edge_counts.setdefault(key, []).append(u < v)
        if (len(face_keys) != len(faces) or len({i for face in faces for i in face}) != len(points)
                or any(len(uses) > 2 or len(uses) == 2 and uses[0] == uses[1] for uses in edge_counts.values())):
            raise ValueError("Cloth rest mesh needs consistently wound manifold triangles and no unused vertices")
        verts = points[np.array(faces)]
        if (np.linalg.norm(np.cross(verts[:, 1]-verts[:, 0], verts[:, 2]-verts[:, 0]), axis=1) < 1e-10).any():
            raise ValueError("Degenerate cloth rest triangle")
        if "initial_vertices_m" in model:
            initial = np.array([vector(point,3) for point in model["initial_vertices_m"]])
            if initial.shape != points.shape:
                raise ValueError("Initial cloth pose needs one point per rest vertex")
            edge = np.array(list(edge_counts))
            ratio = (np.linalg.norm(initial[edge[:,0]]-initial[edge[:,1]],axis=1)
                     / np.linalg.norm(points[edge[:,0]]-points[edge[:,1]],axis=1))
            if np.any(ratio < .6) or np.any(ratio > 1.4):
                raise ValueError("Initial cloth pose has excessively compressed or stretched edges")
        pins = indices(model["pins"], len(points))
        if len(pins) == len(points):
            raise ValueError("Cloth needs at least one free vertex")
    elif expected == "fluid":
        vessels = {ident(model["container"]), ident(model["receiver"])}
        if len(vessels) != 2 or asset["id"] in vessels or (inventory and not vessels <= set(inventory)):
            raise ValueError("Liquid requires distinct source vessel and receiver asset IDs")
        fluid_grid(model)


def fluid_grid(model):
    """Return a bounded cell-centered seed grid with an explicit mass per particle."""
    low = vector(model["fill_min_m"], 3)
    high = vector(model["fill_max_m"], 3)
    spacing = model["parameters"]["particle_spacing_m"]
    extent = high-low
    counts = np.ceil(extent/spacing)
    if (extent < spacing).any() or not np.isfinite(counts).all() or math.prod(counts) > 250000:
        raise ValueError("Liquid seed region must accommodate 1 to 250000 particles")
    volume_ml = model["parameters"]["initial_volume_ml"]
    if not np.isclose(np.prod(extent)*1e6, volume_ml, rtol=.05):
        raise ValueError("Liquid source fill geometry and initial volume differ by more than 5%")
    return low, high, counts.astype(int)


def validate_observations(rows, assets, source, frames):
    seen = set()
    if not isinstance(rows, list):
        raise ValueError("Physical measurements must be a list")
    for row in rows:
        name, view, frame, metric = (row[k] for k in ("body", "view", "frame", "metric"))
        asset = assets[name]
        if (view not in source["videos"] or type(frame) is not int or frame not in frames
                or metric not in METRICS.get(kind(asset), ()) or row["role"] not in ("fit", "holdout")):
            raise ValueError("Physical measurement must refer to a source view/frame and supported metric")
        number(row["value"], minimum=0 if metric in {"landmark_distance_m", *METRICS["fluid"]} else None)
        number(row["tolerance"], minimum=0, exclusive=True)
        landmarks = indices(row.get("landmarks", []), len(asset.get("physics", {}).get("vertices_m", [])))
        count = {"landmark_height_m": 1, "landmark_distance_m": 2}.get(metric, 0)
        key = (name, frame, metric, tuple(sorted(landmarks)))
        if len(landmarks) != count or key in seen:
            raise ValueError("Each physical observable needs distinct landmark IDs and a unique source frame")
        seen.add(key)


def score_observations(observations, signal):
    """Compare frozen physical measurements with a simulator signal at the same source frame."""
    results = []
    for row in sorted(observations, key=lambda r: r["frame"]):
        measured = signal(row)
        error = None if measured is None else abs(measured-row["value"])
        results.append(dict(row, measured=measured, error=error,
                            passed=error is not None and math.isfinite(error) and error <= row["tolerance"]))
    return results


def hinge_signal(asset, poses):
    """Read signed twist, joint-axis swing and pivot drift from sampled Newton world transforms."""
    model = asset["physics"]
    axis = np.array(model["axis"])
    axis = axis/np.linalg.norm(axis)
    pivot = np.array(model["pivot_m"])
    rest = Rotation.from_euler("XYZ", asset["rotation_rad"])
    rotation = Rotation.from_quat(poses[:, 3:])
    relative = rest.inv()*rotation
    q = relative.as_quat()
    angle = np.rad2deg(np.unwrap(2*np.arctan2(q[:, :3]@axis, q[:, 3])))
    angle -= 360*round(angle[0]/360)
    swing = np.rad2deg(np.arccos(np.clip(relative.apply(axis)@axis, -1, 1)))
    fixed = np.asarray(asset["position_m"])+rest.apply(pivot)
    drift = np.linalg.norm(poses[:, :3]+rotation.apply(pivot)-fixed, axis=1)
    return angle, swing, drift
