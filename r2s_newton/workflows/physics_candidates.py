"""Stage particle geometry and compare diagnostic trials with frozen measurements."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from r2s_newton.contract import digest, write_json
from .physics_modeling import kind, score_observations, validate_asset


def read(file):
    return json.loads(file.read_text())


def task_particle_assets(source_root, assets):
    particles = {name: kind(asset) for name, asset in assets.items() if kind(asset) in ("deformable", "fluid")}
    if not particles:
        return {}
    path = source_root / "source_checks.json"
    if not path.is_file():
        return particles
    source = read(path)
    checks = source.get("checks")
    if not checks:
        return particles
    observed = {row["body"] for row in (*checks, *source.get("physical", []))}
    return {name: representation for name, representation in particles.items() if name in observed}


def stage_particle_assets(candidate, source_root, assets, fingerprint):
    from pxr import Usd, UsdGeom
    from .usd_assets import set_pose, write_asset

    particles = task_particle_assets(source_root, assets)
    if not particles:
        return []
    checks = read(source_root/"source_checks.json")
    manifest = dict(source_fingerprint=fingerprint, source_checks=checks, assets=assets,
                    native_backend="Newton SolverMuJoCo", unsupported=particles)
    destination = candidate/"physics-candidates"/digest(manifest)[:16]
    if not destination.is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            folder = Path(temp)/"candidate"
            folder.mkdir()
            stage = Usd.Stage.CreateNew(str(folder/"scene.usda"))
            world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
            stage.SetDefaultPrim(world)
            UsdGeom.SetStageUpAxis(stage, "Z")
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            library = folder/"assets"
            library.mkdir()
            for name, asset in assets.items():
                validate_asset(asset, kind(asset), inventory=assets)
                if asset.get("wrist_attachment"):
                    continue
                write_asset(library, asset)
                obj = UsdGeom.Xform.Define(stage, "/World/Assets/"+name).GetPrim()
                obj.GetReferences().AddReference(f"./assets/{name}.usda")
                set_pose(obj, asset["position_m"], asset["rotation_rad"])
                if kind(asset) == "hinge":
                    from .usd_assets import set_hinge_world_frame
                    set_hinge_world_frame(stage, str(obj.GetPath()), asset)
            stage.GetRootLayer().Save()
            write_json(folder/"manifest.json", manifest)
            folder.rename(destination)
    return [f"{name} ({representation})" for name, representation in particles.items()]


def hinge_review(output, assets, spec, checks, trace):
    from .qualification import HOLD_SECONDS
    from .physics_modeling import hinge_signal

    hinges = {n: a for n, a in assets.items() if kind(a) == "hinge"}
    if not hinges:
        return {}, []
    labels = trace["object_names"].tolist()
    rendered = output/"render_trajectory.npz"
    if not rendered.is_file() or not (output/"path_map.json").is_file():
        return {}, ["Newton hinge replay is missing frame-zero transforms or the path map"]
    mapping = read(output/"path_map.json")["original_to_newton"]
    with np.load(rendered, allow_pickle=False) as track:
        paths = track["body_paths"].tolist()
        first = track["positions_rotations_xyzw"][0]
    reports, issues = {}, []
    for name, asset in hinges.items():
        observations = [row for row in checks.get("physical", []) if row["body"] == name]
        path = spec["objects"].get(name)
        measured_path = mapping.get(path, path)
        if measured_path not in paths or name not in labels:
            issues.append(f"{name}: missing Newton moving-link poses")
            reports[name] = {"checks": []}
            continue
        # The archive stores each post-step object pose in WXYZ. Add the actual frame-zero sample.
        poses = trace["object_poses"][:, labels.index(name), :][:, [0, 1, 2, 4, 5, 6, 3]]
        angle, swing, drift = hinge_signal(asset, np.vstack((first[paths.index(measured_path)], poses)))
        samples = angle[::spec["control_stride"]]
        low, high = asset["physics"]["limits_deg"]
        score = score_observations(observations, lambda row: float(samples[row["frame"]]))
        reports[name] = dict(checks=score, angle_range_deg=[float(angle.min()), float(angle.max())],
                             max_off_axis_deg=float(swing.max()), max_pivot_drift_m=float(drift.max()))
        if drift.max() > .005 or swing.max() > 2 or angle.min() < low-2 or angle.max() > high+2:
            issues.append(f"{name}: Newton hinge pivot, axis or angular limits exceeded")
        if ({row["role"] for row in score} != {"fit", "holdout"}
                or len({row["frame"] for row in score}) < 2 or not any(r["body"] == name for r in checks["checks"])):
            issues.append(f"{name}: missing distinct source fit/holdout frames or an ordered event")
        for row in score:
            if not row["passed"]:
                issues.append(f"{name}: hinge angle outside source tolerance at frame {row['frame']}")
        for row in checks["checks"]:
            if row["body"] == name and row.get("outcome") == "settled":
                end = row["frame"]*spec["control_stride"]
                start = end-round(HOLD_SECONDS*spec["physics_hz"])
                if start < 0 or np.ptp(angle[start:end+1]) > 2:
                    issues.append(f"{name}: angular drift during terminal hold at frame {row['frame']}")
    return reports, issues


def diagnostic_score(manifest, name, archive):
    """Score a complete solver diagnostic trace. Results have no release authority."""
    asset = manifest["assets"][name]
    observations = [row for row in manifest["source_checks"].get("physical", []) if row["body"] == name]
    representation = kind(asset)
    with np.load(archive, allow_pickle=False) as file:
        if str(file["candidate_digest"].item()) != digest(manifest):
            raise ValueError("Diagnostic trace is for a different asset candidate or frozen source")
        frames = file["frames"]
        if (frames.ndim != 1 or frames.size == 0 or frames.dtype.kind not in "iu"
                or not np.array_equal(frames, np.arange(len(frames)) + frames[0])
                or frames[0] < 0 or any(row["frame"] not in frames for row in observations)):
            raise ValueError("Diagnostic trace needs a continuous source interval covering the observations")
        if representation == "deformable":
            xyz = file["positions_m"]
            count = len(asset["physics"]["vertices_m"])
            if xyz.shape != (len(frames), count, 3) or not np.isfinite(xyz).all():
                raise ValueError("Missing finite XYZ positions for all original mesh vertex indices")
            def signal(row):
                points = xyz[row["frame"]-frames[0], row["landmarks"]]
                if row["metric"] == "landmark_height_m":
                    return float(points[0, 2])
                return float(np.linalg.norm(points[1]-points[0]))
            diagnostics = {}
        elif representation == "fluid":
            fields = ["source_volume_ml", "receiver_volume_ml", "spill_volume_ml", "in_flight_volume_ml"]
            volumes = {key: file[key] for key in fields}
            if any(v.shape != frames.shape or not np.isfinite(v).all() or (v < 0).any()
                   for v in volumes.values()):
                raise ValueError("Liquid requires finite nonnegative volumes for each disjoint compartment")
            initial_volume = asset["physics"]["parameters"]["initial_volume_ml"]
            relative_error = np.abs(sum(volumes.values())-initial_volume)/initial_volume
            diagnostics = dict(peak_relative_volume_error=float(relative_error.max()),
                               max_spill_ml=float(volumes["spill_volume_ml"].max()))
            def signal(row):
                return float(volumes[row["metric"]][row["frame"]-frames[0]])
        else:
            raise ValueError("The particle diagnostic expects cloth or liquid")
        score = score_observations(observations, signal)
        return dict(status="diagnostic", diagnostics=diagnostics, fit=[r for r in score if r["role"] == "fit"],
                    holdout=[r for r in score if r["role"] == "holdout"],
                    first_mismatch=next((r for r in score if not r["passed"]), None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("asset")
    parser.add_argument("solver_trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnostic_score(read(args.manifest), args.asset, args.solver_trace), indent=2))


if __name__ == "__main__":
    main()
