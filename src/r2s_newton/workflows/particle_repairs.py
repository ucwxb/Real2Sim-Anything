"""Translate one cloud VLM repair proposal into a bounded particle replay change."""
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from r2s_newton.contract import digest
from . import provider
from .physics_modeling import number
from .pipeline import cached, read


PHYSICS_STEPS = {
    "deformable": {"bend": .25, "stretch": .20, "damping": .25},
    "fluid": {"viscosity_pa_s": .35, "particle_spacing_m": .15},
}


def parameter_options(folder, tuning, material_fault, *, allow_physics, mechanisms=None, contact_mismatches=()):
    replay_source = folder / "output/source"
    settings = replay_source / "particle-scene.json"
    if not settings.is_file():
        settings = folder / "solution/particle-scene.json"
        if not settings.is_file():
            return {}
    options = {}
    assets = read(settings)["particles"]
    single_cloth = sum(asset["kind"] == "deformable" for asset in assets) == 1
    for asset in assets:
        name = asset["name"]
        measurement = (mechanisms or {}).get(name, {})
        grasp = measurement.get("vessel_grasp_evidence") or {}
        lost = grasp.get("after_acquisition_contact_loss") or grasp.get("after_lift_contact_loss") or {}
        if (asset["kind"] == "fluid" and asset.get("vessels") and not measurement.get("passed")
                and (not material_fault or material_fault[1]["action"] in ("contact", "geometry", "investigate"))):
            vessel = asset["vessels"][0]["path"].rsplit("/", 1)[-1]
            lift = measurement.get("max_bottle_lift_m", float("inf"))
            contact = grasp
            source_frames = contact.get("source_frames") or []
            early_contact_fault = bool(source_frames) and (
                (vessel, source_frames[0]) in contact_mismatches or
                (material_fault and material_fault[1]["action"] in ("contact", "geometry")
                 and material_fault[1].get("frame", float("inf")) <= source_frames[0]))
            if lift < .015 or (early_contact_fault and lost.get("release_command_observed") is False):
                before = tuning.get("asset_offsets_m", {}).get(vessel, [0., 0., 0.])
                options[f"{vessel}.initial_xy_offset_m"] = {
                    "asset": vessel, "parameter": "initial_xy_offset_m", "before": before[:2],
                    "min": [min(value,max(-.045,value-.015)) for value in before[:2]],
                    "max": [max(value,min(.045,value+.015)) for value in before[:2]],
                }
            premature_loss = lift>=.04 and lost.get("release_command_observed") is False
            failed_pickup = lift<.015 and contact.get("bilateral_fraction_during_carry", 1.) < .10
            scale = tuning.get("asset_contact_friction_scales", {}).get(vessel, 1.)
            unresolved_rim_pinch = (early_contact_fault and measurement.get("rim_relative_pads")
                                    and (measurement.get("source_vessel_grasp") or {}).get("mode") == "inside_outside_wall")
            if (not unresolved_rim_pinch and contact.get("bilateral_steps_at_acquisition", 0) >= 4
                    and (premature_loss or failed_pickup) and scale < 1.5):
                options[f"{vessel}.contact_friction_scale"] = {
                    "asset": vessel, "parameter": "contact_friction_scale", "before": scale,
                    "min": scale, "max": min(1.5, scale+.20),
                    "context":tuning.get("asset_revisions",{}).get(vessel),
                }
        contact = measurement.get("first_pinch_support") or {}
        staged = measurement.get("staged_cloth_checks") or {}
        if (single_cloth and asset["kind"]=="deformable" and asset.get("pinch_constraint")
                and contact.get("vertex_count")==1 and staged.get("initial_grasp_passed") is True
                and staged.get("pinch_deformation_passed") is False
                and not asset.get("finite_pad_capture")):
            options[f"{name}.finite_pad_patch_fraction"] = {
                "asset":name,"parameter":"finite_pad_patch_fraction","before":None,"min":.15,"max":.35,
                "context":tuning.get("asset_revisions",{}).get(name),
            }
        if material_fault and name == material_fault[0] and material_fault[1]["action"] == "appearance":
            directory = replay_source / asset["render_material"] if asset.get("render_material") else None
            fit_hash = tuning.get("source_cloth_fit_sha256")
            provenance = directory / "source-provenance.json" if directory else None
            if fit_hash and provenance and provenance.is_file() and read(provenance).get("rest_fit_sha256") == fit_hash:
                options[f"{name}.albedo_rgb_gain"] = {"asset": name, "parameter": "albedo_rgb_gain",
                    "before": [1., 1., 1.], "min": [.80, .80, .80], "max": [1.12, 1.12, 1.12],
                    "directory": str(directory)}
                if (directory / "normal.png").is_file():
                    options[f"{name}.normal_relief_gain"] = {"asset": name, "parameter": "normal_relief_gain",
                        "before": 1., "min": .75, "max": 1.5, "directory": str(directory)}
        if (asset["kind"] == "fluid" and lost.get("release_command_observed") is False
                and measurement.get("terminal_receiver_ml", 0) == 0):
            continue
        if not allow_physics:
            continue
        for param, change in PHYSICS_STEPS.get(asset["kind"], {}).items():
            value = asset.get("parameters", {}).get(param)
            if value is not None and value > 0:
                minimum, maximum = value * (1 - change), value * (1 + change)
                if param == "particle_spacing_m":
                    minimum, maximum = max(.0025, minimum), min(.015, maximum)
                if minimum < maximum:
                    options[f"{name}.{param}"] = {"asset": name, "parameter": param, "before": value,
                                                  "min": minimum, "max": maximum}
                    prior = asset.get("material_prior", {})
                    interval = prior.get("ranges_low_start_high", {}).get(param)
                    if interval:
                        options[f"{name}.{param}"].update(material_profile=prior["profile"],
                                                          material_prior_low_start_high=interval)
        if (single_cloth and asset.get("pinch_compliance")
                and (tuning.get("cloth_discretization") or {}).get("pinch_compliance")):
            value = asset["pinch_compliance"]["max_force_n"]
            if 0 < value < 1.875:
                options[f"{name}.pinch_traction_n"] = {"asset": name, "parameter": "pinch_traction_n",
                    "before": value, "min": .8 * value, "max": min(1.5, 1.35 * value)}
        if single_cloth and asset["kind"] == "deformable":
            settings = tuning.get("cloth_discretization") or {}
            for key, default, delta, lo, hi in (
                    ("support_friction", .55, .10, .20, .85),
                    ("pinch_patch_clip_min_fraction", None, .025, .15, .38)):
                value = asset.get(key, settings.get(key, default))
                if value is not None and lo <= value <= hi:
                    options[f"{name}.{key}"] = {"asset": name, "parameter": key, "before": value,
                        "min": max(lo, value - delta), "max": min(hi, value + delta)}
    return options


def material_pack(root, edit, value, round_index):
    asset, operation = edit["asset"], edit["parameter"]
    source = Path(edit["directory"])
    name = "vlm_" + digest([round_index, asset, operation, value])[:16]
    variants = root / "material-candidates"
    variants.mkdir(exist_ok=True)
    target = variants / name
    if target.is_dir():
        return name
    with tempfile.TemporaryDirectory(dir=variants) as temporary:
        work = Path(temporary) / name
        dest = work / asset
        shutil.copytree(source, dest)
        if operation == "albedo_rgb_gain":
            texture = dest / "albedo.png"
            pixels = cv2.imread(str(texture), cv2.IMREAD_COLOR)
            # Protect dark trim, retaining a continuous transition into the textile.
            weight = np.clip((pixels.max(axis=-1).astype(float) - 44.) / 56., 0., 1.)
            gains = 1 + weight[..., None] * (np.asarray(value[::-1]) - 1)
            pixels = np.clip(np.rint(pixels * gains), 0, 255).astype(np.uint8)
        else:
            texture = dest / "normal.png"
            normal = cv2.imread(str(texture), cv2.IMREAD_COLOR)[..., ::-1].astype(float) / 127.5 - 1
            normal[..., :2] *= value
            normal /= np.maximum(1.e-6, np.linalg.norm(normal, axis=-1, keepdims=True))
            pixels = np.clip(np.rint(127.5 * (1 + normal[..., ::-1])), 0, 255).astype(np.uint8)
        if not cv2.imwrite(str(texture), pixels):
            raise OSError(f"Could not write candidate texture {texture.name}")
        receipt = read(dest / "source-provenance.json")
        provider.save(dest / "source-provenance.json", receipt | {
            "repair": {"source_round": round_index, "parameter": operation, "value": value},
        })
        work.rename(target)
    return name


def propose(root, summary, tuning, presets, material_fault):
    index = summary["round"]
    folder = root / f"round-{index:02d}"
    assessment = summary["assessment"]
    review = assessment.get("event_review") or {}
    event_failed = any(row["verdict"] == "mismatch" for row in review.get("events", []))
    action = material_fault[1]["action"] if material_fault else None
    allow_physics = action in (None, "parameters") or (action == "appearance" and event_failed)
    source_checks = root/"source_checks.json"
    mismatches = {row.get("index") for row in review.get("events", []) if row["verdict"] == "mismatch"}
    contact_mismatches = {(row["body"],row["frame"]) for row in
                          (read(source_checks).get("checks",[]) if source_checks.exists() else [])
                          if row.get("hand") in ("left","right","both") and row.get("event_index") in mismatches}
    edits = parameter_options(folder, tuning, material_fault, allow_physics=allow_physics,
                             mechanisms=assessment.get("mechanisms"), contact_mismatches=contact_mismatches)
    if material_fault and not allow_physics:
        presets = [entry for entry in presets if entry.get("trigger") == material_fault[1]["action"]]
    measured_repairs=[]
    settings=tuning.get("cloth_discretization") or {}
    samples=assessment.get("last_particle_sample") or {}
    if (assessment.get("event_review_status")=="runtime_failure" and len(samples)==1
            and settings.get("finite_pad_capture") and settings.get("pinch_expand_connected")
            and not settings.get("pinch_compliance") and not settings.get("held_path_strain_limit")):
        asset_name,sample=next(iter(samples.items()))
        pinch=next((e for e in sample.get("contact_pinch_events",[]) if e["action"]=="pinch"),None)
        if pinch and f"Non-finite scene particle state for {asset_name}" in assessment.get("runtime_error",""):
            measured_repairs.append((f"{asset_name}_bound_held_material_stretch","Check material stretch after a measured pinch."))
            presets=[*presets,{"name":f"{asset_name}_bound_held_material_stretch","trigger":"contact",
                "overrides":{"cloth_discretization":settings|{"held_path_strain_limit":settings.get("strain_limit",.12)}},
                "evidence":{"first_pinch_step":pinch["step"],"last_sample_frames":sample["frames"]}}]
    for asset_name, measure in assessment.get("mechanisms", {}).items():
        spacing=measure.get("particle_spacing") or {}
        fluid_settings=tuning.get("fluid_discretization") or {}
        if (len(assessment["mechanisms"])==1 and spacing.get("passed") is False
                and not fluid_settings.get("min_separation_ratio")):
            measured_repairs.append((f"{asset_name}_resolve_collapsed_particles","Test finite particle spacing on the observed overlap failure."))
            presets=[*presets,{"name":f"{asset_name}_resolve_collapsed_particles","trigger":"parameters",
                "overrides":{"fluid_discretization":fluid_settings|{"min_separation_ratio":.85}},
                "evidence":spacing}]
        crossing = measure.get("support_contact") or {}
        settings = tuning.get("cloth_discretization", {})
        if (crossing.get("passed") is False and not settings.get("swept_support_contact")
                and len(assessment["mechanisms"]) == 1):
            presets = [*presets, {"name":f"{asset_name}_prevent_support_crossing", "trigger":"contact",
                "overrides":{"cloth_discretization":settings | {"swept_support_contact":True}},
                "evidence":crossing}]
        deformation=measure.get("first_pinch_deformation") or {}
        if (len(assessment["mechanisms"])==1 and settings.get("finite_pad_capture")
                and not settings.get("pinch_expand_connected") and measure.get("pinch_started")
                and (measure.get("staged_cloth_checks") or {}).get("pinch_deformation_passed") is False
                and deformation.get("peak_grasp_adjacent_p90_length_ratio",0)>2.):
            measured_repairs.append((f"{asset_name}_connected_pad_area","Test a contiguous pad-supported patch on the observed grasp strain."))
            presets=[*presets,{"name":f"{asset_name}_connected_pad_area","trigger":"contact",
                "overrides":{"cloth_discretization":settings|{"pinch_expand_connected":True}},
                "evidence":deformation}]
        if (len(assessment["mechanisms"])==1 and settings.get("finite_pad_capture")
                and settings.get("pinch_expand_connected") and not settings.get("pinch_compliance")
                and not settings.get("held_path_strain_limit") and measure.get("pinch_started")
                and deformation.get("peak_grasp_adjacent_p90_length_ratio",0)>2.
                and deformation.get("peak_lifted_cloth_area_fraction",1.)<.05):
            measured_repairs.append((f"{asset_name}_bound_held_material_stretch","Check material stretch after a measured pinch."))
            presets=[*presets,{"name":f"{asset_name}_bound_held_material_stretch","trigger":"contact",
                "overrides":{"cloth_discretization":settings|{"held_path_strain_limit":settings.get("strain_limit",.12)}},
                "evidence":deformation}]
        if (len(assessment["mechanisms"])==1 and settings.get("held_path_strain_limit")
                and not settings.get("strain_limit") and measure.get("pinch_started")
                and (measure.get("staged_cloth_checks") or {}).get("pinch_deformation_passed") is False
                and deformation.get("peak_grasp_adjacent_p90_length_ratio",0)>2.):
            candidate=f"{asset_name}_bound_local_grasp_strain"
            measured_repairs.append((candidate,"Test local edge strain after the held patch lifts a sheet."))
            presets=[*presets,{"name":candidate,"trigger":"contact",
                "overrides":{"cloth_discretization":settings|{"strain_limit":settings["held_path_strain_limit"],
                    "strain_passes":5,"strain_after_first_pinch":True}},"evidence":deformation}]
        hem=(measure.get("mesh_sampling") or {}).get("registered_hem")
        pinch=measure.get("source_pinch_location") or {}
        if hem and pinch.get("passed") is False and not hem["already_refined"]:
            # Bound the sampling scale by the measured seam band and offer only a local change.
            spacing=min(.008,hem["width_m"]/3)
            if spacing>=.003 and hem["p90_m"]>spacing*1.5:
                resolutions=settings.get("hem_edge_resolution_by_asset",{})|{
                    asset_name:{"rest_mesh_sha256":hem["rest_mesh_sha256"],"max_edge_m":spacing}}
                presets=[*presets,{"name":f"{asset_name}_resolve_registered_hem","trigger":"geometry",
                    "overrides":{"cloth_discretization":settings|{"hem_edge_resolution_by_asset":resolutions}},
                    "evidence":{"sampling":hem,"source_pinch":pinch}}]
        tracked=measure.get("grasp_jaw_and_flange_tracking") or []
        vessel_grasp=measure.get("vessel_grasp_evidence") or {}
        loss=vessel_grasp.get("after_acquisition_contact_loss") or {}
        failed_carry=loss.get("release_command_observed") is False and bool(vessel_grasp.get("source_frames"))
        if tracked and (pinch.get("passed") is False or failed_carry) and not tuning.get("droid_gripper_response"):
            gap_error=max(abs(row["native_gap_m"]-row["observed_hardware_gap_m"]) for row in tracked)
            if gap_error>.008:
                from .droid_gripper import heldout_gripper_response
                from .native_batch import INPUTS
                frame=pinch["source_frame"] if pinch else vessel_grasp["source_frames"][0]
                fit=heldout_gripper_response(INPUTS/"droid",root.name,max(0,frame-8),frame+4)
                if fit and fit["calibrated_gap_mae_m"]<.8*fit["uncalibrated_gap_mae_m"]:
                    presets=[*presets,{"name":f"{asset_name}_calibrate_jaw_response","trigger":"contact",
                        "overrides":{"droid_gripper_response":fit["response"]},"evidence":fit}]
        cloth_fit = measure.get("cloth_reset_registration")
        if cloth_fit and cloth_fit.get("delta_m") is not None and not measure.get("passed"):
            offsets = tuning.get("asset_offsets_m", {})
            position = np.asarray(offsets.get(asset_name,[0.,0.,0.]))+cloth_fit["delta_m"]
            if np.all(np.abs(position[:2]) <= .045):
                presets = [*presets, {"name":f"{asset_name}_register_reset_outline","trigger":"geometry",
                    "overrides":{"asset_offsets_m":offsets | {asset_name:position.tolist()}},"evidence":cloth_fit}]
        registration = measure.get("receiver_registration")
        if registration and not measure.get("passed"):
            name = registration["body"]
            offsets = tuning.get("asset_offsets_m", {})
            initial = np.asarray(offsets.get(name,[0.,0.,0.]))
            corrected = initial + np.r_[registration["xy_delta_m"],0.]
            if np.all(np.abs(corrected[:2]) <= .045):
                presets = [*presets, {"name":f"{name}_static_registration", "trigger":"geometry",
                    "overrides":{"asset_offsets_m":offsets | {name:corrected.tolist()}},
                    "evidence":registration,
                    "scope":"Only the receiving vessel's observed reset placement; does not repair the source grasp."}]
    named = {entry["name"]: entry for entry in presets}
    if not (edits or named) and assessment["event_review_status"] != "runtime_failure":
        return None
    description = {name: {key: value for key, value in edit.items() if key != "directory"}
                   for name, edit in edits.items()}
    visual = folder / "material-appearance-metrics.json"
    evidence = read(visual) if visual.is_file() else {}
    diagnostic_path = root / "refinement-evidence.json"
    diagnostics = read(diagnostic_path) if diagnostic_path.is_file() else {}
    history = [read(path) for path in sorted(root.glob("round-*/particle-repair.json"))
               if int(path.parent.name.split("-")[-1]) <= index]
    inputs = [assessment, description, presets, evidence, history, diagnostics]
    if stamp := provider.review_cache_stamp():
        inputs.append(stamp)

    def validate(reply):
        choice = reply.get("choice")
        if not isinstance(reply.get("reason"), str) or not reply["reason"].strip():
            raise ValueError("Proposed repair needs an evidence-based reason")
        if not isinstance(choice, str):
            raise ValueError("A repair choice must be a string")
        if choice == "stop" or choice in named:
            return
        if choice not in edits:
            raise ValueError("Select an available preset, a bounded parameter edit, or stop")
        option = edits[choice]
        value = reply.get("value")
        if isinstance(option["min"], list):
            if not isinstance(value, list) or len(value) != len(option["min"]):
                raise ValueError(f"Expected {len(option['min'])} components in the stated order")
            values, lows, highs = value, option["min"], option["max"]
        else:
            values, lows, highs = [value], [option["min"]], [option["max"]]
        if value == option["before"] or not all(low <= number(v) <= high for v, low, high in zip(values, lows, highs)):
            raise ValueError("The edit must change the parameter within the supplied bounds")

    def ask(error):
        return provider.request(root, "oracle",
            "Apply the review of the unchanged real episode and simulated replay to one bounded repair. "
            "Choose one preset by name or one parameter and its proposed absolute value. For RGB gains, "
            "the value is an RGB multiplier on the sealed texture. For an initial vessel offset, use metres "
            "in robot-base X/Y order and require a visible approach or pinch mismatch before lift. "
            "If measured bilateral vessel contact exists at acquisition but disappears during carry, "
            "a bounded vessel friction change is a contact sensitivity test; do not claim it measures real friction. "
            "A prior vessel friction test on a different rim geometry does not re-test the new geometry. "
            "A cloth finite-pad patch choice is a clipped face-area fraction, with the support limited to a "
            "connected cloth patch inside the common physical finger footprint. Prefer it when a point capture "
            "causes localized overstretch after a source-matched approach. "
            "If the evidence supports no available "
            "change, choose stop. Preserve camera, original controls and acceptance checks. Change sampling only on a registered hem. "
            "If a cosmetic mismatch and a separate physical event failure are both supported, prioritize the "
            "operation that best addresses the failed manipulation. Keep the other discrepancy visible in the reason. "
            "When measured repeatability diverges before grasp, test the rigid or pad contact setting before "
            "inferring cloth parameters from the later failure. Treat earlier probes as diagnostic evidence. "
            "Do not infer measured friction, stiffness or viscosity from video. Avoid retrying prior failed edits. "
            "Return {choice, value, reason}. "
            f"Reviewed comparison: {assessment}. Source and render colors when available: {evidence}. "
            f"Parameter bounds: {description}. Presets: {presets}. Prior repairs: {history}. "
            f"Measured contact and repeatability diagnostics: {diagnostics}. Validation: {error}",
            {}, asset="particle_repair_proposal", round_index=index)

    answer = cached(folder / f"particle-repair-proposal-{digest(inputs)[:16]}.json", ask, validate)
    choice = answer["choice"]
    if choice == "stop":
        used_names={row.get("name") for row in history}
        for candidate,reason in measured_repairs:
            if candidate in named and candidate not in used_names:
                return named[candidate]|{"reason":reason}
        tested = {(entry.get("change", {}).get("choice"),entry.get("change", {}).get("context"))
                  for entry in history}
        fallback = next((key for key, option in edits.items()
                         if option["parameter"] in ("contact_friction_scale","finite_pad_patch_fraction")
                         and (key,option.get("context")) not in tested), None)
        if fallback is None:
            return None
        choice = fallback
        option = edits[choice]
        if option["parameter"]=="finite_pad_patch_fraction":
            answer = {"value":.20,"reason":"A single captured vertex overstretched the cloth after grasp. "
                      "Test a connected patch supported by both pad faces."}
        else:
            answer = {"value": min(option["max"], round(option["before"]+.12, 4)),
                      "reason": "Bilateral pad contact was measured at acquisition and disappeared during carry. "
                                "Test bounded vessel contact friction as a sensitivity check."}
    if choice in named:
        return named[choice] | {"reason": answer["reason"]}
    edit, value = edits[choice], answer["value"]
    parameter = edit["parameter"]
    if "directory" in edit:
        material = material_pack(root, edit, value, index)
        overrides = {"cloth_material_candidates": tuning.get("cloth_material_candidates", {}) | {edit["asset"]: material}}
    elif parameter == "pinch_traction_n":
        cloth = tuning["cloth_discretization"]
        overrides = {"cloth_discretization": cloth | {"pinch_compliance": cloth["pinch_compliance"] | {"max_force_n": value}}}
    elif parameter in ("support_friction","pinch_patch_clip_min_fraction"):
        overrides = {"cloth_discretization": (tuning.get("cloth_discretization") or {}) | {parameter:value}}
    elif parameter == "initial_xy_offset_m":
        offsets = tuning.get("asset_offsets_m", {})
        z = offsets.get(edit["asset"], [0., 0., 0.])[2]
        overrides = {"asset_offsets_m": offsets | {edit["asset"]: [*value, z]}}
    elif parameter == "contact_friction_scale":
        overrides = {"asset_contact_friction_scales": tuning.get("asset_contact_friction_scales", {}) |
                     {edit["asset"]: value}}
    elif parameter == "finite_pad_patch_fraction":
        settings=tuning.get("cloth_discretization") or {}
        overrides={"cloth_discretization":settings|{"finite_pad_capture":True,
                    "pinch_patch_span_m":settings.get("pinch_patch_span_m",.022),
                    "pinch_patch_clip_min_fraction":value}}
    else:
        parameters = tuning.get("particle_parameters", {})
        asset = edit["asset"]
        overrides = {"particle_parameters": parameters | {asset: parameters.get(asset, {}) | {parameter: value}}}
    return {"name": "vlm_" + digest([index, choice, value])[:16], "overrides": overrides,
            "reason": answer["reason"], "change": {"choice": choice, "from": edit["before"], "to": value,
                                                       "context":edit.get("context")}}
