# Mechanisms and checks

## Hinges with a fixed base

- Split static base and moving link. Register both at frame zero. Fit the pivot line and signed axis from landmarks on the base and rotating member across visible poses. Review contact clearance and sweep geometry before adjusting material properties or angular limits.
- The native asset schema uses asset-local `pivot_m`, `axis`, zero-based `moving_parts` and `limits_deg`. The limits include the original observed rest pose at zero. A detachable lid uses the rigid schema. A moving base, screw or coupled mechanism requires a different physical model.
- Record the independently visible moving-link centroid and signed `angle_deg` at fit and holdout frames. Capture travel, release and rest when they affect the task. Inspect the Newton moving link's angle, off-axis rotation and pivot drift over the complete replay. Confirm the original gripper creates the motion through contacts and the joint remains passive.
- Fit collision shape and travel first. Infer friction, damping or spring response only when the source or a separately measured intervention resolves those effects. Use the trace after release to distinguish settling from actuator tracking errors.

## Cloth and thin flexible surfaces

- Build a metric, consistently wound triangulated rest surface. Preserve seams and narrow openings that affect contact. Record true attached vertices and keep the rest mesh's landmark indices stable across candidates.
- Estimate areal density and thickness from explicit physical evidence where possible. Treat uncertain values as priors with ranges. Fit stretch on a loaded span, bending on a free drape or fold, then contact and damping from slip and settling. Compare silhouette and source landmark distance/height at held-out poses. Check mesh-resolution and substep sensitivity separately from material fitting.
- Inspect contacts, strain distribution, self-contact, penetration and the final support condition. A deformable solver driven by archived rigid boundary motion can isolate a material hypothesis. Full reproduction needs registered moving colliders, coupled dynamics and a new independent replay. [Newton VBD model inputs](https://newton-physics.github.io/newton/stable/solvers/vbd.html)

## Liquid transfer

- Make separate, sealed vessel walls, rims and receiving cavities. Estimate the actual initial volume from metric geometry and the observed fill height. Start with an occupied seed region inside the source vessel. Document the liquid and the basis for density and viscosity.
- Validate hydrostatic rest and wall containment before testing pours. Compare first outflow, receiving volume, spill, stream continuity and settling at source timestamps. Tune resolution and substeps until transfer is numerically stable, then vary a single fluid parameter group using its observable response. In flight, spilled, source and receiver volumes must come from disjoint state-based membership.
- Calibrate against the current source. When borrowing a reference setup, check its vessel geometry, particle resolution, units and evaluation criteria. [RoboWorld project](https://gym-anything.github.io/robotics/) · [Gym-Anything simulation audit](https://arxiv.org/html/2610.40565)

## Current native entry points

- `r2s_batch.native_batch` inventories the scene, builds typed asset JSON and freezes source targets in `source_checks.json`. The physical rows carry the asset ID, source frame, camera, metric, value, tolerance and fit/holdout role. Particle landmark rows also carry vertex indices.
- `r2s_batch.native_run` authors and replays fixed-base hinges through USD and Newton. The audits contain the observed angular range, pivot drift, axis error and all source measurements. Both native runs must pass the source measurements for gallery release.
- A scene depending on cloth or liquid stages geometry and frozen evidence in `round-*/physics-candidates/<digest>/` before GPU replay. The manifest contains the exact source and asset candidate. The current MuJoCo-based Newton scene has no coupled cloth or liquid adapter.
- To compare solver diagnostics, run `python -m r2s_batch.physics_candidates MANIFEST ASSET TRACE.npz` from the repo. The NPZ uses `candidate_digest` equal to `r2s_newton.contract.digest(manifest)` and increasing contiguous integer source `frames`. Cloth uses world-space `positions_m[frame, vertex, xyz]`. Liquid uses `source_volume_ml`, `receiver_volume_ml`, `spill_volume_ml`, and `in_flight_volume_ml`. Use the fit rows to judge a proposed change. Use holdout rows and complete independent runs to detect regressions. The diagnostic scorer reports residuals and liquid accounting, with no publishing authority.
