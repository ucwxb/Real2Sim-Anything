---
name: real2sim-workflow
description: Use when reconstructing editable USD assets from videos, configuring an API-guided scene repair, or exporting and evaluating an interactive Harbor policy with Real2Sim-Anything.
---

# Operate a Real2Sim pipeline

Use the installed `real2sim` command or import `Pipeline` from `real2sim`. Locate the repository [quickstart and API examples](../../../README.md) and the [recorded-action campaign guide](../../../docs/campaign.md). Select the entry point that matches the evidence already available.

1. **Reconstruct assets.** Register named synchronized RGB views and supply a manipulation instruction. Run `assets`. Inspect the metric inventory, body frames, collision geometry, initial material and all generated USD layers. Preserve visible uncertainties. For a mesh-generating runtime, keep the accepted visual binding and its crop together.
2. **Fit a scene.** Select RTX by default or request SpatialRT explicitly and record its capsule identity. Keep the same backend when comparing candidate repairs. Freeze camera calibration, action timing, source events and independent scoring criteria. For an authored delivery, specify the editable attribute, units and physical bounds in a refinement JSON. Run `refine` with a bounded round count. Compare the first erroneous event from multiple views, consult the [physics modeling skill](../real2sim-physics-modeling/SKILL.md), and retain round evidence even on failure. For calibrated DROID input, use `reconstruct` to assemble and tune the full task.
3. **Export and roll.** Export an interactive Harbor task with an independent verifier and reference controls. Run the recorded Oracle and API policy in separate directories, with the same sealed scene and conditions. Read the task score, per-check measurements, action sequence, measured trajectory and camera videos. Keep policy input/output archives private when publishing replay media.
4. **Record cost.** Aggregate the recorded usage from the selected stage, model and episode. Use the applicable input, cached-input and output prices. Mark missing receipts as unknown. Label the authored Oracle, independently graded policy and unverified diagnostic separately in public results.
