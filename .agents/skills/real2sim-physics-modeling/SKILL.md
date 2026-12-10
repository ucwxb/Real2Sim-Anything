---
name: real2sim-physics-modeling
description: Build and calibrate editable USD assets for Real2Sim-Anything and diagnose source-aligned Newton replay failures across AgiBot, EgoDex, and DROID. Use for cost-bounded tuning, asset accuracy, grasp and placement, hinges, flexible objects, liquid transfer, and independent replay acceptance.
---

# Real2Sim physics modeling

Select checks by the physical interaction visible in this episode. Bind the material region or contact surface, tool, support, moving body and destination to the scene's own asset IDs where applicable. Label the event windows and visible outcomes before fitting. Transfer the diagnostic question and the observable that could disprove it. Estimate the initial pose, material priors, grasp mode, event order and tolerances from the new source and its uncertainty. Keep an occluded feature unknown.

For a budget of ten tuning runs, follow [tuning within ten full replays](references/ten-replay-tuning.md) before launching a worker.

1. Freeze the source episode, camera calibration, timebase, units, original controls, and ordered task events. Record the hand role, manipulated part, expected contact or release, and observable outcome. Save source-only fit and holdout frame/view references before simulation. Keep the source measurements separate from simulated observations.
2. Register the metric scene and robot against several views and object states. Inspect crops of contact regions as well as the full calibrated view. Use known robot dimensions for scale and triangulate matched landmarks where visibility permits. Model visible boundaries and functional collision surfaces, including clearances, supports, cavities, and thin parts.
3. Select a mechanism by the motion the task needs. Read [mechanisms and checks](references/mechanisms.md) for asset schemas. For thin deformables, follow [textile shape, contact and transport](references/cloth-first-grasp.md). For liquid transfer, follow [vessel motion, containment and discharge](references/liquid-transfer.md). Use only the relevant recipe.
4. Run a baseline with continuous recorded actions. Distinguish the first measured image discrepancy from the first physical behavior discrepancy. Use [asset and replay diagnosis](references/asset-and-replay-diagnosis.md) when a grasp, placement, projection check or independent replay fails. Keep the incoming state from the preceding operation for any short diagnostic replay.
5. Change one implicated parameter group per probe. Record the before/after values and expected observable change. Compare against fit and holdout measurements. Preserve the best measured candidate as a fallback when a later trial regresses. Record both outcomes with the source, asset and solver fingerprints.
6. Recheck the full original-action replay and an independent run from reset at the same settings. Locate contact onset and end in the full trace before testing timing windows. Require ordered events, stable terminal state, valid physics, complete video and repeatable trajectory. Store useful diagnostics as such; promote a parameter recipe only after both runs pass. Label diagnostic footage with its measured verdict.

RoboExpand supplies the first-divergence and continuous replay method. Demo2Skill supplies mechanism-based retrieval, multiframe contact-region refinement, and accumulation of verified procedures. [RoboExpand §3.1 and appendices C–D](https://arxiv.org/html/2611.36418v2) · [Demo2Skill §3.1–3.2](https://arxiv.org/html/2611.39453)
