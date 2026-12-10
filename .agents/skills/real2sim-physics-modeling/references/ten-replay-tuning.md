# Tuning within ten full replays

Use this workflow when the scene has a ten-run budget. One slot means launching a full-episode physics evaluation, including the first baseline, full reruns after physics failures and independent reset verification. Resuming only capture from a sealed checkpoint for the same compiled candidate uses the original simulation slot. Track the render and any accompanying API costs even when resuming capture. Preserve the campaign's acceptance gates for every candidate.

## Before the first launch

1. Freeze the source clock, camera calibration, robot controls, task event order and fit and holdout landmarks. Mark the observable intervals for each manipulated body, including acquisition, carry, release or stable rest when present. Use the [mechanism recipes](mechanisms.md) for articulated, deformable and fluid assets.
2. Use calibrated source images and known robot dimensions to check task-critical geometry before starting Newton. Inspect the actual composed USD collider and visible surface for initial support, gripping thickness and orientation, finger clearance, rim or cavity dimensions, and mechanical travel as applicable. Prefer stable landmarks on static surfaces to separate pose and camera errors. Use the opening command and measured aperture as separate input and output signals.
3. Retrieve prior evidence by mechanism and contact mode, with embodiment, gripper, asset size range and solver compatibility as filters. Good starting groups include thin-object pinch, rim seating and support after release. Reuse the measured features and checks. Refit instance-specific dimensions and initial poses. A near-pass provides diagnostic evidence and remains labeled with its unresolved gate.
4. Record the slot cap and diagnostic allowance with the scene before launch. Verify that the execution path can stop within the cap, including restarts and independent repeats. For `r2s_newton.workflows.native_run`, set both `--rounds 10` and `--max-full-replays 10` when both budgets are ten. Resume with the same scene ledger.

## Spend full replays only when they test new evidence

| Full replay slots | What to do |
| --- | --- |
| 1 | Run the candidate with the original controls from reset. Locate the earliest projection, physical behavior and acceptance discrepancies separately. Preserve the full trace and videos as the comparison baseline. |
| 2–4 | Address the first physical or measurement blocker, whichever prevents a reliable diagnosis. Test candidate geometry or calibration locally before promoting a change. Keep the last strongest baseline. |
| 5–7 | Address the next blocker once the previous event holds. Change a single implicated group per trial. Run the complete sequence only for candidates that pass their diagnostic checks. |
| 8–9 | Confirm the strongest candidate against the frozen holdout and the terminal object state. Branch from an earlier candidate if the latest one regressed. |
| 10 | Reserve one slot for independent full verification of a candidate that passes its first complete evaluation. Use an independent slot immediately at the first qualifying result. If that repeat fails, it still consumes a slot. Keep the last available slot reserved for verification while proposing revisions. |

The ranges are a planning default. Skip stages that already have convincing evidence and stop immediately on qualified delivery. Once no candidate can use the remaining slots and still undergo a qualifying independent reset, save the best evidence and report the blocker.

## Screen the likely cause before launching again

- **Projection or visibility only.** Reopen the existing synchronized footage and measure the disputed frame and view at full resolution. Use the same physical landmark, check occlusion, and corroborate with another view when possible. Reuse existing traces for event review. Camera-only rendering can reuse frozen solver states when the supported capture path verifies compatible inputs. The existing render checkpoint path restores an exact compiled candidate.
- **Missed contact.** Check free-space tracking first. If the fingers reach their commanded opening, compare the actual pad surfaces with the target grip segment at approach and closure. Test a source-supported initial pose or collider edit. If the grip establishes and then slips, use the contact trace to distinguish geometry, aperture timing and material response.
- **Wrong placed state.** Compare object orientation, supporting pair and held state through release and settling. For lids and trays, determine support on the base, rim, or a neighboring object with named pairs and geometry. Certify the required final attitude on a holdout frame.
- **Behavior agrees and independent runs disagree.** Localize the first difference by state field and named body with `repeat-check.json` and the trajectory files. Verify identical controls, clock, compiled candidate and runtime settings. Use the signed contact distances, force timing and task-object motion to choose a solver or asset probe. Apply the configured trajectory gate.
- **Uncertain material property.** Start from an evidence-supported range and test sensitivity of a measured response such as slip or settling. If distinct values produce equivalent responses within source uncertainty, preserve the range. This adapts the parameter-uncertainty principle from BayesSim while using only the few measurements available here. [BayesSim](https://arxiv.org/abs/1906.01728)

A local probe can use analytic geometry, archived frames or an available short replay. For a short replay, use the incoming state under the same candidate and controls, or reproduce its prefix from reset if no compatible checkpoint exists. Mark a lower-fidelity probe as diagnostic. Promote a candidate only when it improves the failing measurement beyond its uncertainty or resolves a discrete event without regressing the completed prefix. Before spending another full slot on a persistent failure, require a new observable or a different testable hypothesis. A duplicate candidate may still run in an independent repeatability or infrastructure test, which uses the relevant budget.

## Verify cost and quality

- Record the scene, full replay count, probe count, failed launches, API token and RMB receipts, and GPU time including rendering. For a pilot, set a separate diagnostic allowance, for example up to six short GPU probes per scene. Record paid diagnosis and API retries even if they contribute zero full physics slots.
- Record which stages call the model API, which stages run locally, and where the authoring agent's usage is recorded. For token-cost comparisons, capture each request's stage, model, input, cache reads, cache writes when reported, output and usage status. If the agent authors scene code itself, log that usage separately at the asset-stage boundaries. Mark missing receipts as unknown and retain the live rate card used to convert verified counts.
- Compare comparable scenes and frozen gates. Report qualified scenes by ten runs, GPU-hours, API RMB, and total cost per accepted scene across the entire group, including failed scenes. With zero accepted scenes, report campaign spend and the zero denominator. A historical ten-round slice from `python -m r2s_newton.workflows.native_cost --out BATCH --through-round 10` is useful context. Its round numbers include candidate rounds and are a different accounting unit from the ten execution slots here.
- Before delivery, verify a complete original-action replay and a fresh reset replay on the same frozen candidate with the required frame decode, physics, source event, terminal state and trajectory checks. Save the verified procedure with its applicability, parameter bounds, and evidence.
