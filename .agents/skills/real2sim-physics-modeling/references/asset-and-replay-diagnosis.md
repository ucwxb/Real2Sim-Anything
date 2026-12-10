# Asset and replay diagnosis

## Find the first meaningful difference

Read the same source frames in all available views. Follow the interacting bodies through the phases labeled in the source. For a grasp, include the gripper and manipulated object in the same comparison. For a supported push or rotation, include the contacting tool, moving surface and its support. Record the earliest image discrepancy, the earliest physical state discrepancy and the first rejection by the verifier. They can occur at different times.

Use the frozen source labels in `source_checks.json` with `comparison.json`, `event-audit.json` and `output/robot_trajectory.npz`. Follow the contact through the full trace when sampled frames are ambiguous. Compare command and measured finger opening separately and check hand tracking before contact. A matched hand path can coexist with an empty grasp. A visible overlap can coexist with clearance or one-sided support.

## Check the asset before tuning dynamics

| Question | Evidence and next probe |
| --- | --- |
| Is the discrepancy in the image geometry? | Check fixed landmarks and robot dimensions across calibrated views. For a suspect frame, use one full-resolution crop with source and simulated frame IDs and mark the same physical feature in each. A silhouette center is view-dependent under occlusion. Fit pose or size using corresponding features and confirm on a held-out view or frame. |
| Is the USD body's initial pose or shape wrong? | Measure the functional dimensions and support height in source coordinates. Check the actual composed USD and its collision shapes. For a pen or wrapper, measure the gripping segment, its orientation and pad clearance. For a ring, tray, lid or pot, check collision profiles, rim and base heights, and room to settle. Keep the source world frame and recorded controls fixed during an asset-only probe. |
| Did the solver make the intended contact? | Measure named pad–object and asset–asset pairs in source time. Inspect signed distance, force and persistence separately. Check `output/asset-contacts.npz` when an audit lacks evidence for a pair, including pairs between two moving assets. A near-zero signed gap supports surface proximity or contact, depending on the record. Use the object attitude, support and stability after release to judge seating. |
| Are material or inertial parameters implicated? | First verify support geometry, pad clearance and tracking. Use observable slip, bounce, deflection, or settling to constrain one parameter group such as friction, compliance, mass/inertia or damping. Keep properties that the recording cannot resolve as bounded priors with provenance. |

Before spending a full rollout on an asset edit, record the target feature, the source frames and views, the observed value or range, the exact authored change, the expected effect on the failed event and the checks the edit should preserve. Keep appearance and collider edits separable. Compare the earliest failure and the later behavior against the same baseline, including whether the manipulated object actually moved.

## Preserve the best measured candidate

- Keep the source-aligned best candidate and the latest candidate available by round and compiled key. A later complete video can show a worse physical outcome. If the latest candidate regresses, branch the next probe from the last stronger baseline and record why it is stronger.
- Record event agreement, numerical source checks and independent repeatability separately. When both runs match the source, use `repeat-check.json` and compare the underlying traces by named body and contact pair. Record task-object translation and rotation, terminal state and contact timing. Distinguish peak force differences from persistent force differences and distinguish manipulated objects from background bodies. Preserve the configured acceptance verdict.
- For a numerical source rejection that conflicts with visible behavior, inspect the flagged frame and view first. A second localization with a known visible landmark, pixel or metric residual, and explicit occlusion status can tell a bad label from a real registration error.
- Use a complete independent reset on the same frozen candidate for final acceptance. Keep reusable procedures and evidence from near passes with their unresolved gates. Register a parameter recipe as qualified after the scene passes its configured checks.

### A hinged link stalls during a recorded push

Read the moving-link near-contact pairs in the event audit on the source frame clock. Compare the finger, housing, and stop shapes during the push and after withdrawal. Use the collision margin and registration uncertainty to identify pairs for inspection. The first and last observations can span separate contacts. Inspect the signed gap and per-substep trace before editing a collision shape. Test the implicated clearance separately while preserving the source commands and camera calibration. Check the angle and free-edge position both when the source reaches its stop and after withdrawal.
