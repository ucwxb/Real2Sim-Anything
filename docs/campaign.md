# Recorded-action reconstruction

Use the DROID adapter when a multi-view episode includes synchronized observations, recorded gripper and joint actions, and camera calibration. The portable refinement API in the README also accepts authored deliveries from other sources.

1. Prepare a DROID episode under `$R2S_INPUTS/droid/droid_<name>/`. The [raw importer](../r2s_batch/prepare_droid_raw.py) takes the downloaded episode directory, destination, instruction and a provenance JSON file. It writes `source.json`, `trajectory.npz`, three named camera videos and the raw calibration inputs.
2. Set `R2S_DROID_MJCF` to the calibrated Franka/Robotiq MJCF for this recording. Its joint, finger-pad, camera and TCP names must match the [DROID adapter](../r2s_batch/droid.py). Reuse the recorded source clock across all views.
3. Configure the model roles in [api.toml](../examples/api.toml). Install SAM and EmbodiedGen and provision the model weights if using generated visual meshes. Their Python runtime runs separately from the reconstruction package. Set the runtime paths and scene name in your own campaign configuration.
4. Run `real2sim reconstruct campaign.json --out runs/campaign --rounds 10 --workers 1`. Re-running the same command reuses frozen input, reviewed assets and completed scene receipts. The tool rejects incompatible source inputs. Use a new run directory when changing the episode or model.

```json
{
  "runtime": {
    "python": "python",
    "python_path": [],
    "sam_weights": "models/sam3.pt",
    "embodied_model": "models/embodiedgen",
    "gpu_wait_seconds": 1200
  },
  "scenes": [{
    "scene": "droid_my_episode",
    "kind": "deformable",
    "compare_procedural": false
  }]
}
```

The optional `kind` selects a task-critical asset from the frozen inventory. A cloth task tests contact, lifted area, strain and placement. A liquid-transfer task tests source and receiver containment, vessel motion and discharge. Rigid and hinged objects use the contact and replay gates. The [physics skill](../.agents/skills/real2sim-physics-modeling/SKILL.md) gives the diagnostics and escalation order. A complete run can end with a failed or inconclusive verdict.

Scene-level status and comparison summaries live under `embodiedgen/<scene>/` in the output directory. Particle replay evaluations live under `scene-replays/embodiedgen/<scene>/`. Full delivery export requires the authored scene, reference controls, instruction and independent task verifier. Partial diagnostics alone do not establish task success.
