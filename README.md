<div align="center">

<img src="docs/images/logo.png" width="134" alt="Real2Sim-Anything emblem">
<h1>Real2Sim-Anything</h1>
<p><strong>From manipulation video to a robot task you can run and score.</strong></p>
<p><a href="https://ucwxb.github.io/Real2Sim-Anything/">Project &amp; replays</a> &nbsp;·&nbsp; <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp; <a href="docs/usage.md">Python API</a> &nbsp;·&nbsp; <a href="robots/">Robot catalog</a> &nbsp;·&nbsp; <a href="https://github.com/ucwxb/Real2Sim-Anything/releases/tag/robot-assets-v1">Asset release</a></p>

</div>

![Illustrated pipeline from source views through asset and physics refinement to an executed policy trajectory](docs/images/method.jpg)

## How it works

1. **Reconstruct assets.** Supply named camera views and an instruction. Recover editable OpenUSD geometry, appearance and physical properties. Material review guides cloth and fluid authoring.
2. **Refine against the recording.** Replay the interaction in Newton. A vision API compares aligned camera frames, proposes a bounded edit and checks the next replay alongside the task verifier. The renderer defaults to RTX. SpatialRT is optional.
3. **Export and roll out.** Package the scene, action interface and verifier as a Harbor 1.4 task. Replay recorded Oracle actions or let your model act on observations. Each rollout saves measured trajectories, videos and a score.

## Replay gallery

[![Three camera views of the pepper transfer, with the DROID recording above and Newton RTX below](docs/media/pepper.jpg)](https://ucwxb.github.io/Real2Sim-Anything/#replays)

Open the [replay explorer](https://ucwxb.github.io/Real2Sim-Anything/#replays) to switch between five tasks. The top row shows recorded DROID video and the bottom row shows Newton RTX at the matching frame. Each column uses the same camera. The pepper and pen Oracle replays passed. The towel, bottle and microwave recordings in this RTX gallery are earlier attempts. The [measured replay results](#measured-replay-results) include both newly passing DROID demos. A separate [model-driven pepper transfer](https://ucwxb.github.io/Real2Sim-Anything/#policy) passed all five task checks and includes a synchronized seven-joint trace.

## Quickstart

Install the native recorded-action runtime on Linux with Python 3.12 and FFmpeg. The two DROID examples use Newton to read the robot description, simulate the recorded controls and render the three calibrated cameras.

```bash
git clone https://github.com/ucwxb/Real2Sim-Anything.git
cd Real2Sim-Anything
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[steel]'
export PXR_WORK_THREAD_LIMIT=1
python examples/droid/run.py microwave --out runs/microwave
python examples/droid/run.py bottle --out runs/bottle
```

Use `--device cpu` for a CPU replay. For CUDA 12 hosts, install the matching [Warp CUDA 12 wheel](https://nvidia.github.io/warp/v1.20/user_guide/installation.html). Each demo writes the editable delivery, measured body poses, a video for each camera and the original task verifier’s result under the run directory. Use `--prepare-only` to export just the scene and calibrated robot.

## Native runtime coverage

| Path | Execution |
| --- | --- |
| Recorded DROID controls | Newton 1.9 Steel runs the articulated arm and coupled Robotiq fingers. `Pipeline.replay_recorded` captures the solved poses with Newton SensorCamera. |
| Liquid | The position-based particle solver uses the live vessel poses from Steel. Replay saves the particle positions and vessel transforms alongside the rigid trajectory. |
| RTX replay | The Isaac adapter uses Newton XPBD and renders the USD state with Replicator RTX. Install `.[native]` and build `src/r2s_newton/Dockerfile` for this path. A rigid contact fixture covers the complete score and video path. |
| Migration scope | The archived gallery shows the published RTX replays. The host reconstruction and qualification tools, breakable constraints and interactive Harbor policy path still need migration or qualification for the full workflow. The Steel path currently accepts recorded joint-space controls for rigid and PBF liquid scenes. |

### Measured replay results

| Fixture | Execution | Original verifier |
| --- | --- | --- |
| Rigid contact | 160 GPU steps, XPBD with RTX | Passed |
| Driven slider | 480 steps, Steel with Newton camera | Settled at 0.2400 m, passed |
| DROID microwave | 169 recorded actions, 170 video frames per view | Passed. Finger contact, 20.73° at the push checkpoint and 50.28° through release. |
| DROID transparent bottle | 351 recorded actions, 352 video frames per view | Passed. Bottle lift 13.7 cm, peak tilt 111.3°, receiver volume 88.5 mL. |

Watch the complete Newton SensorCamera replays or inspect their scores.

| Demo | Exterior 1 | Exterior 2 | Wrist | Evaluation |
| --- | --- | --- | --- | --- |
| Close the microwave | [Watch](docs/media/native/microwave/exterior_1_left.mp4) | [Watch](docs/media/native/microwave/exterior_2_left.mp4) | [Watch](docs/media/native/microwave/wrist_left.mp4) | [JSON](docs/media/native/microwave/eval_record.json) |
| Pour from a transparent bottle into a cup | [Watch](docs/media/native/bottle/exterior_1_left.mp4) | [Watch](docs/media/native/bottle/exterior_2_left.mp4) | [Watch](docs/media/native/bottle/wrist_left.mp4) | [JSON](docs/media/native/bottle/eval_record.json) |


## Resources

| Resource | What you get |
| --- | --- |
| [Robot catalog](robots/) | URDF entry points grouped by robot type, release coverage and upstream notices |
| [Rendering guide](docs/spatialrt.md) | RTX and SpatialRT setup, baking and camera output |
| [Recorded-action campaigns](docs/campaign.md) | Source-aligned reconstruction and repair for contact, cloth, hinges and fluids |
| [Workflow skill](.agents/skills/real2sim-workflow/SKILL.md) and [physics skill](.agents/skills/real2sim-physics-modeling/SKILL.md) | Reusable instructions for running and diagnosing scenes |
| [Validation notes](docs/validation.md) | Independent checks, observed scores and performance measurements |

## License

The project code uses [Apache 2.0](LICENSE). Robot models carry their upstream notices in the asset release. The optional renderer retains its [SpatialRT license](docs/spatialrt/LICENSE). Datasets and simulator images retain their respective terms.
