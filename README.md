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

Open the [replay explorer](https://ucwxb.github.io/Real2Sim-Anything/#replays) to switch between five tasks. The top row shows recorded DROID video and the bottom row shows Newton RTX at the matching frame. Each column uses the same camera. The pepper and pen Oracle replays passed. The towel and bottle Oracle replays scored zero. The round-11 microwave repair also scored zero on regrading: the door reached 44.85° at the release milestone. A separate [model-driven pepper transfer](https://ucwxb.github.io/Real2Sim-Anything/#policy) passed all five task checks and includes a synchronized seven-joint trace.

## Quickstart

Use Linux, Python 3.12, Docker with the NVIDIA Container Toolkit, an RTX GPU with at least 16 GiB free, and host installations of `nvidia-smi`, `ffmpeg` and `ffprobe`.

```bash
git clone https://github.com/ucwxb/Real2Sim-Anything.git
cd Real2Sim-Anything
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[reconstruction]'
docker build -f src/r2s_newton/Dockerfile -t real2sim-newton:6.0.1 src/r2s_newton
```

Replay either DROID scene with its recorded controls and three calibrated cameras.

| Demo | Run from the repository root | Recording and RTX |
| --- | --- | --- |
| Close the microwave door | `python examples/droid/run.py microwave --out runs/microwave` | [Watch the hinge replay](https://ucwxb.github.io/Real2Sim-Anything/?scene=microwave#replays) |
| Pour from a transparent bottle into a cup | `python examples/droid/run.py bottle --out runs/bottle` | [Watch the liquid replay](https://ucwxb.github.io/Real2Sim-Anything/?scene=bottle#replays) |

Each run writes three videos to `replay/` and a score to `grade/eval_record.json`. See the [demo guide](examples/droid/) for inputs, grading criteria and Harbor export. The [API guide](docs/usage.md) walks through configuring a vision endpoint, reconstructing assets, refining a scene and running an interactive policy.

## Code layout

Use [`real2sim.Pipeline`](src/real2sim/api.py) from Python or the `real2sim` CLI. [Newton](src/r2s_newton/) compiles USD, steps physics, renders observations and grades rollouts. Its [workflows](src/r2s_newton/workflows/) package handles asset generation, model calls and repair campaigns on the host. Exported Harbor tasks include the Newton runtime and their verifier. Newton runs both scene replay and policy simulation. Newton’s CUDA SolverMuJoCo handles rigid bodies and contacts. The controller uses MuJoCo for arm gravity compensation and coupled finger joints. DROID preparation also reads MJCF and computes robot kinematics with the MuJoCo Python package. Cloth uses Newton VBD and the liquid demo uses a position-based fluid solver.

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
