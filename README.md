<div align="center">

<img src="docs/images/logo.png" width="100" alt="">
<h1>Real2Sim-Anything</h1>
<p>Reconstruct editable robot scenes from video, tune their physics in Newton, and export scored tasks for policy rollouts.</p>
<p><a href="#quickstart">Run the demos</a> · <a href="https://ucwxb.github.io/Real2Sim-Anything/#replays">Watch replays</a> · <a href="docs/usage.md">Python API</a> · <a href="robots/">Robot assets</a></p>

</div>

## Replay gallery

| Transfer a pepper into a bowl | Retrieve a pen from a cup |
| :---: | :---: |
| [![Pepper transfer from an exterior camera, real above and RTX below](docs/media/pepper-preview.gif)](https://ucwxb.github.io/Real2Sim-Anything/?scene=pepper#replays) | [![Pen retrieval from the wrist camera, real above and RTX below](docs/media/pen-preview.gif)](https://ucwxb.github.io/Real2Sim-Anything/?scene=pen#replays) |

Both replays passed their task verifiers. The top row in each preview is the DROID recording and the bottom row is the synchronized Newton RTX replay. Select a preview to watch all three camera views.

## Quickstart

Run two recorded DROID tasks locally on Linux with Python 3.12 and FFmpeg. These demos use Newton Steel and SensorCamera and require no model API key. The first run downloads the calibrated Franka arm and gripper assets.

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

The commands use the first visible CUDA device. Add `--device cpu` for a CPU replay. On CUDA 12 hosts, install the matching [Warp wheel](https://nvidia.github.io/warp/v1.20/user_guide/installation.html).

| Demo | What the verifier measures | Full recording |
| --- | --- | --- |
| Close a microwave door | Gripper contact and door rotation through release | [Three views and score](docs/media/native/microwave/) |
| Pour from a transparent bottle into a cup | Bottle lift, tilt and liquid retained by the cup | [Three views and score](docs/media/native/bottle/) |

Open `runs/bottle/replay/wrist_left.mp4` to watch the pour from the gripper. Inspect `runs/bottle/grade/eval_record.json` for the transferred volume and spill. The editable USD scene is under `delivery/solution/` in each run.

## Build your own task

![From source camera views through asset reconstruction and replay refinement to a scored policy rollout](docs/images/method.jpg)

1. **Reconstruct editable assets.** Give `Pipeline.assets()` named camera videos and a task instruction to generate OpenUSD layers. For a full robot task, supply camera calibration, physical dimensions and recorded actions alongside the video. The optional SAM and EmbodiedGen adapter adds visual meshes while preserving the collision geometry. [Asset reconstruction guide](docs/usage.md#1-recover-scene-assets)
2. **Tune a scene against real footage.** Give `Pipeline.refine()` a scene, synchronized reference videos, a verifier and the properties it can change. A vision model compares matching frames after each Newton replay. Set a round budget and inspect the proposed changes, scores and API token usage. RTX is the default renderer for refinement, with SpatialRT available as an option. [Refinement guide](docs/usage.md#2-refine-a-scene-with-a-model-api)
3. **Export a task and collect trajectories.** Package the scene, action interface and verifier as a Harbor 1.4 task with `Pipeline.export()`. Use `Pipeline.rollout()` to run a model on camera observations, or replay reference actions with `oracle=True`. Each run saves the executed trajectory, camera videos and score. [Harbor and rollout guide](docs/usage.md#3-export-a-harbor-task-and-collect-policy-trajectories)

To try a model-driven rollout, set up the reconstruction environment and connect your vision API as described in the [setup guide](docs/usage.md). Then run the included slider task from the repository root.

```bash
real2sim export examples/slider --verifier examples/slider/verify.py --interactive --out runs/slider-task
real2sim rollout runs/slider-task/interactive --max-turns 6 --out runs/slider-policy
```

For more scenes, browse the [robot asset catalog](robots/) and the [workflow and physics skills](.agents/skills/) for grasping, articulated joints, cloth and liquids.

## License

The project code is licensed under [Apache 2.0](LICENSE). The robot asset catalog includes upstream notices. SpatialRT retains its [own license](docs/spatialrt/LICENSE).
