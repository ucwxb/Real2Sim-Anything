# <img src="docs/images/logo.png" width="44" alt=""> Real2Sim-Anything

Turn manipulation videos into editable OpenUSD assets, tune scene physics against the recording in Newton, and export scored Harbor tasks for policy rollouts.

[Project page](https://ucwxb.github.io/Real2Sim-Anything/) · [Python API](docs/usage.md) · [Robot assets](robots/)

## Quickstart

Replay two DROID tasks with their recorded Franka controls. Use Linux, Python 3.12 and FFmpeg. Both demos run locally without an API key.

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

Open `runs/bottle/replay/wrist_left.mp4` to see the pour, or `runs/bottle/grade/eval_record.json` to check how much water reached the cup. Each run also saves the editable scene in `delivery/solution/`. The demos use Newton Steel with RTX by default and require the [GPU runtime](docs/usage.md). Use `--renderer spatialrt` to select SpatialRT, or [switch backends on a saved trajectory](docs/spatialrt.md#switch-renderers-on-a-recorded-droid-scene). For a local Steel run with SensorCamera, add `--device cpu`. CUDA 12 hosts need the matching [Warp wheel](https://nvidia.github.io/warp/v1.20/user_guide/installation.html).

The optional [robot release](https://github.com/ucwxb/Real2Sim-Anything/releases/tag/robot-assets-v1) includes single-arm and dual-arm Franka Panda URDFs. The DROID demos fetch and cache their own checksum-pinned Franka and Robotiq 2F-85 model to match the recorded gripper and camera calibration. [Robot catalog](robots/)

## Replay gallery

[![DROID and Newton RTX shown side by side for a pepper transfer and a pen retrieval](docs/media/replay-preview.gif)](https://ucwxb.github.io/Real2Sim-Anything/#replays)

DROID footage on the left, Newton RTX on the right. The loop shows the gripper placing a pepper in a bowl, then picking a pen out of a cup. [Watch the full replays](https://ucwxb.github.io/Real2Sim-Anything/#replays)

## Connect a model API

Asset generation, visual review and policy rollouts can each use a different vision model. Assign provider profiles to the `assets`, `judge` and `rollout` roles. The client supports these request formats.

| API format | TOML `protocol` | POST path appended to `base_url` |
| --- | --- | --- |
| OpenAI Responses | `responses` | `/responses` |
| OpenAI-compatible Chat Completions | `chat` | `/chat/completions` |
| Anthropic-compatible Messages | `messages` | `/messages` |

Copy [the provider template](examples/api.toml) to `my-api.toml`. Set `base_url` to the endpoint prefix (including `/v1` where required), choose a vision model your provider serves, and set the environment variable named by `key_env`. Select the file before running the pipeline.

```bash
export R2S_API_CONFIG="$PWD/my-api.toml"
```

With the [reconstruction environment](docs/usage.md#quickstart) installed, call the same pipeline from Python. Replace the path and instruction with your recording.

```python
from real2sim import Pipeline

assets = Pipeline("runs/assets").assets(
    {"external": "recordings/table.mp4"},
    instruction="Recover the bottle and the receiving cup.",
)
```

Use `Pipeline.refine(config, rounds=10)` for API-guided scene adjustment. Use `Pipeline.export(..., interactive=True)` to build the Harbor task, then `Pipeline.rollout(task, max_turns=10)` to collect a scored trajectory. [Configuration and runnable examples](docs/usage.md)

## Use your own recordings

1. **Build assets.** Pass named camera videos and an instruction to `Pipeline.assets()` to generate editable USD layers. For a full robot task, supply camera calibration, dimensions and recorded controls. [Asset guide](docs/usage.md#1-recover-scene-assets)
2. **Tune the scene.** Give `Pipeline.refine()` the source videos, a verifier and the properties it can change. Each round compares matching camera frames, tests a change in Newton and records the score and API usage. RTX is the default renderer for refinement. SpatialRT is optional. [Refinement guide](docs/usage.md#2-refine-a-scene-with-a-model-api)
3. **Collect trajectories.** Package the scene and verifier with `Pipeline.export()`. Run `Pipeline.rollout()` with your model API or recorded Oracle actions to save videos, trajectories and a task score. [Harbor example](docs/usage.md#3-export-a-harbor-task-and-collect-policy-trajectories)

![Pipeline from camera recordings through editable USD assets and Newton scene refinement to Harbor policy rollouts](docs/images/method.jpg)

[Workflow and physics skills](.agents/skills/)

## Citation

If you find Real2Sim-Anything useful in your research, please cite [e2RUA](https://arxiv.org/abs/2612.10501).

```bibtex
@misc{zhang2026e2rua,
  title={e2RUA: Evaluating and Evolving Vision-Language Robot-Use Agents},
  author={Bohua Zhang and Weimin Ouyang and Yi Zhang and Xiaobao Wei and Jiajun Cao and
          Kai Tang and Jixian Wu and Jing Xie and Ziyi Wang and Zhimo Song and Tinghao
          Wang and Zhiyuan Qin and Yong Dai and Jingming Zhang and Shiji Zhou and
          Fangyuan Zhao and Xiaozhu Ju and Jian Tang and Shanghang Zhang},
  year={2026},
  eprint={2612.10501},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.10501},
}
```

Project code is licensed under [Apache 2.0](LICENSE). Robot assets and [SpatialRT](docs/spatialrt/LICENSE) retain their upstream licenses.
