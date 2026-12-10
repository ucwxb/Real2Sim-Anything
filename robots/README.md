# Robot asset catalog

[Download the complete URDF archive](https://github.com/ucwxb/Real2Sim-Anything/releases/download/robot-assets-v1/real2sim-robot-assets-v1.tar.gz) · [SHA-256 checksums](https://github.com/ucwxb/Real2Sim-Anything/releases/download/robot-assets-v1/SHA256SUMS) · [Machine-readable catalog](catalog.json)

The archive contains 25 robot descriptions grouped by morphology. Each model folder has a portable `robot.urdf`, its geometry, provenance and upstream license. Choose a model by its entry point below. The source identifier distinguishes variants such as the single arm and dual-arm Panda.

| Robot type | Models |
| --- | ---: |
| [Single arms](arms/) | 11 |
| [Bimanual robots](bimanual/) | 2 |
| [Hands and grippers](hands/) | 5 |
| [Humanoids](humanoids/) | 3 |
| [Quadrupeds](quadrupeds/) | 4 |

Extract and validate with Python 3.11 or newer.

```sh
tar -xzf real2sim-robot-assets-v1.tar.gz
python3 real2sim-robot-assets-v1/verify.py real2sim-robot-assets-v1
```

Validation checks each kinematic tree, referenced meshes, COLLADA image paths and per-file checksums. Robot coordinates and joint limits come from each source model. To use one in a recorded task, register the robot and cameras to that episode and map the action channels before replay.

The catalog covers the distributed subset of the source collection. Archive entries retain their respective upstream licenses. Model notices describe the URI and simulator-extension edits.
