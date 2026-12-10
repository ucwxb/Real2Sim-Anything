# Two DROID replays

After the [Quickstart installation](../../README.md#quickstart), run either command from the repository root.

| Scene | DROID episode | Recorded actions | Command |
| --- | --- | --- | --- |
| [Close the microwave door](https://ucwxb.github.io/Real2Sim-Anything/?scene=microwave#replays) | TRI, 2023-10-17 16:19:46 | 170 camera frames at 15 Hz | `python examples/droid/run.py microwave --out runs/microwave` |
| [Pour from a transparent bottle into a cup](https://ucwxb.github.io/Real2Sim-Anything/?scene=bottle#replays) | TRI, 2023-10-19 16:34:44 | 352 camera frames at 15 Hz | `python examples/droid/run.py bottle --out runs/bottle` |

Each scene includes its editable USD assets, recorded robot controls, camera calibration and verifier. The first run downloads about 36 MB of calibrated robot geometry, verifies its SHA-256 digests and caches it for both demos. Replay uses local Newton physics and the recorded actions and incurs no model API charge. Use a fresh output directory for each run. Add `--prepare-only` to generate the USD delivery on the host without launching the GPU simulator.

The two exterior cameras and wrist camera are saved as MP4s in `replay/`. The same directory contains `robot_trajectory.npz` and, for the bottle, `scene-particle-trajectory.npz`. Open `grade/eval_record.json` for the evaluation. The microwave verifier measures gripper contact and how far the door closes at the recorded push and release. The bottle verifier measures bottle motion and how much liquid remains in the receiving cup. Both demos passed their original task verifiers. The [full three-view recordings and evaluations](../../README.md#measured-replay-results) show the measured outcomes, including the liquid that spilled.

Export the prepared bottle scene for interactive policies with:

```bash
real2sim export runs/bottle/delivery --verifier runs/bottle/delivery/verify.py --out runs/bottle-harbor --interactive
```

The recordings are from [DROID, Khazatsky et al.](https://droid-dataset.github.io/). Robot geometry is fetched from the [calibrated Franka/Robotiq model](https://github.com/lingxiao-guo/GPT6-real2sim/tree/736da5c2c6da040a653e581b8f8052ae5559ad51/real2sim_ep0) at the revision pinned in the runner. [robot-files.json](robot-files.json) lists the exact inputs. Upstream terms apply to these assets.
