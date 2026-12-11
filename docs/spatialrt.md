# Select a renderer

RTX is the default for reconstruction, scene refinement, replay and live policy observations. To use SpatialRT, build its CUDA extension and select it explicitly. The default installation and RTX examples do not require SpatialRT.

```bash
git clone https://github.com/SHAILAB-IPEC/SpatialRT SpatialRT
git -C SpatialRT checkout c99a9f7f6d826ff9f025a8ebf33d811b96509f4e
git -C SpatialRT apply "$PWD/docs/spatialrt/depth-layers.patch"
mkdir -p SpatialRT/spatialrt/_bin
nvcc -O3 -arch=sm_89 --use_fast_math --shared -DSPATIALRT_EXPORTS=1 \
  -Xcompiler -fPIC -cudart static SpatialRT/csrc/splitspace_kernels.cu \
  -o SpatialRT/spatialrt/_bin/libspatialrt_cuda_sm89.so
export R2S_SPATIALRT_DIR="$PWD/SpatialRT"
real2sim run examples/ball_drop --verifier examples/ball_drop/verify.py \
  --out runs/drop-spatial --renderer spatialrt
```

The build example targets an RTX 4090. Choose the CUDA architecture and matching shared-library suffix for your GPU. A runtime-compatible GPU, CUDA build tools and Python dependencies from the simulator image are required.

With Python, construct `Pipeline("runs/experiment", renderer="spatialrt", spatialrt_dir="SpatialRT")`. With the CLI, `--renderer rtx|spatialrt` is available on `run`, `replay`, `reconstruct`, `refine` and `rollout`. Asset inventory from original footage and Harbor packaging do not render images.

For offline reconstruction, Newton records the actual body and particle states. On the first SpatialRT render for a compiled scene, RTX bakes static color and depth probes. The capsule is cached by the compiled scene key. SpatialRT renders the moving scene against the bake, using the recorded camera transforms. A changed compiled scene gets a new capsule. The result includes a video per camera and `camera-backend.json` with the renderer, frame count and trajectory fingerprint. The verifier checks these against the encoded files and sealed state. Refinement reads the selected renderer’s videos.

For an interactive rollout the selection controls the policy’s **live observations**. The first SpatialRT run can build a missing capsule using a reference replay before requesting an action. The independent archived rollout video still uses RTX. Materials, occlusion boundaries and particle appearance can differ across engines. The [project gallery](https://ucwxb.github.io/Real2Sim-Anything/#replays) shows matched trajectories and viewpoints.

### Switch renderers on a recorded DROID scene

Keep the Steel delivery and its replay directory together. Render both camera backends from the same saved body and particle states:

```bash
real2sim render-recorded runs/microwave/delivery --evidence runs/microwave/replay --out runs/microwave --renderer rtx
real2sim render-recorded runs/microwave/delivery --evidence runs/microwave/replay --out runs/microwave --renderer spatialrt --spatialrt-dir SpatialRT
```

The command prints the output directory for each backend. Both contain one MP4 per USD camera and a camera receipt with the trajectory hash. Use `--gpu INDEX` to select a rendering GPU. These commands use the Newton simulator Docker image and FFmpeg. For a new delivery, `examples/droid/run.py` accepts the same backend and GPU options.

In the [scene gallery](https://ucwxb.github.io/Real2Sim-Anything/#replays), choose RTX or SpatialRT next to **Simulation**. The large view and all three camera pairs switch at the current frame.

### Publish a synchronized gallery comparison

In Scene replays, the main view and all three camera panels share one video clock. To add SpatialRT to an existing real/RTX gallery video, pass the three SpatialRT MP4s from the same recording in gallery order. The first view is the large one, followed by the lower-left and lower-right views.

```bash
python examples/pack_replay.py microwave-multiview.mp4 \
  "$views/exterior_1_left.mp4" "$views/exterior_2_left.mp4" "$views/wrist_left.mp4" \
  --out docs/media/microwave-renderers.mp4
```

Set `views` to the SpatialRT output directory printed by `real2sim render-recorded`. The packer checks each input's frame count, resolution and presentation timestamps before writing the comparison.
