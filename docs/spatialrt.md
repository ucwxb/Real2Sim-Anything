# Select a renderer

RTX is the default for reconstruction, scene refinement, replay and live policy observations. To use SpatialRT, build its CUDA extension and select it explicitly. The default installation and RTX examples do not require SpatialRT.

```bash
git clone https://github.com/SHAILAB-IPEC/SpatialRT SpatialRT
git -C SpatialRT checkout c99a9f7f6d826ff9f025a8ebf33d811b96509f4e
git -C SpatialRT apply "$PWD/third_party/spatialrt/depth-layers.patch"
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
