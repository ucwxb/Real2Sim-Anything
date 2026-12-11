# Release validation

The public entry points were exercised on an RTX 4090 with a provisioned Isaac Sim 6.0.1 runtime. The included Dockerfile describes building the runtime from the official base. The smoke tests used the pre-provisioned image.

| Check | Observed result |
| --- | --- |
| Compile, run and grade the ball drop | 160 physics steps, 16 camera frames, all independent checks passed, reward 1 |
| Select SpatialRT for the same ball drop | A fresh GPU replay rendered 16 frames and scored 1. All ten measured trajectory arrays exactly matched the default RTX run |
| Recover assets through the vision API | Two USD layers, a blue sphere and a supporting platform. Three billed responses with 5,200 input and 550 output tokens |
| Refine a known-match scene | The independent verifier and vision judge accepted the baseline |
| Repair a perturbed scene | Started the sphere at 0.55 m. The first replay failed. The API proposed 0.28 m and the next replay and visual review both passed |
| Run a newly exported interactive pepper task | The policy executed actions and the verifier returned reward 0 under a four-turn cap. The separate archived successful rollout is displayed on the project page |
| Run the included interactive slider via the vision API | The policy moved the carriage to the requested position and passed the independent verifier |
| Select SpatialRT for live Oracle observations | Interactive slider built a fresh RGB-D capsule, reported the SpatialRT camera backend and passed the independent verifier |
| Check the static project site | All five scene selectors loaded their videos in a browser. The joint plot followed video playback and the mobile layout fit a 390-pixel viewport |

## DROID replay gallery

All five videos pair DROID footage above Newton RTX. The two exterior cameras and wrist camera appear in the same order in both rows. For every task all six source streams have the same frame count and 15 Hz cadence. The [scene catalog](media/scenes.json) identifies the recording and includes hashes of the input videos and of the comparison. Source frames for the pepper and pen clips are 320×180, displayed in 640×360 cells.

The microwave replay reached 21.94° at frame 107 and 44.85° at frame 138. The verifier requires at least 50° from frame 138 through release. The bottle replay retained 3.33 mL in the receiving cup. These measurements grade the archived RTX trajectories shown in the gallery.

## Contact-sheet optimization

The vision pipeline labels and tiles sampled frames from each view. Writing resized pixels and labels directly into the destination grid removes the second list of full-size tiles. On one recorded wrist video, eight comparisons covered normal, repeated, reversed, uneven-grid, empty and invalid frame selections. The previous and current implementations returned identical JPEG bytes or identical validation errors for those cases.

NVIDIA Nanolize’s token counter at commit `3a1e7f5f28dba0543f3b73a80cf280a6477e3782` measured the extracted `sheet` function at **291 source tokens before and 257 after**. This measurement applies to the function’s source text. The request images stayed byte-identical in the evaluated cases. [Nanolize](https://nvlabs.github.io/nanolize/)

## Earlier runtime measurements

The host workflows now share the Newton package. Harbor export copies the runtime modules into the task and checks their fingerprint. The standalone MuJoCo replay and its verifier have been removed. That release used Newton’s SolverMuJoCo GPU backend, including coupled gripper joints and contact-force measurements. The arm controller calls inverse dynamics for gravity compensation. Recorded-source adapters use MuJoCo for forward kinematics.

Using Nanolize’s pinned tokenizer, the Python source shipped in the API and implementation packages went from 307,915 to 304,366 tokens, including the worker-name compatibility shim. These counts compare the public packages with commit `1adf6b2` and exclude tests, documentation and robot assets. They measure source size. Model API billing is recorded per request.

A fresh default-RTX ball-drop replay completed 160 Newton steps on an RTX 4090 and scored 1. The asset release passed its joint-tree, file-checksum, mesh and COLLADA texture checks after extraction.

## Recorded DROID demos

The microwave and transparent-bottle demos were initially validated with Newton Steel and SensorCamera. Their GPU replay now defaults to RTX. Both passed their original task verifiers without the MuJoCo or MuJoCo Warp packages. Steel replays recorded joint-space controls for rigid bodies and position-based liquid particles. Reconstruction and interactive Harbor policies have separate runtime requirements.

| Demo | Measurement | Evidence |
| --- | --- | --- |
| Microwave door | 20.73° at the push checkpoint and 50.28° through release, with finger contact | [Three videos and verifier record](media/native/microwave/) |
| Transparent bottle | 13.7 cm lift, 111.3° peak tilt, 88.5 mL in the cup and 21.7 mL spilled | [Three videos and verifier record](media/native/bottle/) |

The driven-slider fixture settled at 0.2400 m after 480 Steel steps. The XPBD contact fixture ran for 160 GPU steps with RTX rendering.

### Project page replays

The pepper hero uses the wrist camera from Astra rollout 5. The original verifier and the archived regrade both scored it 1.0, with a 13.1 cm lift followed by release and settling in the goal. The RTX replay uses all 125 recorded body poses at 15 fps, rendered at 1280 × 720 with eight subframes per frame. The SHA-256 of the recorded body trajectory is `dac10f73b0711e3b89f0016d1e0398b6443d7f90515274b894930c30c13f1133`.

The project gallery pairs both external cameras and the wrist camera on the same 15 fps timeline. The bottle and microwave RTX views replay the Newton Steel trajectories graded above. The bottle replay also uses the recorded water particles.
