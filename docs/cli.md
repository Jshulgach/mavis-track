# CLI reference

Use `mavis` or `mavis-track` with the same arguments. The desktop product name is **MaViS**; the PyPI distribution remains `mavis-track`.

The primary command is `mavis-track`. The `handtracker` alias remains
for compatibility. Use `mavis-track COMMAND --help` for all options.

| Command | Purpose |
| --- | --- |
| `demo` | One camera or video; no calibration; requires GUI extra |
| `models [MODE ...]` | Prefetch verified [MediaPipe Tasks models](installation.md#mediapipe-models) for offline inference |
| `gui --backend webcam` | Advanced multi-camera inference dashboard |
| `gui --backend optitrack` | Advanced OptiTrack inference dashboard |
| `gui --studio --backend webcam` | Explicit single-camera/video Studio |
| `gui --playback RECORDING` | [Playback](playback.md) from a camera folder, manifest or playback bundle |
| `calibrate --backend webcam` | Capture and validate ChArUco calibration |
| `replay-calibration --backend optitrack --latest` | Recompute the active calibration from the latest complete saved observations |
| `board --backend webcam` | Generate calibration board |
| `cameras --backend webcam` | Preview capture devices |
| `record` | Record hands, or synchronized hands/body with `--mode hand-body` |
| `capture` | Headless webcam or OptiTrack video service for a local trial controller |
| `control` | Check, start, and stop a local MAVIS video recording |
| `replay` | Draw recorded hands/body using saved timestamps |
| `sync-report SESSION` | Audit recorded video and [align it to C3D](vicon-sync.md#produce-an-alignment-report) |
| `sync-replay SESSION --vicon TRIAL.c3d` | [Review aligned video and C3D](vicon-sync.md#review-separately-from-capture) |
| `export` | Hand/body CSV landmarks, angles, presence and quality metadata |
| `doctor --backend webcam` | Required and optional runtime dependency checks |
| `inspect-calibration --backend webcam` | Inspect saved calibration |
| `benchmark --backend webcam` | Calibrated backend timing; requires calibration |
| `test-sender --backend webcam` | Example downstream packets |

`mavis-track gui` defaults to the advanced dashboard for either camera
backend. `--advanced-hands` remains accepted for compatibility. Webcam source selection
uses the dashboard's **Choose cameras** controls. Use `--studio` or `demo`
explicitly for a video source. Both dashboards put **Inference**, the model
selector, and the **Hands**,
**Body**, and **Face** region checkboxes in **Live**. Inference starts off.
WiLoR supports hands only. MediaPipe's **Person** selector can isolate one
subject across calibrated views; see [person selection](webcams.md#select-a-person).
Clearing all regions pauses region inference. With person selection enabled,
the pose detector continues to identify people; camera capture stays active. Model
loading and inference run in background workers. For OptiTrack engine changes,
use Stop Cameras, select the model, then Start Cameras.

All selected MediaPipe regions show per-camera overlays. With matching rig
calibration and clear views from two or more cameras, they also appear together
in **Live → Show 3D** and as rig signals in **Landmark tracker**. Use Hands alone
for the existing hand angle outputs and hand streams. Person selection also
publishes hand streams with combined regions. Use the separate
`record --mode hand-body` workflow for combined numeric recording.

```bash
mavis-track gui --backend webcam
mavis-track gui --backend webcam --mode holistic  # Preselect all three MediaPipe regions
mavis-track gui --backend optitrack --mode pose
mavis-track gui --studio --backend webcam --source clip.mp4 --mode pose
mavis-track demo --source 0 --mode hands
mavis-track demo --source clip.mp4 --mode pose
mavis-track record --source 0 --frames 300 --max-hands 2 --session-name demo
mavis-track record --mode hand-body --source 0 --frames 300 --session-name reach
mavis-track replay recordings/demo
mavis-track replay recordings/demo --no-display
mavis-track export recordings/demo --variant raw_landmarks
```

Record stores `landmarks.npz` and `session.json`.
`--save-video` adds `annotated.mp4`. Export creates `landmarks.csv`,
`angles.csv` when available, `hands.csv` for the modern format, and
`export_manifest.json`. Existing session directories are never overwritten.

Video timestamps use reported presentation timestamps with a frame-rate fallback.
Live timestamps use host receipt time relative to recording start. Fractional
frame rates are preserved. Replay defaults to saved intervals; `--fps` overrides
them. It accepts a session folder or an NPZ path.

Camera commands default to webcams, including when the OptiTrack SDK is
installed. Use `--backend optitrack` for OptiTrack, including when inspecting
or replaying OptiTrack calibration. Where supported, `--backend auto` opts
into SDK detection. `demo` always uses one OpenCV source.

Combined hand/body recording uses one person's Holistic result per source frame.
Use `--visibility-threshold 0.5` and `--max-gap 0.5` to configure quality checks.
It stores two hand slots plus body points, body visibility, and per-region flags
on one timeline in session schema 2. Replay and annotated video include the body;
export adds `body_landmarks.csv` and `tracking_quality.csv`. Hand-only recording
continues to use schema 1. See [combined tracking](integration.md#combined-hand-and-body-tracking)
for coordinate definitions, flag meanings, and single-person limitations.


Long recordings flush every `--chunk-frames` observations (default 4096), with a
small final chunk as needed. Short recordings retain `landmarks.npz`; long ones
use a schema-3 `session.json` and bounded NPZ files in `chunks/`. Replay/export
accept the same session directory and stream it. Ctrl+C preserves completed
observations and marks the recording incomplete. See the
[long-recording guide](integration.md#long-recordings-and-bounded-memory-analysis).

The live desktop studio performs capture, model initialization, inference and
mode switching in a worker. The preview always uses the newest available frame.
Stop and close remain responsive while native operations finish; the camera is
released by its owning worker before another capture is started.

For raw video and timing files, see the [camera recording guide](optitrack-recording.md#session-files).

Both advanced dashboards also include a [Landmark tracker tab](landmark-analysis.md)
with live position, velocity and acceleration plots for one selected landmark.

## Optional WiLoR model

After the [isolated WiLoR setup](wilor.md), source checkouts support:

```powershell
./.venv-wilor/Scripts/python.exe -m mavis_track demo --model wilor --source 0
./.venv-wilor/Scripts/python.exe -m mavis_track doctor --model wilor
```

Use `--wilor-device cuda --wilor-fast` to request CUDA half precision and
layer skipping, or `--wilor-root PATH` for a shared source/assets folder.
WiLoR supports single-source and both webcam/OptiTrack multi-camera hand preview:

```powershell
./.venv-wilor/Scripts/python.exe -m mavis_track gui --backend optitrack --model wilor --wilor-device cuda --wilor-fast --wilor-batch-size 2
./.venv-wilor/Scripts/python.exe -m mavis_track gui --backend webcam --model wilor --wilor-device cuda
```

Start cameras, then enable inference to load WiLoR. The grids show meshes/joints
paired with their source frames. Webcam WiLoR is a per-camera preview with no
calibrated reconstruction; OptiTrack retains its experimental calibrated hand
fusion. WiLoR does not publish the legacy hand streams or numeric recordings.
Missing dependencies/assets leave the cameras running and show an error; enable
inference again after correcting the environment.
