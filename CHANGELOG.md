# Changelog

## mavis-track 0.3.2

- Use MaViS branding, the packaged logo, and versioned titles across desktop
  windows. Add `mavis` as a command alias while preserving `mavis-track`.

- Recover fresh, nearby stereo frames for calibrated region inference without
  replaying older frames after settings changes; release history when inference
  stops or the camera selection changes.
- Preserve the caller's process priority when starting the webcam dashboard.

- Flag stalled webcam feeds and show zero received FPS while frames are missing.
- Restart one webcam from its preview tile using its current video settings.
  Other feeds keep running.

## mavis-track 0.3.1

- Restore fresh installs on Intel Macs with MediaPipe Solutions 0.10.15.
- Use MediaPipe Tasks on Windows, Linux, and Apple Silicon, with verified model
  downloads and a `mavis-track models` prefetch command.
- Add USB serial TTL edge logging for OptiTrack trials and retain the interactive
  calibrated 3D workspace shipped in the 0.3.0 PyPI wheel.
- Update the project page and README with the stereo reconstruction demo,
  a task-based Docs sidebar, and the browser Playground's Jelly Slap, Orbit Toss,
  Mirror Bloom, and Beat Garden demos.
- Include the software citation and verify that release tags match the package
  version before upload.

## mavis-track 0.3.0

- Add headless webcam and OptiTrack video capture with localhost recording control.
  Dashboards and headless capture support the same camera-only commands, shared
  trial folders, and finalization status. Add a terminal and Python client.
- Support calibrated 3D for independently selected MediaPipe Hands, Body, and
  Face in both dashboards.

- Keep webcam calibration status visible independently of inference, show when calibrated 3D is available, and report expected/actual lens, format and resolution mismatches with restore guidance.

- Add a shared Landmark tracker tab with named/searchable landmark selection, coordinate-labelled position/velocity/acceleration plots, bounded history, pause/clear controls and source-receipt timing. Reset derivative fits across loss, rejected points, identity changes and gaps; retain camera capture while switching tabs.

- Match webcam display controls to OptiTrack with text zoom, monitor DPI refresh and fit/fill previews; wrap status text, stack smoothing fields and keep 3D previews within the window on small screens.

- Add hands/body/face/combined MediaPipe selection and an independent inference toggle to both advanced camera dashboards. Load models and draw per-camera overlays in background workers without reopening cameras. Calibrated hand streams use the Hands-only mode.
- Add optional WiLoR hand mesh/joint inference to the multi-webcam dashboard using one shared model, with live raw feeds during loading and recoverable dependency errors.

- Make the advanced hands dashboard the default GUI for webcam and OptiTrack backends; retain explicit Studio/demo previews and compatibility with --advanced-hands.
- Reject underconstrained ChArUco layouts before fitting, handle intrinsic quality failures without a traceback, and resume webcam observation checkpoints without recapturing good intrinsics.
- Reuse the OptiTrack dashboard theme and control groups in camera testing/calibration; make first-time webcam calibration lock current autofocus positions and verify readback before capture.
- Keep webcam dashboard tiles pinned to sources and change only toggled capture threads, preserving unaffected streams and their video settings.
- Make webcam selection toggles update active streams, retain unchecked sources, and add group start/stop controls with restart/cleanup failure handling.
- Add model-independent Windows USB webcam setup with source previews/selection,
  native driver control ranges, auto/manual exposure and focus, gain/white balance,
  requested-versus-actual video modes, and local camera profiles.
- Move the real webcam calibration entrypoint onto staged shared capture with
  observation replay. Keep mode/lens controls locked during capture and retain
  camera/lens metadata to reject incompatible 3D calibration.
- Reuse webcam settings in Studio and advanced multi-camera tracking; retain
  2D previews without calibration and fit the advanced webcam window to the screen.


## mavis-track 0.2.0 - 2026-11-17

- Recover calibration capture tuning, manual capture and corner-motion diagnostics; keep small-screen video visible with scrollable controls and use the configured backend exposure at startup.

- Add offline replay-calibration with --latest discovery in the configured
  backend calibration directory. Skip incomplete/corrupt observations, report
  missing files clearly, and prevent output/candidate paths from overwriting
  the source archive. Keep existing quality gates and publication backups.

- Preserve rational, thin-prism and tilted distortion models during fixed-intrinsic
  stereo fitting. OpenCV otherwise truncates extended mono calibration vectors
  to five coefficients, causing inaccurate extrinsics and intermittent platform
  failures. Support mixed lens models and protect caller-owned intrinsic arrays.

- Rename the GitHub repository to Jshulgach/mavis-track and update canonical
  repository, documentation, package metadata and native-binding download URLs.

- Pin the prebuilt Windows/Python 3.11 sync binding, verify frame-timing and
  OptiHub control APIs during upgrade, and report capabilities in doctor.
  Document compiler-free upgrades and hardware timing limitations.
- Make UDP controller tests wait for packet delivery and check FFV1 availability
  before the optional lossless-codec test, while verifying calibration snapshots
  with both default MJPG and supported FFV1 recording.

- Explain rejected calibration candidates with per-camera/stereo held-out
  maxima, 3D board metrics, limits and saved failure reasons; add candidate
  inspection and return a clear failure status without an expected-quality traceback.
- Require a steady ChArUco board and fresh, distinct, closely received frames
  before OptiTrack auto-capture; give each camera its own detector. Pass saved
  camera UID diagnostics to final validation. Preserve publication quality gates
  and the previously validated calibration.

- Show WiLoR startup stages, elapsed time, selected CPU/CUDA device, completed
  batches, and zero-detection/raw-preview status. Distinguish model loading from
  first inference; print initialization/inference exception chains and the
  interpreter path while preserving live camera feeds.

- Fix OptiTrack stop/start and MediaPipe/WiLoR switching by keeping the SDK
  initialized for the application lifetime. Stop releases capture handles;
  final SDK shutdown happens after workers stop on application exit. Protect
  ownership during shutdown and clean up handles after partial startup failures.


- Add one-command WiLoR setup with --setup. Source preparation can merge into a
  folder containing a licensed MANO file and checkpoints, preserving existing
  assets, rejecting conflicting source files, and cleaning failed preparation.


- Add a private WiLoR offline transfer kit with verified wheels/assets, local-only
  installation and a real inference/GUI audit. Disable detector connectivity
  probes, honor WiLoR doctor GUI/backend flags, and discover assets/SDK beside
  a project-local environment for wheel installs.


- Fix WiLoR's pip bootstrap on fresh Python 3.11 environments: upgrade pip before
  using its built-in system certificate support, without requiring an
  uninstalled truststore feature. Show the target interpreter during setup.


- Add shared-model WiLoR inference and mesh/joint viewing for all connected
  OptiTrack cameras, independent per-view association, bounded cross-view crop
  batches, live-feed/matched-frame display and asynchronous startup/shutdown.
- Preserve exposure/IR controls and camera preview during slow/failed inference;
  keep per-camera model coordinates separate from calibrated reconstruction.
- Verify four-view real-model reference rendering on CPU and preserve the existing
  MediaPipe multi-camera workflows. Physical OptiTrack/RTX validation is pending.

- Add experimental official WiLoR hand inference, a separate frame API with
  explicit pixel/model coordinate spaces, and selectable live mesh/joint preview.
- Add a pinned Windows/Python 3.11 CUDA-capable runtime installer with verified
  resumable checkpoints and isolation from the working environment; disable
  runtime package auto-installs and settings sync.
- Verify real CPU hand reconstruction and an operator-confirmed live overlay.
  GPU execution, fast mode, infrared performance and accuracy remain pending.

- Publish a standalone Windows/Python 3.11 illumination binding and add a pinned
  prebuilt/offline ZIP installer with native preflight, backup and rollback.
  Keep auxiliary binding releases separate from PyPI/example publishing.

- Add SDK-bounded IR intensity, high-power availability/readback and Max available
  controls for individual/all OptiTrack cameras in tracking and calibration.
- Add calibration I/K intensity, M maximum and H high-power shortcuts, with
  settling after lighting changes and graceful handling of older bindings.
- Add illumination binding API v2, isolated local build/install support and
  compile-only Windows verification; no native artifact is uploaded.

- Document the required OptiTrack USB driver step for a new Windows computer,
  including the operator-verified driver-only installer workflow, and distinguish
  successful runtime imports from actual camera discovery.

- Track the external setup guide, activation scripts and checksum-verified
  OptiTrack runtime recovery utility; keep vendor files local. Discover the
  checkout runtime automatically and expose original native import errors.

- Use scalable point-sized controls across monitors, text zoom, an adaptive camera
  grid and display-only fit/fill choices in the OptiTrack tracking GUI.
- Add a minimal scalable OptiTrack calibration preview with keyboard exposure,
  per-camera/all-camera targeting, pause, finish and safe cancellation.
- Document an estimator audit and equal-priority hand/whole-body accuracy roadmap.

- Keep OptiTrack preview and 2D hand overlays running when calibration is missing
  or rejected; show calibration status and gate 3D views, controls, and outputs
  until a valid calibration is loaded on tracking start.

- Fit the OptiTrack GUI to the available screen area, with resizable camera/3D
  previews and a scrollable control panel for smaller and scaled displays.

- Bound recording memory with incremental numeric chunks, recoverable checkpoints,
  streaming replay/export, and a public `iter_session_chunks` analysis API.
- Move live preview capture, inference and mode switches off the Qt thread, with
  bounded latest-frame delivery and asynchronous stop/close cleanup.
- Consolidate historical Flex reports under `research/camera-placement`, preserve
  unused local scripts in the archive, and untrack native build caches/artifacts.

- Add the caller-owned-frame `HandBodyTracker` API for single-person synchronized
  hand/body observations, explicit coordinate spaces, read-only arrays, and
  per-region tracking-quality flags.
- Add `record --mode hand-body`, numeric session schema 2 with shared frame
  timestamps, body visibility, and quality metadata; extend load/replay/export.
  Existing hand-only API and schema 0/1 readers remain supported.


All notable changes to this project will be documented in this file.

## mavis-track 0.1.0 - 2026-10-04

First public MAVIS release on [PyPI](https://pypi.org/project/mavis-track/0.1.0/).

- Adopt `mavis-track`, `mavis_track`, and the MAVIS brand; retain legacy imports/commands.
- Add a camera-free frame API with owned arrays, short-lived hand association, explicit coordinates/clocks, and context-managed cleanup.
- Make the default desktop demo work without calibration, with mode switching and camera retry.
- Repair recording, missing/two-hand sessions, timed replay, and rectangular CSV exports.
- Reject pickle/object archives, invalid shapes, and oversized declared arrays before loading.
- Correct geometric angle triples, initial smoothing state, and pixel-noise covariance scaling.
- Validate calibration identity/count/resolution and preserve prior calibration when held-out quality gates fail.
- Reserve unseen views for reconstructed-board shape, scale, and planarity checks.
- Exclude stale/skewed camera frames; release devices/models on startup and processing failures.
- Send explicit hand-loss packets; label UDP/LSL units and clocks; release LSL outlets.
- Separate desktop/research/LSL extras and select one OpenCV distribution.
- Exclude SDK assets from distributions and retain local development copies outside Git tracking.
- Add Windows/Linux/Intel Mac/Apple Silicon Mac, Python 3.10–3.12 release gates and installed-wheel smoke tests.
- Document integration, compatibility limits, and outstanding native device validation.

## 0.1.0 development baseline - 2026-05-13

### Added

- unified `handtracker` CLI with backend auto-selection
- backend-neutral `board`, `test-sender`, `doctor`, and `inspect-calibration` commands
- backend performance benchmarking with `handtracker benchmark`
- session capture, replay, and CSV export commands: `record`, `replay`, and `export`
- MkDocs-based documentation site scaffold
- CI, docs deployment, TestPyPI, and PyPI workflow templates
- contributing guide, issue templates, and release checklist

### Changed

- README now documents the generic CLI-first workflow
- package metadata now includes docs and release extras plus public URLs
- package versioning and distribution metadata now target a first public PyPI/TestPyPI release

### Fixed

- README demo image path now points at a tracked repository asset
- calibration inspection now fails clearly when a backend artifact is missing
- session loading now supports root-level `landmarks.npz` bundles written by `record`
- MediaPipe dependency failures now surface clear guidance when the legacy Hands API is unavailable
- OptiTrack camera startup fails fast when the SDK reports cameras but does not return usable handles
