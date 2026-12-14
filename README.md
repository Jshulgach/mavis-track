<h1 align="center">
  <img src="https://raw.githubusercontent.com/Jshulgach/mavis-track/main/src/mavis_track/assets/mavis-logo.png" alt="MaViS" width="560">
</h1>

**Motion Analysis and Visual Interaction Suite** tracks hands, body pose, and
face landmarks from cameras and video. Use the desktop dashboard for live
tracking and calibrated 3D reconstruction, or pass your own frames to the Python API.
The desktop dashboards and Studio show the MaViS wordmark during startup, using
artwork bundled with the package.

[![CI](https://github.com/Jshulgach/mavis-track/actions/workflows/ci.yml/badge.svg)](https://github.com/Jshulgach/mavis-track/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/mavis-track)](https://pypi.org/project/mavis-track/)

[Project page](https://jshulgach.github.io/mavis-track/) · [Playground](https://jshulgach.github.io/mavis-track/demo/) · [Quick start](#quick-start) ·
[Python API](#python-api) · [Documentation](#documentation)

[![Play the stereo hand-tracking demo with an animated Unity hand above two annotated webcam feeds](https://raw.githubusercontent.com/Jshulgach/mavis-track/main/docs/source/_static/stereo-unity-two-feeds-poster.jpg)](https://jshulgach.github.io/mavis-track/source/_static/stereo-unity-two-feeds.mp4)

**Stereo hand tracking in Unity.** The upper panel shows the animated 3D hand.
The lower panels show the detected landmarks in both webcam feeds.
[Watch on the project page](https://jshulgach.github.io/mavis-track/).

The desktop interface is **MaViS**. The shorter `mavis` command is an alias for
`mavis-track`; for example, `mavis gui` opens the same dashboard. The PyPI package
remains `mavis-track`. Main desktop window titles include the running version.

## Quick start

Use 64-bit Python 3.10–3.12 in an active virtual environment.
[Environment setup and platform requirements](https://github.com/Jshulgach/mavis-track/blob/main/docs/installation.md)

```bash
python -m pip install "mavis-track[gui]"
mavis-track demo
```

The demo uses one webcam and requires no calibration. To use a video instead,
run `mavis-track demo --source clip.mp4`. The
[demo guide](https://jshulgach.github.io/mavis-track/demo-capture/) includes a downloadable sample.

Use `mavis-track gui` for the multi-camera webcam dashboard. Add
`--backend optitrack` for an [OptiTrack setup on Windows](https://github.com/Jshulgach/mavis-track/blob/main/docs/installation.md#optitrack-on-a-new-windows-computer).

## Python API

Install the base package with `python -m pip install mavis-track`. The API
processes caller-supplied frames without opening a camera or window.

```python
from mavis_track import HandTracker

with HandTracker(max_hands=2) as tracker:
    result = tracker.process(frame_bgr)  # A uint8 BGR image from your application
    for hand in result.hands:
        print(hand.handedness, hand.landmarks.shape)  # (21, 3) landmarks per hand
```

[Integration guide](https://github.com/Jshulgach/mavis-track/blob/main/docs/integration.md) ·
[Combined hand and body API](https://github.com/Jshulgach/mavis-track/blob/main/docs/integration.md#combined-hand-and-body-tracking) ·
[Runnable webcam example](https://github.com/Jshulgach/mavis-track/blob/main/examples/01_basic_tracking/mavis_webcam.py)

## Record and export

```bash
mavis-track record --source 0 --frames 300 --session-name demo
mavis-track replay recordings/demo
mavis-track export recordings/demo
```

Use `--mode hand-body` to record hands and body together with tracking quality flags,
or `--save-video` to include annotated video. [CLI reference](https://github.com/Jshulgach/mavis-track/blob/main/docs/cli.md)

## Control recording from another app

Start headless webcam capture, then send recording commands from a second
terminal on the same computer.

```text
mavis-track capture --backend webcam --output-root trials
mavis-track control status
mavis-track control start --trial-name Reach_01
mavis-track control stop --trial-name Reach_01
```

[External trial control](https://github.com/Jshulgach/mavis-track/blob/main/docs/optitrack-recording.md#headless-capture)

## Documentation

| Workflow | Guide |
| --- | --- |
| Try tracking in your browser | [Browser demo](https://jshulgach.github.io/mavis-track/demo/) |
| Set up cameras and calibrate a rig | [Camera backends](https://github.com/Jshulgach/mavis-track/blob/main/docs/backends.md) · [USB webcams](https://github.com/Jshulgach/mavis-track/blob/main/docs/webcams.md) |
| Inspect 3D landmarks and live motion plots | [Landmark analysis and coordinate units](https://github.com/Jshulgach/mavis-track/blob/main/docs/landmark-analysis.md) |
| Stream landmarks or coordinate recordings | [UDP and LSL](https://github.com/Jshulgach/mavis-track/blob/main/docs/integration.md) · [Local recording control](https://github.com/Jshulgach/mavis-track/blob/main/docs/optitrack-recording.md#local-camera-recording-control) |
| Try RTMPose for body or face | [RTMPose Python API](docs/rtmpose.md) |
| Track body with an NVIDIA GPU | [RTMO-s in Studio](docs/rtmo.md) |
| Try the experimental WiLoR hand model | [WiLoR setup](https://github.com/Jshulgach/mavis-track/blob/main/docs/wilor.md) |
| Work with research recordings and examples | [Research data](https://github.com/Jshulgach/mavis-track/blob/main/docs/research-data.md) |
| Diagnose setup or camera issues | [Troubleshooting](https://github.com/Jshulgach/mavis-track/blob/main/docs/troubleshooting.md) |

## Contributing

[Development setup and checks](https://github.com/Jshulgach/mavis-track/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/Jshulgach/mavis-track/blob/main/CHANGELOG.md) ·
[Issues](https://github.com/Jshulgach/mavis-track/issues) ·
[Release checklist](https://github.com/Jshulgach/mavis-track/blob/main/RELEASE.md)

## Citation

If you use MAVIS in research, see the [software citation](https://jshulgach.github.io/mavis-track/#software-citation) or [CITATION.cff](https://github.com/Jshulgach/mavis-track/blob/main/CITATION.cff).

## License

[MAVIS is MIT licensed](https://github.com/Jshulgach/mavis-track/blob/main/LICENSE). See [third-party notices](https://github.com/Jshulgach/mavis-track/blob/main/THIRD_PARTY_NOTICES.md)
for optional dependencies and vendor SDKs.
