---
title: MAVIS
hide:
  - toc
---

<div class="mavis-project" markdown="1">

<header class="mavis-project__hero" markdown="1">

# MAVIS

<p class="mavis-project__name">Motion Analysis and Visual Interaction Suite</p>

<p class="mavis-project__summary">Markerless motion capture, calibrated 3D reconstruction, and live analysis with webcams or OptiTrack.</p>

<p class="mavis-project__author">Jonathan Shulgach and Lokesh Sriram</p>

<div class="mavis-project__actions" markdown="1">

[Try the browser demo](demo.md){ .mavis-project__action .mavis-project__action--primary }
[Demo capture guide](demo-capture.md){ .mavis-project__action }
[Source code](https://github.com/Jshulgach/mavis-track){ .mavis-project__action }
[Install MAVIS](installation.md){ .mavis-project__action }

</div>

</header>

<figure class="mavis-project__figure" markdown="1">

<video controls muted playsinline preload="none" width="1152" height="830"
       poster="source/_static/stereo-unity-two-feeds-poster.jpg"
       aria-label="Animated Unity hand above two webcam feeds with live landmark overlays">
  <source src="source/_static/stereo-unity-two-feeds.mp4" type="video/mp4">
  <a href="source/_static/stereo-unity-two-feeds.mp4">Download the stereo tracking demo</a>
</video>

<figcaption markdown="1">

**Stereo hand tracking with two webcams.** The lower panels show the 2D landmarks detected in each view. The tracker triangulates the landmarks in 3D and uses the resulting finger angles to animate the rigged hand in Unity above.

</figcaption>

</figure>

<section class="mavis-project__section" markdown="1">

## Abstract

MAVIS is an open-source toolkit for measuring human movement from live cameras
or video. It combines markerless tracking with calibrated 3D reconstruction,
live motion plots, and timestamped recording. Use the desktop dashboard for
experiments or integrate the Python API into an existing capture workflow.

</section>

<section class="mavis-project__section" markdown="1">

## What you can do

<div class="mavis-project__grid" markdown="1">

<div class="mavis-project__card" markdown="1">

### Reconstruct movement in 3D

Overlay hand, body, and face landmarks on each camera feed. With two or more
calibrated views, triangulate matching landmarks in the rig's coordinate frame.

[Webcam and OptiTrack workflows](backends.md)

</div>

<div class="mavis-project__card" markdown="1">

### Explore the 3D workspace

Orbit, pan, and zoom around the reconstructed landmarks. Hover over a landmark
to read its XYZ position in metres and inspect how it moves through the capture
volume.

[Interactive 3D workspace](landmark-analysis.md#interactive-3d-workspace)

</div>

<div class="mavis-project__card" markdown="1">

### Plot a landmark live

Select a fingertip, wrist, or other landmark and watch its position, velocity,
and acceleration. Per-camera plots use pixels. Calibrated plots use metres and
time-based derivatives.

[Landmark plots and units](landmark-analysis.md#coordinates-and-units)

</div>

<div class="mavis-project__card" markdown="1">

### Record and integrate

Record hands and body together on one timeline with tracking quality flags.
Replay trials, export CSVs, or coordinate camera recording from a local trial
controller. Stream landmarks over UDP or LSL.

[Record and export](cli.md) · [Recording control](optitrack-recording.md#local-camera-recording-control) · [UDP and LSL](integration.md#udp-and-lsl)

</div>

</div>

</section>

<section class="mavis-project__section" markdown="1">

## Calibration and validation

Capture a ChArUco board to fit each camera's lens parameters, then align
overlapping views. The solver checks held-out observations before saving a
calibration. Use the known-distance check to measure distance error, stationary
jitter, and repeatability across your workspace.

[Staged calibration](backends.md#staged-calibration) · [Known-distance validation](backends.md#validate-measurements-in-your-workspace)

</section>

<section class="mavis-project__section mavis-project__section--tinted" markdown="1">

## Try and reproduce

Try [pinch drawing and gesture controls in the browser](demo.md), or follow the
[demo capture guide](demo-capture.md) to run the desktop preview, record, replay,
and export with a bundled video.

For other workflows, see the [Python frame API](integration.md),
[experimental WiLoR hand model](wilor.md), and
[Vicon and OptiHub synchronization guide](vicon-sync.md).

</section>

<section class="mavis-project__section" markdown="1">

## Software citation

```bibtex
@software{shulgach_mavis,
  author  = {Shulgach, Jonathan and Sriram, Lokesh},
  title   = {{MAVIS}: Motion Analysis and Visual Interaction Suite},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/Jshulgach/mavis-track/releases/tag/v0.3.0}
}
```

</section>

</div>
