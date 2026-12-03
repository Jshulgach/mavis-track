---
hide:
  - navigation
  - toc
---

<div class="mavis-project" markdown="1">

<header class="mavis-project__hero" markdown="1">

# MAVIS

<p class="mavis-project__name">Motion Analysis and Visual Interaction Suite</p>

<p class="mavis-project__summary">Track hands, body, and face with webcams or OptiTrack. Reconstruct movement in calibrated 3D, plot landmarks live, and record trials.</p>

<p class="mavis-project__author">Jonathan Shulgach and Lokesh Sriram</p>

<div class="mavis-project__actions" markdown="1">

[Try the Playground](demo.md){ .mavis-project__action .mavis-project__action--primary }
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

Landmarks from the two webcam views below drive the 3D hand in Unity above.

</figcaption>

</figure>

<section class="mavis-project__section" markdown="1">

## From two views to 3D

<figure class="mavis-project__diagram" markdown="1">

<div class="mavis-triangulation" role="img" aria-label="Two calibrated camera views detect the same landmark. Their viewing rays converge at the reconstructed 3D point.">
  <div class="mavis-triangulation__camera mavis-triangulation__camera--first" aria-hidden="true">Camera 1</div>
  <div class="mavis-triangulation__camera mavis-triangulation__camera--second" aria-hidden="true">Camera 2</div>
  <div class="mavis-triangulation__point" aria-hidden="true">3D landmark</div>
</div>

<figcaption markdown="1">
[Calibrate the cameras](backends.md#staged-calibration) · [Check a known distance](backends.md#validate-measurements-in-your-workspace)
</figcaption>

</figure>

</section>

<section class="mavis-project__section" markdown="1">

## Inspect and record

<div class="mavis-project__grid" markdown="1">

<div class="mavis-project__card" markdown="1">

### Inspect motion

Explore the calibrated 3D workspace or plot a landmark’s position, velocity,
and acceleration live.

[3D viewer and plots](landmark-analysis.md)

</div>

<div class="mavis-project__card" markdown="1">

### Record or stream

Save time-aligned tracks with quality flags, export CSVs, or stream over UDP
and LSL.

[Recording commands](cli.md) · [Python API and streaming](integration.md)

</div>

</div>

[Reproduce the desktop demo](demo-capture.md)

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
