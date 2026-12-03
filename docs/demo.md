---
title: Playground
hide:
  - navigation
  - toc
---

<link rel="stylesheet" href="../source/_static/custom.v11.css">

# Camera Playground { #demo-playground }

<div id="interactive-camera-playground" class="ht-demo-shell" data-ht-camera-demo>
  <div class="ht-switcher" data-ht-demo-modes role="group" aria-label="Playground mode">
    <button type="button" id="jelly-slap" data-ht-mode="jelly" class="is-active" aria-pressed="true">Jelly Slap</button>
    <button type="button" id="orbit-toss" data-ht-mode="orbit" aria-pressed="false">Orbit Toss</button>
    <button type="button" id="mirror-bloom" data-ht-mode="bloom" aria-pressed="false">Mirror Bloom</button>
    <button type="button" id="beat-garden" data-ht-mode="beat" aria-pressed="false">Beat Garden</button>
    <button type="button" id="pinch-ink" data-ht-mode="air" aria-pressed="false">Pinch Ink</button>
    <button type="button" id="morph-lab" data-ht-mode="morph" aria-pressed="false">Morph Lab</button>
  </div>

  <div class="ht-demo-topbar">
    <button type="button" class="ht-demo-btn primary" data-ht-request-camera>Enable Camera</button>
    <button type="button" class="ht-demo-btn" data-ht-stop-camera hidden>Stop Camera</button>
    <button type="button" class="ht-demo-btn" data-ht-clear-ink hidden>Clear ink</button>
    <label class="ht-demo-control" for="ht-line-width" data-ht-ink-control hidden>
      Width
      <input id="ht-line-width" type="range" min="1" max="14" value="4" step="1" data-ht-line-width />
      <span data-ht-line-width-value>4px</span>
    </label>
    <label class="ht-demo-control" for="ht-ink-color" data-ht-ink-control hidden>
      Color
      <input id="ht-ink-color" type="color" value="#62a8ff" data-ht-ink-color />
    </label>
    <label class="ht-demo-control" for="ht-eraser-size" data-ht-ink-control hidden>
      Eraser
      <input id="ht-eraser-size" type="range" min="10" max="60" value="20" step="1" data-ht-eraser-size />
      <span data-ht-eraser-size-value>20px</span>
    </label>
  </div>

  <p class="ht-demo-hint" data-ht-demo-hint>Tap the jelly, or enable the camera and swipe with an open palm.</p>
  <p class="ht-demo-status" data-ht-demo-status role="status" hidden></p>

  <div class="ht-demo-stage">
    <video autoplay playsinline muted data-ht-demo-video></video>
    <canvas data-ht-demo-canvas></canvas>
    <div class="ht-beat-stage" data-ht-beat-stage hidden>
      <div class="ht-beat-steps" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span></div>
      <div class="ht-beat-pads" role="group" aria-label="Drum pads">
        <button type="button" data-ht-beat-pad>Kick</button>
        <button type="button" data-ht-beat-pad>Snare</button>
        <button type="button" data-ht-beat-pad>Hat</button>
        <button type="button" data-ht-beat-pad>Chime</button>
      </div>
    </div>
    <div class="ht-jelly-hud" data-ht-jelly-hud>
      <output aria-live="polite" class="ht-jelly-score">Slaps <strong data-ht-jelly-score>0</strong></output>
      <label class="ht-jelly-power">
        Power
        <meter min="0" max="100" value="0" data-ht-jelly-power></meter>
      </label>
    </div>
    <div class="ht-jelly-hud" data-ht-orbit-hud hidden>
      <output aria-live="polite" class="ht-jelly-score ht-orbit-score">Hoops <strong data-ht-orbit-score>0</strong></output>
    </div>
    <div class="ht-gesture-hud" data-ht-gesture-hud>
      <div class="ht-gesture-badge" data-ht-eraser-badge hidden>Erasing</div>
      <div class="ht-gesture-badge" data-ht-pinch-badge hidden>Drawing</div>
    </div>
  </div>

  <div class="ht-playground-controls" data-ht-jelly-controls>
    <button type="button" class="ht-demo-btn ht-jelly-tap" data-ht-jelly-tap>Tap jelly</button>
    <button type="button" class="ht-demo-btn" data-ht-jelly-reset>Reset score</button>
  </div>

  <div class="ht-playground-controls" data-ht-orbit-controls hidden>
    <button type="button" class="ht-demo-btn" data-ht-orbit-reset>Reset score</button>
  </div>

  <div class="ht-playground-controls" data-ht-bloom-controls hidden>
    <button type="button" class="ht-demo-btn" data-ht-bloom-preview>Preview bloom</button>
    <button type="button" class="ht-demo-btn" data-ht-bloom-reset>Clear blooms</button>
    <p data-ht-bloom-phase role="status" hidden></p>
  </div>

  <div class="ht-playground-controls" data-ht-beat-controls hidden>
    <button type="button" class="ht-demo-btn" data-ht-beat-play>Start loop</button>
    <button type="button" class="ht-demo-btn" data-ht-beat-reset>Clear loop</button>
    <output data-ht-beat-count>0 notes in loop</output>
    <p role="status" data-ht-beat-error hidden></p>
  </div>

</div>

Camera video stays in this browser. [Camera help](demo-capture.md#browser-camera) · [Desktop demo](demo-capture.md#studio)

<script type="module" src="../source/_static/demo.v10.js"></script>
