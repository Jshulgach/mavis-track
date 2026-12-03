<link rel="stylesheet" href="../source/_static/custom.v11.css">

# Demo Playground

Play with hand tracking in your browser. Choose a mode, then enable your camera to use gestures.

## Interactive Camera Playground

<div class="ht-demo-shell" data-ht-camera-demo>
  <div class="ht-switcher" data-ht-demo-modes role="group" aria-label="Playground mode">
    <button type="button" data-ht-mode="air" class="is-active" aria-pressed="true">Pinch Ink</button>
    <button type="button" data-ht-mode="morph" aria-pressed="false">Gesture 3D Morph Lab</button>
    <button type="button" id="jelly-slap" data-ht-mode="jelly" aria-pressed="false">Jelly Slap</button>
    <button type="button" id="orbit-toss" data-ht-mode="orbit" aria-pressed="false">Orbit Toss</button>
    <button type="button" id="mirror-bloom" data-ht-mode="bloom" aria-pressed="false">Mirror Bloom</button>
    <button type="button" id="beat-garden" data-ht-mode="beat" aria-pressed="false">Beat Garden</button>
  </div>

  <div class="ht-demo-topbar">
    <button type="button" class="ht-demo-btn primary" data-ht-request-camera>Enable Camera</button>
    <button type="button" class="ht-demo-btn" data-ht-stop-camera>Stop Camera</button>
    <button type="button" class="ht-demo-btn" data-ht-clear-ink>Clear Ink</button>
    <label class="ht-demo-control" for="ht-line-width" data-ht-ink-control>
      Width
      <input id="ht-line-width" type="range" min="1" max="14" value="4" step="1" data-ht-line-width />
      <span data-ht-line-width-value>4px</span>
    </label>
    <label class="ht-demo-control" for="ht-ink-color" data-ht-ink-control>
      Color
      <input id="ht-ink-color" type="color" value="#62a8ff" data-ht-ink-color />
    </label>
    <label class="ht-demo-control" for="ht-eraser-size" data-ht-ink-control>
      Eraser
      <input id="ht-eraser-size" type="range" min="10" max="60" value="20" step="1" data-ht-eraser-size />
      <span data-ht-eraser-size-value>20px</span>
    </label>
    <span class="ht-demo-status" data-ht-demo-status>Idle: camera not started.</span>
  </div>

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
    <div class="ht-jelly-hud" data-ht-jelly-hud hidden>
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
      <div class="ht-gesture-badge" data-ht-eraser-badge>Eraser: OFF</div>
      <div class="ht-gesture-badge" data-ht-pinch-badge>Pinch Draw: OFF</div>
    </div>
  </div>

  <div class="ht-playground-controls" data-ht-jelly-controls hidden>
    <button type="button" class="ht-demo-btn ht-jelly-tap" data-ht-jelly-tap>Tap jelly</button>
    <button type="button" class="ht-demo-btn" data-ht-jelly-reset>Reset score</button>
    <p>Touch the jelly with your palm ring, then swipe to slap. Tap the jelly to play without a camera.</p>
  </div>

  <div class="ht-playground-controls" data-ht-orbit-controls hidden>
    <button type="button" class="ht-demo-btn" data-ht-orbit-reset>Reset score</button>
    <p>Pinch the comet, flick it up toward the hoop, and open your fingers to release. You can also drag and flick with a mouse or finger.</p>
  </div>

  <div class="ht-playground-controls" data-ht-bloom-controls hidden>
    <button type="button" class="ht-demo-btn" data-ht-bloom-preview>Preview bloom</button>
    <button type="button" class="ht-demo-btn" data-ht-bloom-reset>Clear blooms</button>
    <p data-ht-bloom-phase role="status">Hold both palms close to plant a seed, then spread them apart to bloom.</p>
  </div>

  <div class="ht-playground-controls" data-ht-beat-controls hidden>
    <button type="button" class="ht-demo-btn" data-ht-beat-play>Start loop</button>
    <button type="button" class="ht-demo-btn" data-ht-beat-reset>Clear loop</button>
    <output data-ht-beat-count>0 notes in loop</output>
    <p>Start the loop, then move either index fingertip into a pad and back out to tap it again. You can also click the pads.</p>
    <p role="status" data-ht-beat-error hidden></p>
  </div>

  <p class="ht-demo-note">
    Hand tracking runs in your browser. Camera access requires HTTPS or localhost.
  </p>
</div>

## Top 3 Fun Examples

<div class="ht-video-grid">
  <div class="ht-video-card">
    <img src="../source/_static/optitrack_gif_3_2_25.gif" alt="OptiTrack live demo" />
    <p><strong>1) Stereo Triangulation</strong><br>3D reconstruction from synchronized camera views.</p>
  </div>
  <div class="ht-video-card">
    <img src="../source/_static/robot-grasping-gui-trim.gif" alt="Robot integration demo" />
    <p><strong>2) Robot Interaction Flow</strong><br>Hand state feeding a downstream control interface.</p>
  </div>
  <div class="ht-video-card">
    <img src="../source/_static/stereo_hand_track.gif" alt="Stereo tracking demo" />
    <p><strong>3) Live OptiTrack Tracking</strong><br>Multi-camera tracking and visual overlays for real-time feedback.</p>
  </div>
</div>

## Yoha-Inspired Interaction Lab

<div class="ht-idea-grid">
  <div class="ht-idea-card">
    <h3>Pose-First UX</h3>
    <p>Define intent-driven controls around a few stable poses first, then expand interaction vocabulary.</p>
    <div class="ht-chip-row">
      <span class="ht-chip">Pinch = Select</span>
      <span class="ht-chip">Fist = Hold</span>
      <span class="ht-chip">Open Palm = Reset</span>
    </div>
  </div>
  <div class="ht-idea-card">
    <h3>Practical Setup Rules</h3>
    <ul>
      <li>Use localhost/HTTPS for camera access.</li>
      <li>Calibrate once per camera arrangement.</li>
      <li>Prefer lower-latency settings when tuning live control.</li>
    </ul>
  </div>
  <div class="ht-idea-card">
    <h3>Privacy + Performance</h3>
    <p>Keep browser interactions local by default and expose confidence thresholds so operators can tune reliability.</p>
  </div>
</div>

<div class="ht-mission-board" data-ht-mission-board>
  <strong class="ht-mission-title">Gesture Mission Board</strong>
  <div class="ht-switcher" data-ht-mission-controls>
    <button type="button" data-ht-mission="pinch" class="is-active">Pinch Select</button>
    <button type="button" data-ht-mission="fist">Fist Hold</button>
    <button type="button" data-ht-mission="palm">Palm Reset</button>
  </div>
  <p class="ht-demo-note" data-ht-mission-status>Active mission: Pinch Select. Try mapping this to your next UI click target.</p>
</div>

## Run the Full Desktop Demo

```bash
mavis-track demo
mavis-track gui --backend webcam --advanced-hands
```

## Tips

- Keep lighting even and avoid strong backlight for cleaner results.
- If browser camera permission fails, verify OS privacy settings and retry.
- If camera ordering changed since calibration, rerun calibration once.

<script type="module" src="../source/_static/demo.v10.js"></script>
