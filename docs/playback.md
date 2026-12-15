# Playback in MaViS Studio

Use the **Live** and **Playback** buttons at the top of Studio to switch
modes. The highlighted button shows the current mode. Select **Playback**
to choose a recording the first time. Canceling keeps you in Live.
Switching to Live pauses playback. Choose **Playback** again to return to
the same frame and view. Cameras and active recordings continue in the
background. The top bar shows their status. Double-click a camera preview
to expand it and double-click again to restore the grid.

## Open or revisit a recording

- After a successful capture, choose **Review last** in Live. This shortcut
  appears only after the writers have finalized a complete recording.
- Use **Open…** from either mode. Select a camera recording's `manifest.json`,
  a trusted `.mavis.json` review bundle, or a landmark `landmarks.npz` or
  `session.json` file. For Vicon, select the C3D and then the corresponding
  camera manifest. This requires the sync extra and a matching alignment
  report in the recording’s `alignment` folder.
- Use the arrow beside **Open…** to revisit the eight most recent recordings.
  Studio saves paths, names and summary details in local settings. Camera
  previews are kept in memory for this window only. **Clear recent recordings**
  removes the list without changing the files.
- On narrow windows the recording tools move below the mode buttons.

When starting in Playback, `--backend`, `--mode` and dashboard model options
apply when you first select Live. For example, to use the OptiTrack dashboard
for face tracking after review, run
`mavis-track gui --playback trial.mavis.json --backend optitrack --mode face`.
Playback alone does not start camera or broadcast services.

```shell
mavis-track gui --playback path/to/recording
mavis-track gui --playback trial.mavis.json
```

The older `--reprojection` spelling also works. Playback reads the original
videos. Keep their drive connected. The CLI opens Playback without starting
a camera or sending a live stream.

With the GUI extra installed, `mavis-track replay SESSION` opens recorded
landmarks in the same Studio layout. The player stays open at the end so you
can replay it or select **Live**. For [Vicon review](vicon-sync.md#review-in-mavis-studio),
use `mavis-track sync-replay SESSION --vicon TRIAL.c3d`. Both commands
support `--no-display` for batch validation. Base installations without Qt
retain the OpenCV preview for landmark sessions.

## Review movement

- Press Space to play or pause, use the arrow keys to step, or drag the timeline.
  Escape returns to Live if it is already loaded. Otherwise it pauses playback.
  **Replay ±1 s** plays the two seconds around the current instant once.
- In 3D, drag to orbit, right-drag to pan and scroll to zoom. Double-click to reset.
  **Focus** follows the palm in hand recordings. Turn it off and enable
  **Diagnostics** to see the calibrated cameras.
- In hand bundles, finger colors match across cameras and 3D. **Hand zoom**
  holds the last crop for up to 250 ms during tracking loss, then widens
  to show the camera frame.
  The player initially seeks to the first frame with the most tracked joints.
  Scrub to the far left for the beginning of the recording.
- Green on the timeline means the selected point has a 3D measurement.
  **Diagnostics** shows internal tracking gaps of at least 100 ms in pink.
  Hand events cover the five fingertips. They can overlap. Use N and P to
  step through events. [Shoulder comparisons](rtmo.md#inspect-camera-reprojection)
  use a separate difference criterion.

## Recover hand occlusions

Open a hand bundle with a known side and two or more calibrated cameras.
Select **Diagnostics → Reprocess… → Recover occlusions**. Playback retries
missing camera detections in moving crops, including quarter turns. It
uses nearby poses from the same subject to position the crop. The search
stops beyond two seconds from a pose with at least ten measured points.
This process is offline and can use future frames.

New 3D points must pass the original multiview reprojection limit. Each of
at least two contributing views must support six or more hand landmarks.
For a two-view fit, an additional detection more than three times the pixel
limit away blocks recovery. Segment lengths are checked against medians
from the recording. The point must also agree with an adjacent frame.
These checks reduce false matches but cannot establish anatomical accuracy.
Original raw 3D measurements are preserved. Filtering runs again on the
expanded set of observations.

Blue sections on the diagnostics timeline show recovered measurements for
the selected landmark. **Next recovery** or **R** jumps to the middle of
the next such section. Switching between hand takes with the same camera
files, indices and frame IDs keeps the current frame and viewpoint.

**Bridge ≤100 ms** is optional and off by default. For slow, brief gaps
bounded by the same subject's measurements no more than 100 ms apart,
Playback can interpolate the displayed positions. Dashed gold segments
and hollow points mark those estimates. They do not change the 3D data,
coverage, gap counts, fit errors or measurements. The option remains
active if you hide Diagnostics. Unbounded gaps stay blank.

## Inspect a constrained hand

Select **Hand model** on a calibrated hand take. **M** or **Next estimate**
jumps to the next estimated interval for the selected landmark. Use
**Diagnostics** to change landmarks, see which camera supplied the input,
and check its reprojection error. Purple dashes, hollow joints and a
purple timeline strip identify model estimates. The percentage added in
purple is a share of all recorded frames, separate from measured coverage.
The model and the short interpolation option are mutually exclusive.

The fit runs locally on first use and needs recorded detections. It works
best after **Recover occlusions**. It uses present and future observations,
so it is for offline playback. The model shows raw multiview points as
anchors. Turn it off to restore the normal filtered pose. The model never
changes measurements, coverage, gap events or recording files.

For each continuous subject track, the model learns 20 segment lengths,
four palm distances and 15 unsigned bend limits. Lengths use medians of
at least 20 multiview samples, preferring points seen by at least three
cameras when 40 such samples exist. Bend limits use the 97th percentile
plus a margin, bounded by software caps. These geometric limits do not
represent a clinical range of motion or measure axial rotation.

A missing point needs a current image detection and measured positions
on either side, at most 600 ms apart. The closest credible camera ray
guides the position. Nearby measured motion constrains the depth along
that ray. The solver holds measured points fixed and adjusts missing
ones toward the fitted lengths and permitted bends. Unsupported points,
large projection errors and failed geometric checks leave gaps. Depth
can still be ambiguous with a single camera. Compare the overlay against
other available views before interpreting a movement.

The adaptive fit reduces camera-driven corrections for short, steady gaps.
It uses elapsed time and the speed between the two measured endpoints.
At 320 ms or 0.35 m/s and above, the original constrained fit remains
unchanged. For shorter, slower gaps, the solver tries progressively smaller
adjustments toward the straight path between anchors. It keeps an adjustment
only if every previously accepted joint still passes all checks together.
The thresholds are heuristics. Fast motion that returns to its starting
point can look stationary from its endpoints alone.

## Synchronized EMG

When a take has an EMG sidecar, **Playback** shows four seconds around
the displayed camera frame. The center line follows that frame through
seeks, speed changes and replay. Choose a single channel, the median of
available channels, or a port median for names like `A-000` and `A-001`.
Port labels reflect acquisition order. Physical electrode locations
require separate wiring records. **Auto** fits the visible amplitude.
Choose a fixed µV range for comparisons. Only the plotted line clips.
Clear **EMG** to collapse the strip.

Add this optional field to an individual take or a raw recording manifest.
The numbers here are illustrative.

```json
{
  "emg": {
    "file": "activity.npz",
    "window_ms": 100,
    "anchors_s": [[1.0, 1.25], [30.0, 30.251], [61.0, 61.252]]
  }
}
```

The NPZ contains strictly increasing `time_s` (EMG seconds at the end of
each trailing window), `rms_uv` (samples × channels, nonnegative µV,
NaN for missing values), and unique Unicode `channels`. Use a regular
envelope cadence and preserve gaps. Provide at least two matched events
as increasing pairs of EMG seconds and elapsed seconds from the first
playback frame. Studio fits offset and clock rate by least squares.
Use multiple well-separated events and check their physical correspondence.
Two points always fit exactly. Fit RMS describes timing residuals only.

Hover over the strip for fit details. **Outside anchors** marks extrapolated
clock timing. The readout uses the last completed window, goes blank for
missing data after 1.5 typical sample intervals and never extends past
the recorded envelope. No signal is inferred from the hand pose.

## Raw recordings and offline comparison

A raw camera folder starts in video-only mode. The player uses matching SDK
frame IDs when present. Ambiguous or missing samples leave the corresponding
camera blank. Otherwise, the nearest host timestamp within half a frame
period is matched to camera one, using each frame at most once. Host timing
alone cannot establish hardware synchronization.

Choose **Diagnostics → Reprocess…** for a hand bundle or a recording with
at least two calibrated views. For a raw capture, the saved calibration
must pass quality checks, use metres, and match the camera IDs and image sizes.
The player verifies a recorded calibration hash when supplied.

Reuse saved detections to adjust the consensus reprojection limit and
low-pass time constant. Zero milliseconds disables smoothing. Filtering
resets after a missing measurement or subject change. Alternatively, run
MediaPipe or [WiLoR](wilor.md) on the full camera images for one participant
and one hand. A full-frame pass can give different results from cropped
infrared detections. If the bundle includes camera regions, **MediaPipe · IR crop**
enhances local contrast in each saved region and maps detections back to
the original pixels. This pass does not retry rotated images. Use saved
detections to preserve any additional processing used during export.
WiLoR needs its optional installation and model files.

Switch between **Original** and **Reprocessed** to compare the same instant.
Results are held in memory until another take or file is loaded, or the
window closes. Reprocessing never rewrites source videos or pose files.

White marks the selected camera detection. Gold marks the raw triangulated
point projected through the lens model. The distance in original image
pixels can differ from the undistorted fit residual. Solid camera rays
contributed to the fit. Dashed rays were excluded. **3 px sensitivity**
illustrates local geometric sensitivity. Small residuals alone cannot
establish anatomical accuracy. The hand label score describes handedness.

## Review bundle layout

A JSON manifest contains a nonempty `takes` list. Each take supplies
`name`, `mode`, `hz`, `threshold_px`, `size` (width and height), ordered
`videos`, and paths to `index` and `poses`. Relative paths resolve beside
the manifest. Optional fields include `camera_ids`, per-camera `sizes`,
`side`, `detector` and `smooth_ms`. For cropped infrared tracking, `ir_regions`
lists one rectangle per camera in left, top, right, bottom order (exclusive
right and bottom). Set `source_labels` to true to reproduce native MediaPipe
handedness labels when the original exporter used those labels directly.
Keep participant-specific files outside Git.

For N frames and C cameras the index is an N×C integer NPY array of
strictly increasing zero-based video frame indices. The numeric NPZ pose
archive uses J MediaPipe landmarks per frame. Use 21 for `hand`, 33 for
`body`, 54 for `combined` (body followed by one hand), and 478 or 468 for
`face` (specify `count` for 468). The legacy `shoulders` mode uses 33.

| Arrays | Shape | Meaning |
| --- | --- | --- |
| `sdk`, `subjects` | N | Increasing frame IDs and subject IDs |
| `times` (optional) | N | Increasing capture times in seconds |
| `K`, `R`, `P`, `D` | C×3×3, C×3×3, C×3×4, C×14 | Intrinsics, world-to-camera rotations, projection matrices and padded OpenCV lens coefficients |
| `xyz`, `baseline`, `filtered` | N×J×3 | Raw, comparison and displayed poses in rig metres |
| `pixels`, `used` | N×C×J×2, N×C×J | Distorted pixels and boolean fit membership |
| `handedness_score` (optional) | N×C | Detector hand label score |
| `reacquired` (hand, optional) | N×21 | Boolean mask of additional multiview measurements. Supply the original filtered pose in `baseline` for comparison. |
| `recovered`, `extra` (shoulders only) | N×33, N×C | Boolean recovered measurements and supplementary cameras |

Use NaN for missing points and the same camera order throughout.
