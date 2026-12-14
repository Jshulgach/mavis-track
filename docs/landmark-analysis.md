# Live landmark analysis

Both advanced camera dashboards include **Cameras** and **Landmark tracker** tabs.
Start the selected cameras, choose an inference model and regions, enable
inference, then open **Landmark tracker**. Switching tabs preserves capture and
inference.

With **Hands** selected, choose **Both hands** in **Settings → Inference and
smoothing** to track left and right together. Each hand needs usable views
from at least two calibrated cameras for 3D reconstruction.

With **Body** enabled, choose **Body filter** in **Settings → Inference and
smoothing**. This affects calibrated 3D body landmarks before display and
streaming. The per-camera 2D detections stay unchanged.

- **Low-pass** defaults to 180 ms. Set the time constant to 60 ms for a
  quicker response or to 0 (**Off**) to disable filtering.
- **Kalman** tracks each visible landmark's position and velocity in rig
  metres using the time between observations. It uses the built-in Kalman3D
  defaults (diagonal process noise 0.001 and measurement noise 0.01).
  The low-pass time constant has no effect in this mode.

Both filters leave missing points missing. Each point starts fresh when it
reappears. The filter also resets on a subject change, a non-increasing
timestamp or a gap over 250 ms. Use **Person** selection when multiple
people are visible.

Choose a **Signal** (per-camera or calibrated rig), then a **Landmark**.
Hand joints and body landmarks have names; face landmarks use indexed entries
with a few descriptive aliases. Type into the landmark box to search and select
a matching entry. Only the selected landmark's history is retained.

The three plots show x/y/z position, velocity and acceleration. Image signals
show x/y only. Colours are consistent across plots. **Pause plots** freezes the
display while inference continues; **Clear plots** clears this analysis history.
Neither action starts recording or changes camera capture.

## Interactive 3D workspace

Enable **Camera support** below the interactive viewer to color reconstructed
joints by contributing views. Amber means two cameras, blue means three, and
green means four or more. Hover a joint for the exact count. Gray WiLoR joints
come from the fitted model without an accepted triangulation for that joint.

Use the camera and cube buttons in **Live → View** to show
or hide the live camera previews and 3D panel. Hiding the previews leaves
camera capture and inference running.

**Settings → Inference and smoothing** offers Automatic, CPU, and GPU (CUDA)
for WiLoR. MediaPipe uses the CPU. On OptiTrack, WiLoR device changes take
effect the next time cameras start.

**Settings → Cameras and calibration** enables auto exposure by default.
Webcams use their driver’s automatic exposure when supported. OptiTrack
adjusts from live image brightness and holds the exposure during recording.

With rig calibration loaded, turn on **Live → Show 3D** to open the interactive
viewer. By default, the grid and XYZ axes use calibrated
camera-0 coordinates in metres. The origin is the first camera in the saved
calibration order, and the XZ grid marks the rig reference plane.

Left-drag to orbit, right- or middle-drag to pan, and scroll to zoom. Hover a
landmark to read its XYZ coordinates. The colored X, Y, and Z axes have signed
ticks in metres. Tick spacing follows the grid as you zoom. The readout also shows the current
landmark span along each axis. **Fit data** frames the reconstruction and
**Reset view** restores the default view for the active coordinate frame. Fit and zoom change the on-screen
magnification while the calibrated coordinates stay fixed. Clear **Interactive 3D**
to return to the fixed views.

To align the interactive grid to a table, place the calibration ChArUco board flat
with the printed face up. Keep it still and visible to at least two calibrated
cameras. Open **Settings → Cameras and calibration** and click **Set workspace
origin**. The calibration window also offers **Set workspace origin** after it
saves a multi-camera calibration. From there, click **Done** after capture or
to skip workspace setup. When the GUI confirms the origin is saved, you can
remove the board. The capture preview outlines detected ArUco markers in green
on the frames used for the attempt and shows the detected ChArUco corner count
for each camera. In the dashboard, use **Show 3D** and **Interactive 3D** whenever
you want to see the aligned workspace. Selecting **Interactive 3D** opens the
interactive viewer. Clicking a fixed-view toggle such as **Top** switches to
the fixed projections. The panel opens even while inference is off.
The XY grid follows the board surface, ChArUco corner 0 is the origin, and +Z points
out of the printed face. The dashboard reloads the origin with the same calibration.
If the rig moves, recalibrate and capture the origin again.

The viewer saves the pose as a `.workspace.json` file beside the active calibration.
For offline conversion, subtract `origin_in_rig_m` from each rig point and multiply
the resulting row vector by `workspace_axes_in_rig`. Recordings and landmark plots
continue to use rig coordinates.

## Coordinates and units

| Signal | Position | Velocity / acceleration | Meaning |
| --- | --- | --- | --- |
| Calibrated MediaPipe hand | m | m/s, m/s² | Accepted landmark in camera-0 rig coordinates. Hands alone can use the existing hand filters. |
| Calibrated MediaPipe body or face | m | m/s, m/s² | Landmark triangulated in camera-0 rig coordinates from at least two calibrated views. The camera observations must agree within the reprojection threshold. |
| Calibrated WiLoR hand | m | m/s, m/s² | Triangulated rig landmarks with optional Kalman or EMA smoothing. The displayed mesh is fitted to the smoothed landmarks when smoothing is enabled. |
| Camera hand/body/face | px | px/s, px/s² | Full-source image coordinates: x right, y down; excludes uncalibrated model depth |
| WiLoR Model 3D | m | m/s, m/s² | Model-estimated wrist-relative camera axes; wrist translation is absent, so wrist motion is zero in this space |

WiLoR model coordinates are separate from calibrated rig coordinates. Image
velocity depends on camera geometry, distance and resolution; it is not physical
speed. The units/coordinate frame appear above the plots. Moving cameras still
requires recalibration before using calibrated rig positions.

## Derivatives, timing and gaps

Velocity and acceleration use source-frame **host receipt timestamps**, not GUI
redraw times or model completion times. The inherited camera freshness/skew
checks still apply. These clocks do not establish hardware exposure timing or
synchronization. Repeated source frames never create extra motion observations.

**Fit window** defaults to 0.25 seconds. The fit is causal: it uses only recent
samples, with a linear fit for velocity and a quadratic fit once at least five
samples span 50 ms. Increasing the window reduces noise but smooths fast changes.
Derivatives amplify landmark noise and should be validated for research use.

Missing/non-finite points, rejected reconstruction, body visibility below 0.5,
clock reversals, and gaps longer than 0.5 seconds reset the fit. Reacquisition
starts new derivative estimates; it does not draw a velocity/acceleration spike
across the gap. Low-rate inference can therefore leave derivatives unavailable.
The readout shows unavailable estimates as a dash. Sample age is displayed.

Signal, landmark, model/mode, coordinate-shape and WiLoR track-identity changes
clear incompatible history. Body/face slots and MediaPipe hand labels are not
persistent person identities: use one person in view for interpretation. Multiple
same-labelled hands in a view are treated as ambiguous and excluded.

**History** controls the visible duration (2–60 seconds). Storage is bounded to
4096 selected-point samples and 61 recent fit samples; curves redraw at most
20 times per second and stop redrawing while the tab is hidden. Stopping cameras
retains the plotted history for review; restarting starts a new analysis session.
Existing raw video recording and hand streams are unchanged by the analysis tab.

The GUI extra includes PyQtGraph. If unavailable, the tab explains how to install
`mavis-track[gui]`; camera/inference controls remain available.
