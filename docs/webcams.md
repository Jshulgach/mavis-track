# Windows USB webcams

MAVIS discovers Windows USB camera names and DirectShow device paths automatically.
Camera models do not need custom setup. Driver support still determines which
controls and video modes are available.

## Choose cameras { #set-up-three-cameras }

```powershell
mavis-track cameras --backend webcam
```

- Check names and previews, then uncheck any camera you want to exclude. During
  capture, each toggle affects only its own source. Stopped sources keep their
  dashboard tile and can be selected again.
- **Stop cameras** releases all streams and keeps the selection. Set the cameras
  you want, then click **Start selected cameras**. If you turn every camera off,
  select a camera or use **Start selected cameras** to resume.

**Retry with MJPEG / up to 15 FPS** is on by default. If a selected camera
fails to start, Setup requests MJPEG and a lower frame rate for the selected
cameras before retrying. Existing previews may pause briefly during the mode
change. Check each camera's actual format and received FPS in Camera Controls.
Uncheck the retry option to keep your preferred modes when a source fails.

You can also enter source indices and use **Find / preview sources** to probe
them. The continue action (**Start calibration** in calibration setup) requires the selected sources to be running, so an
unapplied selection cannot be saved accidentally. The selection order becomes
the calibration order.

Choose a camera or **All cameras** in the settings panel. **Change video mode** enables width, height, requested FPS and format. MJPEG can reduce USB
bandwidth when the driver supports it. These are requests, not a complete list of
advertised modes: verify the actual resolution, format and reported/received FPS
shown below the controls. A driver may report no FPS; received FPS is measured.

If a preview shows **Stalled**, use **Restart camera** on that camera's tile.
MAVIS reopens that source with its current mode and leaves other feeds running.
In the live dashboard, open **Camera settings…** to reach the same preview
tiles. End an active recording before restarting a feed. If a camera driver
stays blocked or the camera disconnects, check its USB connection and retry.

Exposure uses driver units, including negative values, rather than a universal
millisecond scale. On DirectShow, MAVIS reads native min/max/step and auto/manual
capabilities. Unsupported controls are disabled. An unknown range is labelled as
driver units; successful writes still require readback where available.
Some OpenCV/driver combinations cannot report auto-exposure state. The panel
distinguishes an acknowledged request from confirmed device readback.

Set exposure to **Manual** and adjust it while checking the image. Reduce motion
blur without making the board too dark. Focus the board where supported.
**Start calibration** switches supported autofocus cameras to manual at their
current focus position, waits for fresh frames and verifies focus readback.
If a driver refuses or cannot confirm the lock, setup stays open with the reason;
set Manual focus in Camera Controls and retry. Optional gain, white balance and zoom controls are shown
according to driver support. **Driver settings** opens the selected
DirectShow camera's native settings panel; close that panel before continuing.

Use **Save and continue** to persist the selected devices and applied
settings. Profiles are local, not part of the repository:
`%LOCALAPPDATA%\mavis-track\calibration\webcam\webcam-settings.json`.
Override this location with `MAVIS_WEBCAM_PROFILE`. Known DirectShow device paths
allow saved settings to follow cameras when numeric USB source indices change.
Where identities cannot be verified, check camera order from the previews.

## Check cameras individually, then together

If each camera works on its own but the group does not, compare both cases
using `mavis-track cameras --backend webcam` before collecting calibration data:

1. Stop other applications using the cameras. Check the physical names and
   previews; source indices depend on the capture backend.
2. Use **Stop cameras**, select one source, and **Start selected cameras**.
   Check its actual resolution, format, and received FPS in Camera Controls.
   Repeat for each source using the same intended video modes.
3. Stop capture, select the full group, and start the selected cameras together.
   Check every live preview and received FPS. Successful individual tests do
   not establish that the shared USB controller can sustain the group.
4. If only the group fails, try **Retry with MJPEG / up to 15 FPS**, lower the
   requested resolution, or move a camera to a different USB controller. Verify
   the actual settings after each change; driver support varies.
5. Restore the intended selection and order before calibration. Changing video
   mode can make an existing calibration incompatible, so restore its recorded
   settings or recalibrate before using 3D reconstruction.

## Calibration troubleshooting

From a source checkout, launch calibration with the virtual environment's
entry point to avoid accidentally running a global Python installation:

```powershell
.\.venv\Scripts\mavis-track.exe calibrate --backend webcam
```

A shell's `(.venv)` prompt alone does not identify which executable ran.
Use `Get-Command mavis-track` in PowerShell or `where mavis-track` in Command
Prompt to check command resolution. A traceback pointing into a global
`.pyenv` Scripts directory indicates that installation supplied the launcher.

After camera startup, `Calibration capture sources (N): [...]` reports the
actual source IDs used for board capture. Check this list against your chosen
sources and verify every preview is live. Camera startup errors are printed
alongside it when available. An earlier discovery/probe count does not replace
the final capture list.

Calibration accepts both OpenCV 4 and OpenCV 5 ChArUco detection layouts.
The explicit point/ID shapes are normalized before drawing, and observations
are copied so subsequent detector calls cannot overwrite captured corners.

## Record a trial

Open the dashboard with `mavis-track gui --backend webcam`. Use **Choose
cameras…** in **Live** to select one or more sources, then **Start Cameras**.
In **Live → Trial**, enter a trial name and select a video output folder.
In **Settings → Recording and sync**, choose MJPG or lossless FFV1 and set playback
FPS close to the webcam's measured rate.

Use **Start Recording** and **Stop Recording** to save a raw AVI for each
selected camera, with the source ID and frame timing in `frames.jsonl`.
Switching between the **Controls** and **Settings** tabs in Live keeps recording running. Stopping the cameras or closing
the dashboard finishes the writers first. A trial is marked incomplete
if any selected camera produced no saved frames.

For a separate trial controller, check **Enable local UDP control** in
**Settings → Recording and sync** and click **Apply UDP settings**.
Use the same port in the controller (default `5015`).
See the [localhost camera recording protocol](optitrack-recording.md#local-camera-recording-control).
For combined trials, see [Nexus network start and stop](vicon-sync.md#start-and-stop-a-named-trial).
Webcam frame timestamps use the host clock when a frame is received.
OptiHub presets, exposure pulse output and hardware frame timestamps
are unavailable through the webcam backend.

## Calibrate

```powershell
mavis-track calibrate --backend webcam
```

Camera setup opens first. New calibration does not require an existing
calibration file or camera profile. Select and start the cameras, check that the
printed board is sharp, then click **Start calibration**.
Webcams can use different resolutions. Choose each camera's mode in **Camera
Controls** and verify its actual resolution before starting calibration. For
example, use 320×240 for the LifeCam and 640×480 for the other cameras. MAVIS
fits and saves the calibration at each camera's native resolution. Keep those
modes for tracking with that calibration.
After setup, webcams use the same staged calibration window as OptiTrack:
individual camera intrinsics, then overlapping camera pairs. A connected chain
such as 0–1, 1–2 and 2–3 is sufficient for four cameras.

Use the board dimensions configured for the webcam backend. Generate a matching
board with `mavis-track board --backend webcam` and verify the printed square
size before capture. Vary the board's position, distance and tilt between captures,
and hold it still for each observation. Capture controls, motion diagnostics,
manual `C` capture and observation checkpoints are shared with OptiTrack.
Camera testing and calibration reuse the OptiTrack dashboard palette, grouped
sidebar and action styles. Text size can be increased without shrinking the
camera images. Calibration also exposes Pause/Resume, Next/finish and Cancel
buttons alongside the keyboard shortcuts.

Video mode and lens controls are locked during calibration and tracking. Exposure,
gain and white balance remain available; changes discard stale frames and restart
the capture wait. USB receipt timestamps are not hardware exposure synchronization.

Captured corners must constrain the board pose, as well as meet the minimum
corner count. A narrow partial board with most corners on one row is rejected
with guidance to show more of the board. Intrinsic fitting also checks this
geometry in older saved observations before splitting training/held-out views.
The 1.5 px validation limit applies to the worst held-out view, not the aggregate RMS.

If capture stopped after intrinsics or during alignment, resume on the same rig:

```powershell
mavis-track calibrate --backend webcam --resume-latest
```

Or choose an explicit checkpoint with `--resume "path/to/calibration_observations_....npz"`.
Setup verifies device identities, resolution, format, focus and zoom. Usable
intrinsic captures are reused and validated again; missing views/alignment are
collected live. The source archive stays unchanged, and a new checkpoint records
its origin. Keep the camera mounts and board dimensions unchanged.

Once alignment observations are complete, camera-free recovery is also available:

```powershell
mavis-track replay-calibration --backend webcam --latest
```

Replay alone cannot collect a missing alignment stage.

Quality gates and atomic publication remain unchanged: failed/cancelled calibration
preserves the previous validated file. Archives include actual webcam settings.
Changed resolution, video format, device identity, focus or zoom prevents incompatible calibrated
3D reconstruction. Exposure and color changes do not invalidate camera geometry.

## Track

Both camera dashboards provide **Display → Text size** (80–200%) and
**Fit full image / Fill area**. Text uses point sizes and refreshes after monitor
DPI changes; moving an oversized window to a smaller monitor shrinks it to the
usable desktop. The sidebar resizes beside the video and scrolls on small screens;
smoothing settings use one field per row. Fill area crops only the displayed
image, preserving inference and calibration inputs.

```powershell
mavis-track gui --backend webcam
```

The advanced multi-camera dashboard is the default for every camera backend.

The source numbers belong to the selected Windows capture backend. **Auto**
chooses one backend for the group, preferring DirectShow when it discovers
cameras there. Changing backends remaps cameras by device path where possible.
Check the physical camera names next to the source numbers.

If a selected camera fails during startup, the live dashboard keeps the working
feeds and lists the failed source in **Camera Setup**. The camera setup dialog
also keeps successful previews running. Uncheck failed sources before saving a
different selection. Calibrated 3D still requires a compatible camera set.

The tracking panel keeps a separate calibration notice visible while inference is
off. Before startup it reports whether the configured file exists; starting
cameras validates that file against the selected devices, mode and lens settings.
A loaded calibration remains identified as loaded when a per-camera mode pauses
rig 3D. Hover the notice to see the file path. Mismatch notices report the
expected/current settings so the calibrated configuration can be restored.

The older `--advanced-hands` flag remains accepted. **Start Cameras** and
**Stop Cameras** start/stop the tracking group. **Choose cameras…** opens the
same selection window, first stopping active tracking and then restarting with
your saved sources. **Exposure…** adjusts live controls with
geometry locked. **Use for 3D** checkboxes only control reconstruction, and are
disabled without usable calibration; they do not start or stop USB streams.
Stop first to change video mode, focus or zoom. Without usable calibration, camera video and per-camera 2D
tracking remain available and calibrated 3D is disabled.

**Model** selects MediaPipe or optional WiLoR. For MediaPipe, select any
combination of **Hands**, **Body**, and **Face**. Start cameras and check
**Inference** when ready. Changing the selected regions or disabling
inference keeps the cameras running. Clearing all regions pauses region
inference; person detection can continue when the Person selector is enabled.
Raw feeds stay visible during model loading and errors. **Show 3D**
displays all selected MediaPipe regions together when at least two enabled
cameras with matching calibration provide agreeing views. With **Person** off,
keep one subject in view for Body and Face. Use Hands alone for the existing hand angles and
landmark streams. Webcam WiLoR provides per-camera hand mesh and joint previews.
WiLoR needs its
[separate environment and assets](wilor.md).

With two calibrated cameras, region inference can select a fresh buffered frame
when the latest host receipt times differ by more than 50 ms. Frames still
expire after 250 ms, and capture does not wait for the other camera. Receipt-time
alignment does not establish synchronized camera exposures.

### Select a person

In **Live**, set **Person** to **Auto (single)** to lock onto a sole visible
person, or choose a numbered person when several are visible. Calibrated
streaming needs agreeing, time-matched views from at least two cameras.
If the selected person leaves or a crossing makes identity ambiguous,
streaming pauses until you choose again. **Off (legacy)** preserves independent
per-camera inference. Cache the pose model with `mavis-track models pose`
before working offline.

Selected hands use the regular UDP/LSL channels even with Body or Face enabled.
Matched body/hand batches also use localhost UDP `5011`. See the
[MyoHand/MyoArm bridge instructions](https://github.com/Jshulgach/mavis-track/blob/main/examples/03_streaming/README.md).

### Single-camera Studio

`mavis-track gui --studio --backend webcam` explicitly opens the single-camera Studio. Its **USB camera
setup** button stops the current stream before opening setup, then resumes the first
selected source. Studio previews one source; use the advanced command above for
calibrated multi-camera tracking.

Native controls vary between drivers. A supported-looking range is not proof that
a device accepts a requested value: errors and actual readback remain visible.
Three cameras can also exceed a shared USB controller's bandwidth. Test the
selected modes together, and check received FPS before collecting calibration data.
