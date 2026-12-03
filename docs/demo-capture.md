# Reproduce the MAVIS demo

## Studio

`mavis-track demo` opens one webcam in Studio. Use the
[installation guide](installation.md) to set up the desktop demo.

### Sample video

[Download the sample hand video](source/_static/HandDynamic.mp4){ download="HandDynamic.mp4" } and run this
command from the download folder. From a source checkout, use
`docs/source/_static/HandDynamic.mp4` as the input path.

```sh
mavis-track demo --source HandDynamic.mp4 --mode hands
```

Select **MediaPipe** and **Hands**. Studio computes the overlay as it plays the
video. Click **Start camera** to play it again. For live multi-camera tracking,
run `mavis-track gui --backend webcam` and follow the [camera guide](backends.md).

## Numeric recording and export

Run these commands in the folder containing `HandDynamic.mp4` and choose an
unused session name.

```sh
mavis-track record --source HandDynamic.mp4 --frames 180 --save-video --session-name video-demo
mavis-track export recordings/video-demo
mavis-track replay recordings/video-demo
```

The session contains `session.json`, `landmarks.npz`, and `annotated.mp4`.
Open `exports/` for the CSVs and export manifest.

## Published tracking clip

[Watch the annotated CLI output](media/mavis-hand-pose.mp4) from `HandDynamic.mp4`.

??? note "Capture details"

    The Windows run on November 17, 2026 used Python 3.11, MediaPipe 0.10.14,
    and OpenCV 4.13.0 at commit `6dbce3f1bced910e02ac55a0fb83b3aecbc066fe`.
    The session contains 180 frames, video timestamps, and image-normalized
    coordinates. It verifies record/export behavior on that setup. The looping
    preview is 800 pixels wide at 15 fps and preserves playback speed.

<div class="grid cards" markdown="1">

-   [OptiTrack tracking](backends.md#optitrack)

    ![Multiple OptiTrack feeds with hand landmarks and a 3D reconstruction](source/_static/optitrack_gif_3_2_25.gif){ loading=lazy }

-   [Robot integration](integration.md#udp-and-lsl)

    ![Robot arm responding to tracked hand motion](source/_static/robot-grasping-gui-trim.gif){ loading=lazy }

</div>

## Browser camera

Open the [Playground](demo.md) over HTTPS or localhost and allow camera access.
If the feed stays blank, check browser and system permissions and close other
apps using the camera. Use even light and keep your hands in frame.

## Recording a public demo

Capture just the Studio window at approximately 1280 × 720 or higher. Show
15–25 seconds of actual landmark motion with the model/mode and status visible.
An optional second clip can show replay after the numeric session has been recorded.
Keep terminal setup and long package installs out of the short preview.

Use the caption **“MAVIS Studio · MediaPipe hands · prerecorded video input”**.
Include the application commit, capture date, Python/dependency versions, and
source filename alongside published media. Preserve the original recording;
disclose any speed changes or cuts in a derived preview. Tracking IDs are short-lived
associations, and inferred coordinates/angles are not validated clinical measurements.
