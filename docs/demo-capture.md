# Reproduce the MAVIS demo

Use the included hand video to try the current app without a webcam or calibration.
Run commands from the repository root, with the virtual environment activated and
`python -m pip install -e ".[gui]"` completed. See the README for supported Python versions.

## Studio

```sh
python -m mavis_track demo --source docs/source/_static/HandDynamic.mp4 --mode hands
```

Keep **MediaPipe** and **Hands** selected. The preview should show the hand video,
landmark overlay, detection count, and processing status. The input is prerecorded;
the overlay is computed by the running app. The file ends rather than looping.
Use **Start camera** to restart the selected file if needed.

## Numeric recording and export

Use a session name that does not already exist:

```sh
python -m mavis_track record --source docs/source/_static/HandDynamic.mp4 --frames 180 --save-video --session-name video-demo
python -m mavis_track export recordings/video-demo
python -m mavis_track replay recordings/video-demo
```

Expected recording files: `session.json`, `landmarks.npz`, and `annotated.mp4`.
Expected exports under `exports/`: `landmarks.csv`, `angles.csv`, `hands.csv`,
and `export_manifest.json`. Replay opens the recorded landmark visualization.
The Studio preview and the CLI recording/export are separate workflows.

The record/export sequence was exercised on Windows with Python 3.11,
MediaPipe 0.10.14, and OpenCV 4.13.0 at application commit
`6dbce3f1bced910e02ac55a0fb83b3aecbc066fe` on November 17, 2026.
The resulting session contained 180 frames, video timestamps, and image-normalized
coordinates. This checks the workflow, not tracking accuracy or cross-platform performance.

## Published tracking clip

[This annotated clip](media/mavis-hand-pose.mp4) is the output of the checked 180-frame CLI session
above, captured November 17, 2026. It shows computed MediaPipe landmarks on
`HandDynamic.mp4`, not the Studio window. The MP4 preserves the original output;
the looping GIF uses 15 fps and an 800-pixel width without changing playback speed.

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
