# RTMPose body tracking

From a MAVIS source checkout, install the optional runtime with `python -m pip install -e ".[gui,rtmpose]"`.
Use local OpenMMLab ONNX exports for [Halpe26 body and LaPa106 face](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose). Extract each `end2end.onnx` to a distinct filename. The body detector accepts a YOLOX deployment export with `dets` and `labels` outputs. The face detector accepts the MediaPipe [BlazeFace Short Range](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) model. The backend opens supplied files and performs inference locally.


## Studio and calibrated streaming

1. Start `mavis-track gui` for a calibrated multi-camera rig. In **Live**, select **Body**, then choose **RTMPose** under **Body backend**. MediaPipe is the default.
2. Choose a Halpe26 RTMPose ONNX export and a YOLOX person detector ONNX export. **Model files…** changes these paths. You can also set `MAVIS_RTMPOSE_MODEL` and `MAVIS_RTMPOSE_DETECTOR` before launching MAVIS.
3. In **Settings → Streaming**, enable **Broadcast over UDP/LSL**. Keep the shoulders, hips, right elbow, and right wrist visible across at least two synchronized, calibrated cameras. When multiple people are visible, choose one from **Person**.
4. Follow the [MyoArm UDP example](https://github.com/Jshulgach/mavis-track/blob/main/examples/03_streaming/README.md#drive-the-shoulder-and-elbow-in-myoarm) to start its bridge and viewer.

The body detector uses the calibrated person lock. Hands and Face remain separate region controls and use MediaPipe in this mode. The bridge receives a 33-slot body array in calibrated rig metres with unavailable landmarks encoded as JSON null. RTMPose packets include `body_backend: "rtmpose"`. Switching detectors resets subject association.

RTMPose body-only tracking can reuse a single-person detector box for one more frame within 60 ms per camera. RTMPose still estimates new keypoints from that frame, and MAVIS checks the calibrated person match before streaming. Additional regions use fresh detections for hand and face crops. MAVIS rejects impossible 3D torso spans during person matching and calibrated body reconstruction. Rejected points stay unavailable in the stream.

In **Live**, enable **Verified person-lock fallback** to keep a confirmed subject
through a brief torso mismatch. The option starts off. It uses current RTMPose
arm landmarks when the torso-only match fails within 180 ms of the last
confirmation. Two calibrated cameras must still corroborate the identity. The
fallback preserves the original torso lock and its confirmation time. The live stream uses current-frame landmarks from the matched views.

For 2D webcam or video preview, start `mavis-track gui --studio` and select **RTMPose** in **Model**. Compact Studio previews the body from one source. Calibrated MyoArm streaming uses the multi-camera dashboard.

## Python API

```python
from mavis_track.rtmpose import RTMPoseTracker

with RTMPoseTracker("body-m.onnx", layout="halpe_26", detector_path="yolox-tiny.onnx") as tracker:
    observation = tracker.process(frame_bgr)
    if observation is not None:
        print(observation.points_px, observation.valid)
        body_pixels = observation.mediapipe_body_pixels()
```

Use `layout="lapa_106"` for Face6 and the face detector model. A caller-supplied
`bbox=(x0, y0, x1, y1)` selects a particular subject and bypasses automatic
detection. Automatic detection returns no result for zero or ambiguous crops.
Coordinates are in the input image, in pixels, with x right and y down.
Scores are raw model outputs. Body mapping carries the 17 shared keypoints
into 33 slots and leaves unobserved slots as NaN. Use calibrated cameras and
time-matched observations for rig-space 3D reconstruction.

LaPa landmarks describe 2D face geometry. Continue to use MediaPipe Face
Landmarker for expression coefficients and its face transform. Model and detector
files are user-supplied and can carry terms separate from the MAVIS package.
