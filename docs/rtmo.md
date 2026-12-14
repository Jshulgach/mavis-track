# RTMO-s body tracking on NVIDIA CUDA

RTMO-s is an optional body backend for the calibrated MAVIS Studio dashboard.
MediaPipe is the default. With RTMO-s selected, Hands and Face still use MediaPipe.

1. Install the GPU runtime in your MAVIS environment with
   `python -m pip install -e ".[gui,rtmo]"`. It requires an NVIDIA GPU, a
   compatible driver, CUDA 12 and cuDNN 9. Select a CUDA build compatible with
   your ONNX Runtime version. Install only one ONNX Runtime wheel in the environment. The GPU wheel also provides
   the CPU provider used by RTMPose. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider)
2. Obtain the **RTMO-s Body7 640×640** SDK ONNX export from the
   [OpenMMLab RTMO model zoo](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo).
   Use the downloaded ZIP or its `end2end.onnx` directly. MAVIS reads the file
   locally. Check the model terms for your intended use.
3. Start `mavis-track gui`. In **Live**, enable **Body** and select
   **RTMO-s (CUDA)** under **Body backend**. Choose your local model using
   **Model files…** or set `MAVIS_RTMO_MODEL` before opening MAVIS.
   On Windows, `MAVIS_CUDA_DLL_DIR` can point to an existing directory of
   compatible CUDA and cuDNN DLLs.
4. Check that at least two synchronized calibrated cameras can see the
   subject. Select the subject in **Person** if needed, enable **Broadcast
   over UDP/LSL**, and follow the [MyoArm UDP example](https://github.com/Jshulgach/mavis-track/blob/main/examples/03_streaming/README.md#drive-the-shoulder-and-elbow-in-myoarm).
   The stream identifies the body backend as `rtmo`.

The **Min Detection Conf** control sets the RTMO-s person-detection threshold.
The dashboard starts at 0.60.

RTMO-s estimates body landmarks and finds people in the same pass. MAVIS uses
the calibrated person lock and torso checks before streaming. The optional
**Verified person-lock fallback** can use current arm landmarks when the
torso match briefly fails.

In RTMO-s body-only mode, this option also checks unused synchronized
cameras when a single confirmed torso track has fewer than two views
of a shoulder. Each extra camera must match the original track uniquely
using calibrated arm and torso landmarks. Extra views cannot authorize
other cameras or change the person lock.

MAVIS triangulates only the missing shoulders in a separate pass. It keeps
the original track's timestamp and all existing 3D measurements. A new
shoulder must pass the usual reconstruction checks and agree with the
measured torso. Otherwise it stays missing in the rig landmarks.


### Brief left shoulder gaps in MyoArm

Enable **Estimate missing left shoulder** to let a confirmed subject retain a
recent torso reference for up to 120 ms. MAVIS requires current calibrated
observations of the right shoulder, elbow, wrist, and both hips, with a
consistent pelvis and right shoulder. A 3D estimate is sent separately from
the measured rig landmarks. The MyoArm bridge consumes it as the missing left
shoulder input and tags that slot with `estimated_body_slots`.

Choose [**Body filter**](landmark-analysis.md) to apply **Low-pass**
(default 180 ms) or **Kalman** before projection and streaming. Each method
preserves missing landmarks. The optional left-shoulder estimate uses the
filtered observations and stops as soon as the left shoulder is measured
again.

## Inspect camera reprojection

Open a shoulder review bundle in [Playback](playback.md) and select **Diagnostics**.
Use N and P to step through matched frames with differences over 100 mm.
The pink baseline and green recovery-enabled poses represent the same instant.
Each marker compares the two estimates at that time.

On the first frame after recovery, the violet comparison retries the
previous camera set using current selected pixels. It repeats the
triangulation threshold check without redoing identity or torso validation.
The comparison leaves both the recording and the live tracker unchanged.
