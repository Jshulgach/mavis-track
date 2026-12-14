"""Single-owner native capture/model worker with one bounded preview slot."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from handtrack.tracker import MediaPipeModeTracker, TrackingMode
from handtrack.tracker._mediapipe_modes import TrackingResult

from ._person_selection import detect_rtmpose_people
from ._region_inference import create_rtmpose


class _RTMPosePreview:
    mode = TrackingMode.POSE

    def __init__(self, paths):
        self.tracker = create_rtmpose(*paths, .5)

    def set_mode(self, mode):
        if mode is not self.mode:
            raise ValueError("RTMPose preview supports body only")

    def process(self, rgb):
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        views = detect_rtmpose_people(self.tracker, frame, 0)
        return TrackingResult(self.mode, poses=[view.landmarks for view in views])

    draw = staticmethod(MediaPipeModeTracker.draw)

    def close(self):
        self.tracker.close()


@dataclass(frozen=True)
class PreviewFrame:
    rgb: np.ndarray
    mode: TrackingMode
    detections: int
    fps: float


class PreviewWorker(threading.Thread):
    """All capture/model operations, including switches and cleanup, run here.

    GUI requests never wait for native calls. New previews replace the previous
    unread preview; no per-frame Qt signals or unbounded work queue are used.
    """

    def __init__(self, source=0, mode="hands", *, model="mediapipe", wilor_root=None,
                 wilor_device="auto", wilor_fast=False, rtmpose_paths=()):
        super().__init__(daemon=True, name="MAVIS-preview")
        self.source = source
        if model not in ("mediapipe", "wilor", "rtmpose"):
            raise ValueError("Unknown preview model")
        if model == "rtmpose" and (TrackingMode.parse(mode) is not TrackingMode.POSE or len(rtmpose_paths) != 2):
            raise ValueError("RTMPose preview requires Pose mode and two local ONNX model paths")
        if model == "wilor" and TrackingMode.parse(mode) is not TrackingMode.HANDS:
            raise ValueError("WiLoR supports hands only")
        self.model = model
        self._wilor_options = {"root": wilor_root, "device": wilor_device, "fast": wilor_fast}
        self._rtmpose_paths = tuple(rtmpose_paths)
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._mode = TrackingMode.parse(mode)
        self._requested_mode = self._mode
        self._revision = 0
        self._latest = None
        self._state = "starting"
        self._error = None
        self._published_at = None

    def request_mode(self, mode):
        mode = TrackingMode.parse(mode)
        with self._lock:
            self._requested_mode = mode
            self._revision += 1
            self._latest = None
            self._error = None

    def request_stop(self):
        self._stop_requested.set()
        with self._lock:
            self._latest = None
            self._state = "stopping"

    def poll(self):
        with self._lock:
            latest, self._latest = self._latest, None
            return latest, self._mode, self._state, self._error, self._published_at

    def run(self):
        capture = tracker = None
        try:
            settings = {}
            if isinstance(self.source, int):
                from mavis_track._webcam_settings import load_profile, open_webcam
                profile = load_profile()
                if self.source in profile["indices"]:
                    from mavis_track._webcam_windows import apply_controls
                    from unity_hand_tracking.webcam.multi_webcam import (
                        camera_inventory,
                        matching_sources,
                    )

                    expected = profile.get("identities", {}).get(str(self.source), "")
                    backend, devices = camera_inventory(profile["backend"])
                    source = self.source
                    if expected:
                        matches = matching_sources(devices, expected)
                        if len(matches) != 1:
                            raise RuntimeError("Webcam identity changed; reopen USB camera setup")
                        source = matches[0]
                    capture = open_webcam(source, backend, factory=cv2.VideoCapture)
                    if expected:
                        _, current = camera_inventory(backend)
                        if matching_sources(current, expected) != [source]:
                            raise RuntimeError("Webcam order changed during startup; reopen USB camera setup")
                    settings = profile["cameras"].get(str(self.source), {})
            if capture is None:
                capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                raise RuntimeError(f"Unable to open camera source {self.source!r}")
            if settings:
                from mavis_track._webcam_settings import apply_settings
                _, errors, _ = apply_settings(capture, settings, native=lambda values: apply_controls(source, values, expected_path=expected))
                if errors:
                    raise RuntimeError("Saved webcam settings could not be restored: " + "; ".join(errors.values()))
                for _ in range(4):
                    capture.read()
            if not isinstance(self.source, str):
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.model == "wilor":
                from ._wilor_preview import WiLoRModeTracker
                tracker = WiLoRModeTracker(**self._wilor_options)
            elif self.model == "rtmpose":
                tracker = _RTMPosePreview(self._rtmpose_paths)
            else:
                tracker = MediaPipeModeTracker(self._requested_mode)
            rate = float(capture.get(cv2.CAP_PROP_FPS))
            period = 1 / rate if isinstance(self.source, str) and np.isfinite(rate) and rate > 0 else 0
            with self._lock:
                self._mode = tracker.mode
                self._state = "running"
                self._published_at = time.perf_counter()
            failures = 0
            frames, started = 0, time.perf_counter()
            while not self._stop_requested.is_set():
                cycle_started = time.perf_counter()
                with self._lock:
                    mode, revision = self._requested_mode, self._revision
                if mode is not tracker.mode:
                    try:
                        tracker.set_mode(mode)
                        frames, started = 0, time.perf_counter()
                    except Exception as exc:  # noqa: BLE001 - Native worker boundary must report failures.
                        with self._lock:
                            if revision == self._revision:
                                self._error = f"Mode unavailable: {exc}"
                                self._requested_mode = tracker.mode
                        mode = tracker.mode
                    with self._lock:
                        self._mode = tracker.mode
                if self._stop_requested.is_set():
                    break
                ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    if isinstance(self.source, str):
                        # Leave the final packet queued until the GUI polls it.
                        with self._lock:
                            self._state = "ended"
                        break
                    failures += 1
                    if failures >= 5:
                        raise RuntimeError("Webcam stalled after five failed reads. Restart the camera.")
                    self._stop_requested.wait(0.05 * failures)
                    continue
                failures = 0
                if self._stop_requested.is_set():
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = tracker.process(rgb)
                tracker.draw(frame, result)
                display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                display.flags.writeable = False
                frames += 1
                preview = PreviewFrame(display, tracker.mode,
                    len(result.hands) + len(getattr(result, "faces", ())) + len(getattr(result, "poses", ())),
                    frames / max(time.perf_counter() - started, 1e-6))
                with self._lock:
                    if revision == self._revision and not self._stop_requested.is_set():
                        self._latest = preview
                        self._published_at = time.perf_counter()
                self._stop_requested.wait(max(0, period - (time.perf_counter() - cycle_started)))
        except Exception as exc:  # noqa: BLE001 - Native worker boundary must report failures.
            with self._lock:
                self._latest = None
                self._state = "error"
                self._error = f"Tracking stopped: {exc}"
        finally:
            for resource in (tracker, capture):
                if resource is not None:
                    try:
                        resource.close() if resource is tracker else resource.release()
                    except Exception as exc:  # noqa: BLE001 - Native worker boundary must report failures.
                        with self._lock:
                            self._state = "error"
                            self._error = f"Cleanup failed: {exc}"
            with self._lock:
                if self._state in ("starting", "running", "stopping"):
                    self._state = "stopped"
