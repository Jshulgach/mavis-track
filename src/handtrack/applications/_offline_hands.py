"""Offline hand model comparison. No capture device or live stream is opened."""

from __future__ import annotations

from contextlib import ExitStack
from copy import copy

import cv2
import numpy as np

from ._playback import reconstruct, smooth


def _detect(data, engine, side, confidence, stop, progress):
    from mavis_track import HandTracker
    from mavis_track.wilor import WiLoRTracker

    pixels = np.full((len(data.sdk), len(data.videos), 21, 2), np.nan)
    scores = np.full(pixels.shape[:2], np.nan)
    for c, path in enumerate(data.videos):
        if stop.is_set():
            raise InterruptedError
        with ExitStack() as stack:
            cap = cv2.VideoCapture(str(path))
            stack.callback(cap.release)
            if not cap.isOpened():
                raise OSError(f"Could not read {path.name}")
            if engine == "WiLoR":
                tracker = WiLoRTracker(confidence=confidence)
            else:
                # Match bundles produced using the detector's own handedness labels.
                tracker = HandTracker(confidence=confidence, mirrored=data.source_labels)
            stack.callback(tracker.close)
            crop = engine == "MediaPipe · IR crop"
            if crop:
                if data.ir_regions is None:
                    raise ValueError("Missing infrared crop coordinates")
                x, y, right, bottom = data.ir_regions[c]
                contrast = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8))
            pos = 0
            for i, frame in enumerate(data.index[:, c]):
                if stop.is_set():
                    raise InterruptedError
                if frame < 0:
                    continue
                if frame != pos and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame)):
                    raise OSError("Could not seek to indexed camera frame")
                ok, image = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - frame - 1) > 0.5:
                    raise OSError(f"Decode failed at camera {c}, frame {frame}")
                pos = frame + 1
                if crop:
                    gray = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
                    image = cv2.cvtColor(contrast.apply(gray), cv2.COLOR_GRAY2BGR)
                result = tracker.process(image, timestamp=float(data.times[i]))
                hands = [hand for hand in result.hands if hand.handedness == side]
                if len(hands) == 1:
                    hand = hands[0]
                    if engine == "WiLoR":
                        pixels[i, c] = hand.image_landmarks
                    else:
                        pixels[i, c] = hand.raw_landmarks[:, :2] * (image.shape[1], image.shape[0])
                        if crop:
                            pixels[i, c] += (x, y)
                        scores[i, c] = hand.handedness_score
                if i % 10 == 0:
                    progress[0] = int(95 * (c + i / len(data.sdk)) / len(data.videos))
    return pixels, scores


def reprocess(data, engine, side, confidence, threshold, smoothing_ms, stop, progress):
    """Make a comparison in memory, preserving every source measurement and timestamp."""
    if not data.calibrated or len(data.videos) < 2:
        raise ValueError("Hand reconstruction requires at least two calibrated cameras.")
    if engine == "Recover occlusions":
        from ._hand_recovery import recover

        return recover(data, confidence, stop, progress)
    if engine == "Saved detections":
        if data.mode != "hand":
            raise ValueError("No cached hand detections")
        pixels = data.pixels
        scores = data.scores
    else:
        if engine not in ("MediaPipe", "MediaPipe · IR crop", "WiLoR"):
            raise ValueError("Unknown hand backend")
        pixels, scores = _detect(data, engine, side, confidence, stop, progress)
    xyz, used = reconstruct(pixels, data.K, data.D, data.R, data.P, threshold, stop)
    if not np.isfinite(xyz).any():
        raise ValueError("No hand could be reconstructed with these settings. Original playback retained.")
    result = copy(data)
    result.mode = "hand"
    result.side = data.side if engine == "Saved detections" else side + " hand"
    result.detector = data.detector if engine == "Saved detections" else engine
    result.threshold = threshold
    result.smooth_ms = smoothing_ms
    result.pixels = pixels
    result.scores = scores
    result.xyz = xyz
    result.used = used
    result.filtered = smooth(xyz, data.times, smoothing_ms / 1000, data.subjects)
    result.baseline = data.filtered if data.mode == "hand" and data.side == result.side else xyz
    result.configure_mode()
    result.reacquired = (
        data.reacquired & result.visible if engine == "Saved detections" else np.zeros_like(result.visible)
    )
    progress[0] = 100
    return result
