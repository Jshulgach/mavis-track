"""Retry missing hand detections in camera regions suggested by nearby 3D evidence."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from copy import copy
from itertools import pairwise
from threading import Event

import cv2
import numpy as np

from ._playback import HAND_EDGES, reconstruct, smooth


def search_centers(data):
    """Interpolate *search windows only* within a subject. Never return pose estimates."""
    centers = np.full((len(data.times), len(data.videos), 2), np.nan)
    boundaries = np.flatnonzero(
        np.r_[True, (np.diff(data.subjects) != 0) | (np.diff(data.times) > 0.25), True]
    )
    for a, b in pairwise(boundaries):
        frames = np.flatnonzero(data.visible[a:b].sum(1) >= 10) + a
        if not len(frames):
            continue
        position = np.nanmedian(data.xyz[frames], axis=1)
        t = data.times[frames]
        times = data.times[a:b]
        idx = np.searchsorted(t, times)
        distance = np.minimum(
            abs(times - t[np.maximum(0, idx - 1)]), abs(times - t[np.minimum(len(t) - 1, idx)])
        )
        for c in range(len(data.videos)):
            projected = data.project(c, position)
            centers[a:b, c] = np.stack([np.interp(times, t, xy) for xy in projected.T], axis=1)
        centers[a:b][distance > 2.0] = np.nan
    return centers


def _candidate(tracker, image, side, contrast):
    """Undo quarter-turns and restore crop coordinates before returning pixels."""
    size = image.shape[0]
    if contrast is not None:
        gray = contrast.apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for k in (0, 2, 1, 3):
        result = tracker.process(np.ascontiguousarray(np.rot90(image, k)))
        if (
            not result.multi_hand_landmarks
            or len(result.multi_hand_landmarks) != 1
            or not result.multi_handedness
        ):
            continue
        label = result.multi_handedness[0].classification[0]
        if label.label != side or label.score < 0.65:
            continue
        xy = np.array([(p.x, p.y) for p in result.multi_hand_landmarks[0].landmark]) * size
        if np.linalg.norm(xy.mean(0) - size / 2) > 0.38 * size:
            continue
        for _ in range(k):
            xy = np.column_stack((size - 1 - xy[:, 1], xy[:, 0]))
        return xy, label.score
    return None


def retry_view(data, c, centers, confidence, stop, advance):
    """Return additional detections for one camera. Existing observations are immutable."""
    from mavis_track import _mediapipe as mp

    width, height = data.sizes[c]
    region = data.ir_regions[c] if data.ir_regions else None
    size = min(width, height, max(128, region[2] - region[0]) if region else round(0.38 * min(width, height)))
    contrast = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8)) if region else None
    right = data.side.lower().startswith("right")
    side = "Right" if right == data.source_labels else "Left"
    output = np.full((len(data.times), 21, 2), np.nan)
    scores = np.full(len(data.times), np.nan)
    search = (
        ~data.visible.all(1)
        & ~np.isfinite(data.pixels[:, c]).any((1, 2))
        & np.isfinite(centers[:, c]).all(1)
        & (data.index[:, c] >= 0)
    )
    search &= (centers[:, c] >= 0).all(1) & (centers[:, c] < (width, height)).all(1)
    indices = np.flatnonzero(search)
    if not len(indices):
        return output, scores
    cap = cv2.VideoCapture(str(data.videos[c]))
    try:
        pos = 0
        with closing(
            mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=confidence,
                min_tracking_confidence=0.45,
            )
        ) as tracker:
            for step, i in enumerate(indices):
                if stop.is_set():
                    raise InterruptedError("Cancelled")
                frame = int(data.index[i, c])
                if frame != pos and not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise OSError("Failed to seek to the indexed hand frame")
                ok, image = cap.read()
                if (
                    not ok
                    or image.shape[1::-1] != (width, height)
                    or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - frame - 1) > 0.5
                ):
                    raise OSError(f"Cannot decode camera {c} frame {frame}")
                pos = frame + 1
                x, y = np.clip(
                    np.rint(centers[i, c] - size / 2).astype(int), 0, (width - size, height - size)
                )
                match = _candidate(tracker, image[y : y + size, x : x + size], side, contrast)
                if match is not None:
                    output[i] = match[0] + (x, y)
                    scores[i] = match[1]
                if step % 10 == 0:
                    advance(step, len(indices))
    finally:
        cap.release()
    return output, scores


def _consistent(data, points, candidates):
    """Reject implausible new bones, isolated points, and abrupt jumps. Keep prior measurements."""
    edges = [*HAND_EDGES, (5, 17)]
    a, b = np.asarray(edges).T
    reference = np.linalg.norm(data.xyz[:, a] - data.xyz[:, b], axis=2)
    lengths = np.linalg.norm(points[:, a] - points[:, b], axis=2)
    medians = np.array(
        [np.median(x[np.isfinite(x)]) if np.isfinite(x).sum() >= 10 else np.nan for x in reference.T]
    )
    bad = abs(lengths - medians) > np.maximum(0.008, 0.38 * medians)
    for k, (p, q) in enumerate(edges):
        candidates[bad[:, k], p] = False
        candidates[bad[:, k], q] = False

    proposed = data.visible | candidates
    # At least one adjacent frame with the same subject and plausible displacement.
    dt = np.diff(data.times)
    adjacent = (np.diff(data.subjects) == 0) & (dt <= 0.065)
    near = np.linalg.norm(np.diff(points, axis=0), axis=2) <= (0.010 + 1.6 * dt[:, None])
    near &= adjacent[:, None] & proposed[1:] & proposed[:-1]
    linked = np.zeros_like(candidates)
    linked[1:] |= near
    linked[:-1] |= near
    candidates &= linked
    proposed = data.visible | candidates
    connected = np.zeros_like(candidates)
    for k, (p, q) in enumerate(edges):
        if np.isfinite(medians[k]):
            connected[:, p] |= proposed[:, q]
            connected[:, q] |= proposed[:, p]
    return candidates & connected


def merge_views(data, detections, scores, stop=None):
    """Add only previously missing joints supported by fresh multiview geometry."""
    fresh = np.isfinite(detections).all((2, 3)) & ~np.isfinite(data.pixels).any((2, 3))
    pixels = np.where(fresh[:, :, None, None], detections, data.pixels)
    idx = np.flatnonzero(fresh.any(1))
    xyz = data.xyz.copy()
    used = data.used.copy()
    if len(idx):
        fitted, inliers = reconstruct(pixels[idx], data.K, data.D, data.R, data.P, data.threshold, stop)
        # Require each new contributing view to support several landmarks in this hand.
        supported = inliers.sum(2) >= 6
        eligible = (inliers & fresh[idx, :, None]).any(1) & (inliers.sum(1) >= 2)
        eligible &= (inliers & supported[:, :, None]).sum(1) >= 2
        eligible &= ~data.visible[idx] & np.isfinite(fitted).all(2)
        # A close fit between two rays can still disagree grossly with a third view.
        # Test additional observations in the original distorted image coordinates.
        pairs = inliers.sum(1) == 2
        for c in range(len(data.videos)):
            other = pairs & ~inliers[:, c] & np.isfinite(pixels[idx, c]).all(2)
            if other.any():
                projected = data.project(c, fitted[other])
                error = np.linalg.norm(projected - pixels[idx, c][other], axis=1)
                eligible[other] &= error <= 3 * data.threshold
        mask = np.zeros_like(data.visible)
        mask[idx] = eligible
        xyz[idx] = np.where(eligible[:, :, None], fitted, xyz[idx])
        mask = _consistent(data, xyz, mask)
        xyz[~mask] = data.xyz[~mask]
        used[idx] = np.where(mask[idx, None, :], inliers, used[idx])
    result = copy(data)
    result.xyz = xyz
    result.used = used
    # Keep retries available for diagnostic inspection, even when excluded by the fit.
    result.pixels = pixels
    result.scores = np.where(fresh, scores, data.scores)
    result.baseline = data.filtered
    result.filtered = smooth(xyz, data.times, data.smooth_ms / 1000, data.subjects)
    result.configure_mode()
    result.reacquired = data.reacquired | (result.visible & ~data.visible)
    return result


def recover(data, confidence, stop, progress):
    """Offline recovery for an indexed hand take with known side and calibration."""
    if data.mode != "hand" or not data.side.lower().startswith(("right", "left")):
        raise ValueError("Hand recovery requires a hand recording with a known side.")
    centers = search_centers(data)
    pixels = np.full_like(data.pixels, np.nan, dtype=float)
    scores = np.full_like(data.scores, np.nan, dtype=float)
    count = len(data.videos)
    done = [0.0] * count
    failed = Event()

    def run(c):
        if stop.is_set() or failed.is_set():
            raise InterruptedError("Cancelled")

        def advance(k, total):
            if failed.is_set():
                raise InterruptedError("Another video failed")
            done[c] = k / total
            progress[0] = int(95 * sum(done) / count)

        pixels[:, c], scores[:, c] = retry_view(data, c, centers, confidence, stop, advance)
        advance(1, 1)

    with ThreadPoolExecutor(max_workers=min(count, 4), thread_name_prefix="hand-crop") as pool:
        jobs = [pool.submit(run, c) for c in range(count)]
        try:
            for job in as_completed(jobs):
                job.result()
        finally:
            failed.set()
    result = merge_views(data, pixels, scores, stop)
    progress[0] = 100
    return result


def short_bridges(data):
    """Display-only linear interpolation over brief, slow, within-subject dropouts."""
    out = np.full(data.filtered.shape, np.nan)
    if data.mode != "hand":
        return out
    boundaries = np.cumsum(np.r_[0, np.diff(data.subjects) != 0])
    for j in range(21):
        present = np.flatnonzero(data.visible[:, j])
        if len(present) < 2:
            continue
        a, b = present[:-1], present[1:]
        dt = data.times[b] - data.times[a]
        distance = np.linalg.norm(data.xyz[b, j] - data.xyz[a, j], axis=1)
        valid = (
            (b > a + 1)
            & (dt <= 0.100001)
            & (boundaries[a] == boundaries[b])
            & (distance <= np.minimum(0.035, 0.008 + 0.75 * dt))
        )
        for left, right in zip(a[valid], b[valid]):
            t = data.times[left + 1 : right]
            weight = ((t - data.times[left]) / (data.times[right] - data.times[left]))[:, None]
            out[left + 1 : right, j] = (1 - weight) * data.filtered[left, j] + weight * data.filtered[
                right, j
            ]
    return out
