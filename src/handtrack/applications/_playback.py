"""Read-only session alignment and offline hand reconstruction for Studio."""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import cv2
import numpy as np

from handtrack.processing._triangulation import triangulate_consensus
from mavis_track._sync_analysis import load_session, video_path

DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
HAND_EDGES = tuple((0 if j % 4 == 1 else j - 1, j) for j in range(1, 21)) + ((5, 9), (9, 13), (13, 17))
TIPS = (4, 8, 12, 16, 20)
BODY_EDGES = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32),
)
FACE_CHAINS = (
    (33, 160, 158, 133, 153, 144, 33),
    (362, 385, 387, 263, 373, 380, 362),
    (61, 39, 0, 269, 291, 405, 17, 181, 61),
    (1, 4, 6, 168),
    (10, 338, 284, 454, 397, 152, 172, 234, 54, 109, 10),
)
FACE_EDGES = tuple((a, b) for chain in FACE_CHAINS for a, b in itertools.pairwise(chain))


def _time_axis(rows, field):
    stamps = np.array([float(row[field]) for row in rows])
    if not np.isfinite(stamps).all() or (np.diff(stamps) <= 0).any():
        raise ValueError(f"Invalid {field} timestamps")
    return stamps


def camera_index(frames, cameras, rate):
    """Prefer matching SDK IDs. Never repeat a frame or guess gaps from AVI frame numbers."""
    first = frames[cameras[0]]
    if all(row.get("sdk_frame_id") is not None for c in cameras for row in frames[c]):
        maps = []
        for c in cameras:
            m = {}
            for row in frames[c]:
                key = int(row["sdk_frame_id"])
                m[key] = row["video_frame_index"] if key not in m else -1
            maps.append(m)
        ids = np.array(sorted(set().union(*maps)), dtype=np.int64)
        index = np.array([[m.get(k, -1) for m in maps] for k in ids], dtype=np.int64)
        return ids, index, (ids - ids[0]) / rate, "SDK"
    master = _time_axis(first, "host_received_monotonic")
    index = np.full((len(master), len(cameras)), -1, np.int64)
    for c, camera in enumerate(cameras):
        times = _time_axis(frames[camera], "host_received_monotonic")
        right = np.minimum(np.searchsorted(times, master), len(times) - 1)
        left = np.maximum(0, right - 1)
        nearest = np.where(abs(times[left] - master) <= abs(times[right] - master), left, right)
        error = abs(times[nearest] - master)
        claimed = set()
        for k in np.argsort(error, kind="stable"):
            if error[k] > 0.5 / rate:
                break
            # Only the closest reference sample owns a particular camera frame.
            if nearest[k] not in claimed:
                index[k, c] = nearest[k]
                claimed.add(nearest[k])
    return np.arange(len(master)), index, master - master[0], "Host"


def recording(folder):
    folder = Path(folder).resolve()
    manifest, frames = load_session(folder)
    cams = manifest.get("camera_ids") or sorted(frames)
    if not cams or len(cams) != len(set(cams)) or set(cams) != set(frames):
        raise ValueError("Camera IDs do not match the video index")
    paths = [video_path(folder, manifest, c) for c in cams]
    hz = float(manifest["nominal_video_fps"])
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Invalid nominal frame rate")
    ids, index, times, clock = camera_index(frames, cams, hz)
    sizes = []
    for path in paths:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise OSError(f"Cannot open {path.name}")
            sizes.append((int(cap.get(3)), int(cap.get(4))))
        finally:
            cap.release()
    calibration = None
    ref = manifest.get("calibration") or {}
    if ref.get("file"):
        path = (folder / ref["file"]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Calibration path must be inside the recording")
        if path.is_file():
            if ref.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
                raise ValueError("Calibration hash mismatch")
            with np.load(path, allow_pickle=False) as z:
                if (
                    bool(z.get("quality_passed", False))
                    and str(z.get("coordinate_units")) == "meters"
                    and set(z["camera_ids"]) == set(cams)
                    and all(
                        tuple(z["image_sizes"][list(z["camera_ids"]).index(c)]) == size
                        for c, size in zip(cams, sizes)
                    )
                ):
                    K, R, T = [
                        np.stack([z[f"{key}_{c}"] for c in cams]) for key in ("camera_matrix", "R", "T")
                    ]
                    D = [z[f"dist_coeffs_{c}"].ravel() for c in cams]
                    calibration = {
                        "K": K,
                        "R": R,
                        "P": K @ np.concatenate([R, T.reshape(-1, 3, 1)], axis=2),
                        "D": np.stack([np.pad(x, (0, 14 - len(x))) for x in D]),
                    }
    return {
        "name": manifest.get("trial_name") or folder.name,
        "mode": "video",
        "videos": paths,
        "camera_ids": cams,
        "size": sizes[0],
        "sizes": sizes,
        "hz": hz,
        "sdk": ids,
        "index": index,
        "times": times,
        "clock": clock,
        "emg": manifest.get("emg"),
        "calibration": calibration,
        "threshold_px": 8.0,
    }


def reconstruct(pixels, K, D, R, P, threshold, stop=None):
    """Use the production consensus fit on batches of independent frame/joint observations."""
    n, c, j, _ = pixels.shape
    xyz = np.full((n, j, 3), np.nan)
    used = np.zeros((n, c, j), bool)
    if c < 2:
        return xyz, used
    for start in range(0, n, 256):
        if stop is not None and stop.is_set():
            raise InterruptedError("Cancelled")
        batch = pixels[start : start + 256].transpose(1, 0, 2, 3).reshape(c, -1, 2)
        valid = np.isfinite(batch).all(-1)
        xy = np.where(valid[:, :, None], batch, 0.0).astype(float)
        direction = np.stack([cv2.undistortPoints(pts[:, None], k, d)[:, 0] for pts, k, d in zip(xy, K, D)])
        h = np.concatenate((direction, np.ones((*valid.shape, 1))), axis=-1)
        rays = h @ R
        rays /= np.linalg.norm(rays, axis=2, keepdims=True)
        points, errors = triangulate_consensus(
            (h @ K.transpose(0, 2, 1))[:, :, :2], valid, P, rays, threshold
        )
        xyz[start : start + 256] = points.reshape(-1, j, 3)
        used[start : start + 256] = np.isfinite(errors).reshape(c, -1, j).transpose(1, 0, 2)
    return xyz, used


def smooth(points, times, seconds, subjects):
    result = points.copy()
    if seconds <= 0:
        return result
    for i, dt in enumerate(np.diff(times), 1):
        if subjects[i] != subjects[i - 1] or not 0 < dt <= 0.25:
            continue
        keep = np.isfinite(points[i - 1]).all(1) & np.isfinite(points[i]).all(1)
        result[i, keep] += np.exp(-dt / seconds) * (result[i - 1, keep] - points[i, keep])
    return result


def quality(points, edges):
    """Return segment lengths in mm and deviations from the take's median."""
    a, b = np.asarray(edges).T
    length = np.linalg.norm(points[:, a] - points[:, b], axis=2) * 1000
    ref = np.array(
        [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan for col in length.T]
    )
    return length, length - ref


def gap_events(points, joints, times):
    # Mark onset of internal gaps of at least 100 ms. Exclude untracked leading and trailing time.
    events = []
    for j in joints:
        frames = np.flatnonzero(np.isfinite(points[:, j, 0]))
        for a, b in itertools.pairwise(frames):
            if b > a + 1 and times[b] - times[a + 1] >= 0.1 - 1e-8:
                events.append((int(a + 1), j))
    return sorted(events)
