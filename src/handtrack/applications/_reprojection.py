"""Calibrated replay geometry. Coordinates are metres in the camera-0 frame."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from handtrack.processing._triangulation import triangulate_consensus

from ._landmark_sources import BODY_NAMES, FACE_NAMES, HAND_NAMES
from ._playback import (
    BODY_EDGES,
    FACE_EDGES,
    HAND_EDGES,
    TIPS,
    gap_events,
    quality,
    recording,
)
from ._playback_emg import load_emg

SHOULDERS = (11, 12)
EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))


def read_manifest(path):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "manifest.json"
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise TypeError("Expected a recording manifest")
    if obj.get("schema") == "mavis-camera-video-v1":
        return [(path.parent, recording(path.parent))]
    takes = obj["takes"]
    if (
        not isinstance(takes, list)
        or not takes
        or not all(isinstance(t, dict) and "name" in t for t in takes)
    ):
        raise ValueError("Expected a list of named recordings")
    return [(path.parent, take) for take in takes]


def discrepancies(baseline, filtered, threshold=0.100):
    """Return every matched shoulder sample exceeding the threshold in metres."""
    delta = np.linalg.norm(filtered[:, 11:13] - baseline[:, 11:13], axis=-1)
    return delta, [(int(i), int(j + 11)) for i, j in np.argwhere(np.isfinite(delta) & (delta > threshold))]


class Review:
    """Indexed video sources and the corresponding detector and filter traces."""

    def __init__(self, directory, take):
        self.name = str(take["name"])
        self.mode = take.get("mode", "shoulders")
        if self.mode not in ("video", "hand", "body", "face", "combined", "shoulders"):
            raise ValueError("Unknown review mode")
        self.hz = float(take["hz"])
        self.size = tuple(take["size"])
        self.threshold = float(take["threshold_px"])
        self.videos = [directory / p for p in take["videos"]]
        self.sizes = take.get("sizes", [self.size] * len(self.videos))
        self.cameras = take.get("camera_ids", list(range(len(self.videos))))
        self.clock = take.get("clock", "SDK")
        self.side = str(take.get("side", "Hand"))
        self.detector = str(take.get("detector", "Recorded"))
        self.calibrated = True
        self.smooth_ms = float(take.get("smooth_ms", 0))
        if not np.isfinite(self.smooth_ms) or self.smooth_ms < 0:
            raise ValueError("Expected a nonnegative smoothing time")
        self.scores = None
        self.reacquired = None
        c = len(self.videos)
        self.ir_regions = take.get("ir_regions")
        if self.ir_regions is not None:
            boxes = np.asarray(self.ir_regions)
            if (
                boxes.shape != (c, 4)
                or boxes.dtype.kind not in "iu"
                or (boxes[:, :2] < 0).any()
                or (boxes[:, 2:] <= boxes[:, :2]).any()
                or (boxes[:, 2:] > self.sizes).any()
            ):
                raise ValueError("Expected one valid infrared crop per camera")
        self.source_labels = take.get("source_labels", False)
        if type(self.source_labels) is not bool:
            raise ValueError("Expected a boolean source_labels flag")
        if (
            not np.isfinite(self.hz)
            or self.hz <= 0
            or not np.isfinite(self.threshold)
            or self.threshold <= 0
            or not 1 <= c <= 12
            or len(self.cameras) != c
            or len(self.sizes) != c
            or any(len(s) != 2 or min(s) <= 0 for s in self.sizes)
        ):
            raise ValueError("Invalid camera count, image size, rate or threshold")
        if self.mode == "video":
            self.index = take["index"]
            self.sdk = take["sdk"]
            self.times = take["times"]
            n = len(self.sdk)
            self.subjects = np.zeros(n, int)
            self.calibrated = take["calibration"] is not None
            if self.calibrated:
                for key, value in take["calibration"].items():
                    setattr(self, key, value.astype(float))
            else:
                self.K = self.R = np.tile(np.eye(3), (c, 1, 1))
                self.D = np.zeros((c, 14))
                self.P = np.zeros((c, 3, 4))
            self.pixels = np.full((n, c, 21, 2), np.nan)
            self.used = np.zeros((n, c, 21), bool)
            self.xyz = self.filtered = self.baseline = np.full((n, 21, 3), np.nan)
        else:
            self.index = np.load(directory / take["index"], allow_pickle=False)
            if not isinstance(self.index, np.ndarray):
                self.index.close()
                raise ValueError("Expected an NPY camera index")
            n = len(self.index)
            if (
                not n
                or self.index.shape != (n, c)
                or self.index.dtype.kind not in "iu"
                or (self.index < 0).any()
                or (self.index[1:] <= self.index[:-1]).any()
            ):
                raise ValueError("Expected a strictly increasing video index per camera")
            j = {
                "hand": 21,
                "body": 33,
                "shoulders": 33,
                "combined": 54,
                "face": int(take.get("count", 478)),
            }[self.mode]
            if self.mode == "face" and j not in (468, 478):
                raise ValueError("Expected 468 or 478 facial landmarks")
            shapes = {
                "K": (c, 3, 3),
                "D": (c, 14),
                "R": (c, 3, 3),
                "P": (c, 3, 4),
                "sdk": (n,),
                "subjects": (n,),
                "pixels": (n, c, j, 2),
                "used": (n, c, j),
                "xyz": (n, j, 3),
                "baseline": (n, j, 3),
                "filtered": (n, j, 3),
            }
            if self.mode == "shoulders":
                shapes.update(recovered=(n, 33), extra=(n, c))
            with np.load(directory / take["poses"], allow_pickle=False) as data:
                for key, shape in shapes.items():
                    value = data[key]
                    if value.shape != shape or value.dtype.kind not in "biuf":
                        raise ValueError(f"Invalid {key} array, expected {shape}")
                    if key in ("used", "recovered", "extra") and value.dtype.kind != "b":
                        raise ValueError(f"Expected a boolean {key} array")
                    setattr(self, key, value)
                if self.mode == "hand" and "reacquired" in data:
                    self.reacquired = data["reacquired"]
                    if (
                        self.reacquired.shape != (n, 21)
                        or self.reacquired.dtype.kind != "b"
                        or (self.reacquired & (~np.isfinite(self.xyz).all(2) | (self.used.sum(1) < 2))).any()
                    ):
                        raise ValueError("Invalid multiview recovery mask")
                if "handedness_score" in data:
                    self.scores = data["handedness_score"]
                    if self.scores.shape != (n, c):
                        raise ValueError("Invalid hand scores")
                self.times = data["times"] if "times" in data else (self.sdk - self.sdk[0]) / self.hz
            if (
                not np.all(self.sdk[1:] > self.sdk[:-1])
                or self.times.shape != (n,)
                or not np.isfinite(self.times).all()
                or (np.diff(self.times) <= 0).any()
            ):
                raise ValueError("Invalid SDK or playback timeline")
            self.times = self.times - self.times[0]
        self.emg = load_emg(directory, take["emg"], self.times) if take.get("emg") is not None else None
        if not all(np.isfinite(x).all() for x in (self.K, self.D, self.R, self.P)):
            raise ValueError("Expected finite calibration")
        self.t = np.linalg.solve(self.K, self.P[:, :, 3:])[:, :, 0]
        self.centers = -np.einsum("cji,cj->ci", self.R, self.t)
        self.rvec = [cv2.Rodrigues(r.astype(float))[0] for r in self.R]
        if self.scores is None:
            self.scores = np.full((n, c), np.nan)
        self.configure_mode()
        if self.reacquired is None:
            self.reacquired = np.zeros_like(self.visible)

    def configure_mode(self):
        if self.mode == "shoulders":
            self.edges = EDGES
            self.joints = list(SHOULDERS)
            self.labels = [BODY_NAMES[j] for j in self.joints]
            self.delta, self.events = discrepancies(self.baseline, self.filtered)
        elif self.mode == "video":
            self.joints = [0]
            self.labels = ["Video"]
            self.edges = self.events = ()
        else:
            if self.mode == "hand":
                self.edges = HAND_EDGES
                self.labels = list(HAND_NAMES)
                watch = TIPS
            elif self.mode == "body":
                self.edges = BODY_EDGES
                self.labels = list(BODY_NAMES)
                watch = (11, 12, 13, 14, 15, 16, 23, 24)
            elif self.mode == "combined":
                self.edges = BODY_EDGES + tuple((a + 33, b + 33) for a, b in HAND_EDGES)
                self.labels = list(BODY_NAMES) + ["Hand · " + x for x in HAND_NAMES]
                watch = (15, 16, 33, 37, 41, 45, 49, 53)
            else:
                self.edges = FACE_EDGES
                self.labels = [f"{i} · {FACE_NAMES.get(i, 'Face')}" for i in range(self.xyz.shape[1])]
                watch = (1, 33, 61, 152, 263, 291)
            self.joints = list(range(len(self.labels)))
            self.lengths, self.deviations = quality(self.xyz, self.edges)
            self.events = gap_events(self.xyz, watch, self.times)
        self.visible = np.isfinite(self.xyz).all(2)
        self.nodes = sorted({j for edge in self.edges for j in edge})
        self.coverage = self.visible.mean(axis=0) * 100

    def project(self, c, points):
        """Project through the actual lens model, excluding points behind the camera."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.full((len(p), 2), np.nan)
        ok = np.isfinite(p).all(1) & ((p @ self.R[c][2] + self.t[c, 2]) > 0)
        if ok.any():
            out[ok] = cv2.projectPoints(p[ok], self.rvec[c], self.t[c], self.K[c], self.D[c])[0][:, 0]
        return out

    def rays(self, c, pixels):
        xy = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), self.K[c], self.D[c])[:, 0]
        rays = np.column_stack((xy, np.ones(len(xy)))) @ self.R[c]
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def sensitivity(self, i, j, pixels=3.0):
        """Linearized rig displacements for a pixel perturbation, not a confidence interval."""
        p = self.xyz[i, j]
        cameras = np.flatnonzero(self.used[i, :, j])
        if len(cameras) < 2 or not np.isfinite(p).all():
            return None
        step = np.eye(3) * 0.0001
        jac = np.vstack(
            [((self.project(c, p + step) - self.project(c, p - step)) / 0.0002).T for c in cameras]
        )
        if not np.isfinite(jac).all():
            return None
        _, s, vt = np.linalg.svd(jac, full_matrices=False)
        if s[-1] < 1e-6:
            return None
        return vt.T * (pixels / s)

    def pair(self, i, j):
        return " + ".join(str(self.cameras[c]) for c in np.flatnonzero(self.used[i, :, j])) or "—"

    def retry_pair(self, k, i, j):
        """Test prior inliers with current pixels without touching the recorded solution."""
        cameras = np.flatnonzero(self.used[k, :, j])
        pixels = self.pixels[i, cameras, j]
        if len(cameras) < 2 or not np.isfinite(pixels).all():
            return None, "Missing view"
        rays = np.stack([self.rays(c, [p]) for c, p in zip(cameras, pixels)])
        xy = np.stack(
            [
                cv2.undistortPoints(p.astype(float).reshape(1, 1, 2), self.K[c], self.D[c], P=self.K[c])[0]
                for c, p in zip(cameras, pixels)
            ]
        )
        points, errors = triangulate_consensus(
            xy, np.isfinite(xy).all(2), self.P[cameras], rays, self.threshold
        )
        if not np.isfinite(points[0]).all():
            return None, "No valid fit"
        step = np.linalg.norm(points[0] - self.xyz[k, j]) * 1000
        return points[0], f"{step:.1f} mm step · {np.max(errors[np.isfinite(errors)]):.1f} px max"

    def previous_recovery(self, i, j):
        for k in range(i - 1, max(-1, i - 1 - int(self.hz)), -1):
            if self.subjects[k] != self.subjects[i] or not np.isfinite(self.xyz[k, j]).all():
                break
            if self.recovered[k, j]:
                return k
        return None
