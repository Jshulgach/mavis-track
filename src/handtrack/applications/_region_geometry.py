"""Reconstruct dashboard landmarks from time-matched, calibrated camera views."""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np

from handtrack.processing._kalman_filter import Kalman3D
from handtrack.processing._triangulation import triangulate_consensus
from mavis_track._capture import MAX_RECEIPT_SKEW

from ._landmark_sources import BODY_BACKEND_LABELS, LandmarkObservation

TORSO = (11, 12, 23, 24)
# Conservative bounds in calibrated metres. Rows and columns follow TORSO.
_TORSO_SPAN_M = np.array([
    [0., .80, 1.05, 1.25],
    [.80, 0., 1.25, 1.05],
    [1.05, 1.25, 0., .80],
    [1.25, 1.05, .80, 0.],
])


def rtmpose_torso_inliers(points):
    """Keep compatible torso anchors when a camera pair gives a false 3D match."""
    valid = np.isfinite(points).all(axis=1)
    separation = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    conflicts = (separation > _TORSO_SPAN_M) & valid[:, None] & valid[None, :]
    if not conflicts.any():
        return valid
    # Keep anchors common to every largest compatible subset. With only two
    # contradictory anchors there is no evidence for choosing either one.
    visible = np.flatnonzero(valid)
    for count in range(len(visible) - 1, 1, -1):
        consistent = [set(indices) for indices in combinations(visible, count)
                      if not conflicts[np.ix_(indices, indices)].any()]
        if consistent:
            return np.isin(np.arange(len(points)), list(set.intersection(*consistent)))
    return np.zeros_like(valid)


class BodyPoseSmoother:
    """Filter fresh rig body points while preserving occlusions and timing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self._method = None
        self._filters = {}

    def apply(self, observations, time_constant=.10, *, method="lowpass"):
        if method not in ("lowpass", "kalman"):
            raise ValueError("Unknown body filter")
        body = next((obs for obs in observations if obs.region == "body"), None)
        if body is None or body.timestamp is None or not np.isfinite(body.timestamp):
            self.reset()
            return observations

        previous = self.previous
        dt = body.timestamp - previous.timestamp if previous is not None else None
        if (previous is None or self._method != method or body.identity != previous.identity
                or body.points.shape != previous.points.shape or not 0. < dt <= .25):
            self.reset()
            previous = None
            dt = None

        if method == "kalman":
            # Retain state only for landmarks measured in this frame.
            points = body.points.copy()
            active = {}
            for slot in np.flatnonzero(body.valid & np.isfinite(points).all(axis=1)):
                estimator = self._filters.get(slot)
                if estimator is None:
                    estimator = Kalman3D()
                points[slot] = estimator.update(points[slot], dt=dt)
                active[slot] = estimator
            self._filters = active
            filtered = replace(body, points=points)
        elif previous is not None and time_constant > 0:
            points = body.points.copy()
            shared = body.valid & previous.valid
            alpha = -np.expm1(-dt / time_constant)
            points[shared] = previous.points[shared] + alpha * (points[shared] - previous.points[shared])
            filtered = replace(body, points=points)
        else:
            filtered = body
        self._method = method
        self.previous = filtered
        return tuple(filtered if obs is body else obs for obs in observations)


def _triangulate(pixels, valid, projections, rays, threshold):
    points, _ = triangulate_consensus(pixels, valid, projections, rays, threshold)
    return points


def reconstruct_regions(observations, sources, timestamps, tracker):
    """Fuse observations of a single subject by region and landmark index."""
    if not getattr(tracker, "calibration_available", False):
        return ()
    camera_ids = tracker.camera_ids
    enabled = tracker._enabled_cameras
    indices = {source: i for i, source in enumerate(camera_ids) if enabled is None or i in enabled}
    times = {source: stamp for source, stamp in zip(sources, timestamps)
             if source in indices and stamp is not None and np.isfinite(stamp)}
    if len(times) < 2:
        return ()
    newest = max(times.values())
    groups = {}
    for observation in observations:
        backend, source, *part = observation.key
        if source in times and newest - times[source] <= MAX_RECEIPT_SKEW and "Unlabelled" not in part:
            groups.setdefault((backend, *part), {})[source] = observation

    reconstructed = []
    for (backend, *part), views in groups.items():
        shapes = {obs.points.shape for obs in views.values()}
        if len(views) < 2 or len(shapes) != 1 or not next(iter(shapes))[0]:
            continue
        pixels, valid, projections, rays = [], [], [], []
        for source, obs in views.items():
            index = indices[source]
            intrinsic = tracker.camera_matrices[index]
            mask = obs.valid & np.isfinite(obs.points).all(axis=1)
            xy = np.where(mask[:, None], obs.points, 0.)
            normalized = cv2.undistortPoints(xy.reshape(-1, 1, 2), intrinsic,
                                             tracker.dist_coeffs[index]).reshape(-1, 2)
            direction = np.column_stack((normalized, np.ones(len(normalized))))
            undistorted = direction @ intrinsic.T
            ray = direction @ tracker.R_matrices[index]
            pixels.append(undistorted[:, :2] / undistorted[:, 2:3])
            rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
            valid.append(mask & np.isfinite(normalized).all(axis=1))
            projections.append(tracker.projection_matrices[index])
        points, residuals = triangulate_consensus(
            np.asarray(pixels), np.asarray(valid), np.asarray(projections), np.asarray(rays),
            tracker.max_reprojection_error)
        if backend in BODY_BACKEND_LABELS and part == ["body"] and len(points) > max(TORSO):
            torso = np.asarray(TORSO)
            rejected = torso[~rtmpose_torso_inliers(points[torso])]
            points[rejected] = np.nan
            residuals[:, rejected] = np.inf
        accepted = np.isfinite(points).all(axis=1)
        if accepted.any():
            region = part[0]
            name = f"{part[1]} hand" if region == "hand" else region.capitalize()
            if region == "body":
                name = BODY_BACKEND_LABELS.get(backend, name)
            key = (backend, "rig", part[1] if region == "hand" else region)
            reconstructed.append(LandmarkObservation(
                key, f"Calibrated rig · {name} · 3D", region, "Calibrated camera-0 rig axes; metres",
                "m", max(times[source] for source in views), points, accepted, key,
                camera_counts=np.isfinite(residuals).sum(axis=0)))
    return tuple(reconstructed)


def recover_shoulders(reconstructed, locked, expanded, sources, stamps, tracker):
    """Fill under-observed RTMO shoulders without refitting the locked body."""
    body = next((obs for obs in reconstructed if obs.key == ("rtmo", "rig", "body")), None)
    if body is None:
        return reconstructed
    support = np.sum([np.isfinite(view.points[:2]).all(axis=1) for view in locked.values()], axis=0)
    missing = (support < 2) & ~body.valid[11:13]
    if not missing.any():
        return reconstructed

    # Keep the original timestamps and camera counts for every other joint.
    observations = []
    for slot, view in expanded.items():
        key = ("rtmo", sources[slot], "body")
        xy = view.points[:2]
        valid = missing & np.isfinite(xy).all(axis=1)
        observations.append(LandmarkObservation(
            key, "Shoulders", "body", "Image axes", "px", stamps[slot], xy, valid, key))
    times = tuple(stamp if slot in expanded else None for slot, stamp in enumerate(stamps))
    recovered = reconstruct_regions(observations, sources, times, tracker)
    if not recovered:
        return reconstructed

    shoulders, = recovered
    torso = body.points[list(TORSO)].copy()
    torso[:2][shoulders.valid] = shoulders.points[shoulders.valid]
    # A proposed shoulder must never invalidate an existing torso measurement.
    if not np.array_equal(rtmpose_torso_inliers(torso), np.isfinite(torso).all(axis=1)):
        return reconstructed
    indices = np.asarray(TORSO[:2])[shoulders.valid]
    result = replace(body, points=body.points.copy(), valid=body.valid.copy(),
                     camera_counts=body.camera_counts.copy())
    result.points[indices] = shoulders.points[shoulders.valid]
    result.valid[indices] = True
    result.camera_counts[indices] = shoulders.camera_counts[shoulders.valid]
    return tuple(result if obs is body else obs for obs in reconstructed)


def draw_calibrated_regions(canvas, view_rects, observations):
    """Draw all selected regions to the same scale and centre within each view."""
    from mavis_track import _mediapipe as mp

    if not observations:
        return
    solutions = mp.solutions
    styles = {
        "hand": (solutions.hands.HAND_CONNECTIONS, (130, 224, 120)),
        "body": (solutions.pose.POSE_CONNECTIONS, (230, 181, 102)),
        "face": (solutions.face_mesh.FACEMESH_CONTOURS, (167, 148, 252)),
    }
    projections = {
        "top": ((-1, 0, 0), (0, 0, 1)),
        "front": ((-1, 0, 0), (0, 1, 0)),
        "side": ((0, 0, 1), (0, 1, 0)),
        "iso": ((-.866, 0, -.866), (-.4, .8, .4)),
    }
    for view, (left, top, width, height) in view_rects.items():
        basis = np.asarray(projections[view])
        projected = [obs.points @ basis.T for obs in observations]
        visible = np.concatenate([points[obs.valid] for points, obs in zip(projected, observations)])
        low, high = visible.min(axis=0), visible.max(axis=0)
        scale = min((width - 32) / max(high[0] - low[0], 1e-4),
                    (height - 48) / max(high[1] - low[1], 1e-4))
        origin = np.array([left + width / 2, top + height / 2 + 8])
        for points, obs in zip(projected, observations):
            xy = np.zeros((len(points), 2), dtype=np.int32)
            xy[obs.valid] = np.rint((points[obs.valid] - (low + high) / 2) * scale + origin)
            connections, color = styles[obs.region]
            segments = [xy[[a, b]] for a, b in connections if max(a, b) < len(xy) and obs.valid[a] and obs.valid[b]]
            if segments:
                cv2.polylines(canvas, segments, False, color, 1, cv2.LINE_AA)
            for point in xy[obs.valid]:
                cv2.circle(canvas, tuple(point), 1 if obs.region == "face" else 2, color, -1, cv2.LINE_AA)
