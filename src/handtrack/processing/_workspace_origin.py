"""Estimate and store a ChArUco workspace frame in calibrated rig coordinates."""

import json
import os
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class WorkspaceOrigin:
    origin: np.ndarray
    axes: np.ndarray  # Columns are workspace axes expressed in rig coordinates.

    def transform(self, points):
        return (points - self.origin) @ self.axes


def estimate_workspace(board, observations, calibration):
    """Fit one metric board pose to the visible corners in all observing cameras."""
    intrinsics, distortion, rotations, translations = calibration
    views = []
    candidates = []
    for camera, corners, ids in observations:
        if ids is None or len(ids) < 6:
            continue
        points = np.asarray(board.getChessboardCorners()[ids.ravel()], dtype=float)
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            continue
        pixels = np.asarray(corners, dtype=float).reshape(-1, 2)
        K, dist = intrinsics[camera], distortion[camera]
        R, t = rotations[camera], np.asarray(translations[camera]).reshape(3)
        views.append((points, pixels, K, dist, R, t))
        _, rvecs, tvecs, *_ = cv2.solvePnPGeneric(
            points, pixels, K, dist, flags=cv2.SOLVEPNP_IPPE)
        for rvec, tvec in zip(rvecs, tvecs):
            rotation = R.T @ cv2.Rodrigues(rvec)[0]
            translation = R.T @ (tvec.ravel() - t)
            candidate = np.r_[cv2.Rodrigues(rotation)[0].ravel(), translation]
            if np.isfinite(candidate).all():
                candidates.append(candidate)
    if len(views) < 2:
        raise ValueError("Show at least six spread-out ChArUco corners to two calibrated cameras.")

    def project(pose):
        rotation = cv2.Rodrigues(pose[:3])[0]
        for points, pixels, K, dist, R, t in views:
            camera_points = points @ (R @ rotation).T + R @ pose[3:] + t
            projected, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), K, dist)
            yield projected.reshape(-1, 2) - pixels, camera_points[:, 2]

    def residual(pose):
        return np.concatenate([error.ravel() for error, _ in project(pose)])

    candidates = [pose for pose in candidates if all(np.all(depth > 0) for _, depth in project(pose))]
    if not candidates:
        raise ValueError("Could not find a board pose in front of the cameras.")
    start = min(candidates, key=lambda pose: np.linalg.norm(residual(pose)))
    fit = least_squares(residual, start, loss="soft_l1", max_nfev=60)
    for error, depth in project(fit.x):
        rms = np.sqrt(np.mean(np.sum(error**2, axis=1)))
        if not fit.success or not np.isfinite(rms) or rms > 2.0 or np.any(depth <= 0):
            raise ValueError("Board views disagree. Hold the board still and check calibration.")

    rotation = cv2.Rodrigues(fit.x[:3])[0]
    origin = rotation @ board.getChessboardCorners()[0] + fit.x[3:]
    # With the printed face up, positive Z points toward the observing cameras.
    camera_centers = np.array([-R.T @ t for _, _, _, _, R, t in views])
    sides = (camera_centers - origin) @ rotation[:, 2]
    if np.all(sides < 0):
        rotation[:, 1:] *= -1
    elif not np.all(sides > 0):
        raise ValueError("The cameras must see the same side of the board.")
    return WorkspaceOrigin(origin, rotation)


def load_workspace(path, fingerprint):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["calibration_sha256"] != fingerprint:
        return None
    origin = np.asarray(data["origin_in_rig_m"], dtype=float)
    axes = np.asarray(data["workspace_axes_in_rig"], dtype=float)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or axes.shape != (3, 3)
            or not np.allclose(axes.T @ axes, np.eye(3)) or not np.isclose(np.linalg.det(axes), 1)):
        raise ValueError("Invalid saved workspace transform.")
    return WorkspaceOrigin(origin, axes)


def save_workspace(path, fingerprint, workspace):
    data = {"schema_version": 1, "calibration_sha256": fingerprint,
            "origin_in_rig_m": workspace.origin.tolist(),
            "workspace_axes_in_rig": workspace.axes.tolist()}
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temporary as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
        os.replace(temporary.name, path)
    finally:
        if os.path.exists(temporary.name):
            os.unlink(temporary.name)
