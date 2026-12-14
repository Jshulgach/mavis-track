"""Short, identity-bound left shoulder estimates for calibrated MyoArm retargeting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_LEFT_SHOULDER, _RIGHT_SHOULDER, _RIGHT_ELBOW, _RIGHT_WRIST, _LEFT_HIP, _RIGHT_HIP = (11, 12, 14, 16, 23, 24)
_MAX_AGE_SECONDS = .12
_PELVIS_ROTATION_WEIGHT = 0.


@dataclass(frozen=True)
class _TorsoReference:
    stamp: float
    pelvis: np.ndarray
    right_shoulder: np.ndarray
    basis: np.ndarray
    hip_width: float
    torso_height: float
    shoulder_delta: np.ndarray


def _pelvis_frame(left_hip, right_hip, right_shoulder):
    hips = right_hip - left_hip
    width = np.linalg.norm(hips)
    if not .10 <= width <= .65:
        return None
    center = (left_hip + right_hip) * .5
    right = hips / width
    rise = right_shoulder - center
    orthogonal = rise - (rise @ right) * right
    height = np.linalg.norm(orthogonal)
    if not .18 <= height <= .85:
        return None
    up = orthogonal / height
    return center, np.column_stack((right, up, np.cross(right, up))), width, height


class LeftShoulderFallback:
    """Estimate a missing shoulder from the current rig and a recent observed torso."""

    def __init__(self, *, max_age: float = _MAX_AGE_SECONDS, pelvis_weight: float = _PELVIS_ROTATION_WEIGHT):
        self.max_age = max_age
        self.pelvis_weight = pelvis_weight
        self.reset()

    def reset(self):
        self.subject = None
        self.reference = None

    def update(self, subject, stamp: float | None, points: np.ndarray | None):
        """Return an optional estimated 3D point, separate from the observations."""
        if subject is None or stamp is None or not np.isfinite(stamp) or points is None:
            self.reset()
            return None
        if subject != self.subject:
            self.reset()
            self.subject = subject
        left, right, elbow, wrist, left_hip, right_hip = points[
            [_LEFT_SHOULDER, _RIGHT_SHOULDER, _RIGHT_ELBOW, _RIGHT_WRIST, _LEFT_HIP, _RIGHT_HIP]
        ]
        frame = _pelvis_frame(left_hip, right_hip, right)
        if frame is None:
            self.reference = None
            return None
        pelvis, basis, hip_width, torso_height = frame
        if np.isfinite(left).all():
            delta = left - right
            span = np.linalg.norm(delta)
            if .18 <= span <= .70 and delta @ basis[:, 0] < -.45 * span:
                self.reference = _TorsoReference(stamp, pelvis, right.copy(), basis, hip_width, torso_height, delta)
            else:
                self.reference = None
            return None
        anchor = self.reference
        if anchor is None:
            return None
        age = stamp - anchor.stamp
        if not 0 < age <= self.max_age + 1e-9:
            self.reference = None
            return None
        upper, lower = np.linalg.norm(elbow - right), np.linalg.norm(wrist - elbow)
        if (not .07 <= upper <= .66 or not .07 <= lower <= .64
                or abs(hip_width - anchor.hip_width) > .06
                or abs(torso_height - anchor.torso_height) > .10
                or np.linalg.norm(pelvis - anchor.pelvis) > .16
                or np.linalg.norm(right - anchor.right_shoulder) > .20
                or np.trace(anchor.basis.T @ basis) < 1 + 2 * np.cos(np.deg2rad(23))):
            return None
        delta = anchor.shoulder_delta
        if self.pelvis_weight:
            moved = basis @ (anchor.basis.T @ delta)
            delta = delta + self.pelvis_weight * (moved - delta)
        left_estimate = right + delta
        return tuple(float(axis) for axis in left_estimate)
