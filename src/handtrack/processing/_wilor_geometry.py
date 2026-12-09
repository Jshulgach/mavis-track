"""Calibrated WiLoR joint triangulation and similarity placement of a MANO mesh."""
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ._triangulation import triangulate_consensus


@dataclass(frozen=True)
class CalibratedWiLoRHand:
    handedness: str
    joints: np.ndarray  # mesh's skeleton, placed in camera-0 world meters
    vertices: np.ndarray  # same fitted similarity transform as joints
    triangulated_joints: np.ndarray  # independent measurements; NaN where rejected
    cameras: tuple
    source_camera: int
    joint_reprojection_rms_px: float
    mesh_fit_rms_mm: float
    mesh_scale: float
    joint_errors_px: np.ndarray
    joint_camera_counts: np.ndarray


def _owned(array):
    result = np.array(array, dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result


def _similarity(source, target):
    centered = source - source.mean(axis=0)
    destination = target - target.mean(axis=0)
    u, singular, vt = np.linalg.svd(centered.T @ destination)
    if singular[1] < 1e-12:
        raise ValueError('Hand points are collinear')
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    scale = np.sum(singular * np.diag(correction)) / np.sum(centered ** 2)
    if not np.isfinite(scale) or not .25 <= scale <= 4.:
        raise ValueError('Mesh scale is inconsistent with triangulation')
    translation = target.mean(axis=0) - scale * source.mean(axis=0) @ rotation.T
    return scale, rotation, translation


class WiLoRLandmarkSmoother:
    """Apply the hand landmark filters once per batch and refit the mesh."""

    def __init__(self, landmark_factory):
        self.landmark_factory = landmark_factory
        self.filters = {}
        self.timestamp = None

    def update(self, hands, timestamp):
        if self.timestamp is not None and timestamp <= self.timestamp:
            self.filters.clear()
        self.timestamp = timestamp
        active = {}
        filtered = []
        for hand in hands:
            observed = hand.triangulated_joints
            filters = self.filters.get(hand.handedness)
            if filters is None:
                filters = [self.landmark_factory() for _ in observed]
            active[hand.handedness] = filters
            valid = np.isfinite(observed).all(axis=1)
            smoothed = np.array([
                smoother.update(point if valid[index] else None,
                                reprojection_error=hand.joint_errors_px[index],
                                num_cameras=hand.joint_camera_counts[index])
                for index, (smoother, point) in enumerate(zip(filters, observed))
            ])
            try:
                scale, rotation, _ = _similarity(hand.joints[valid], smoothed[valid])
            except (ValueError, np.linalg.LinAlgError):
                filtered.append(hand)
                continue
            translation = smoothed[0] - scale * hand.joints[0] @ rotation.T
            joints = scale * hand.joints @ rotation.T + translation
            vertices = scale * hand.vertices @ rotation.T + translation
            joints[valid] = smoothed[valid]
            filtered.append(replace(hand, joints=_owned(joints), vertices=_owned(vertices)))
        self.filters = active
        return tuple(filtered)


def reconstruct_wilor(results, received_at, calibration, *, enabled=None,
                       max_reprojection_px=8., max_receipt_skew=.05):
    """Associate unique same-handed views; never use monocular camera translation.

    Per-view track IDs are unrelated. Multiple same-handed detections make that
    handedness ambiguous and suppress it. Accepted joints need pair consensus,
    positive depth, nonparallel rays and pixel reprojection agreement.
    """
    matrices, distortions, rotations, translations = calibration[:4]
    valid_views = [c for c, result in enumerate(results)
                   if result is not None and received_at[c] is not None
                   and (enabled is None or c in enabled)]
    if len(valid_views) < 2:
        return ()
    latest = max(received_at[c] for c in valid_views)
    valid_views = [c for c in valid_views if latest-received_at[c] <= max_receipt_skew]
    projections = [k @ np.hstack((r, t.reshape(3, 1))) for k, r, t in
                   zip(matrices, rotations, translations)]
    reconstructed = []
    for label in ('Left', 'Right'):
        hands = {}
        ambiguous = False
        for camera in valid_views:
            candidates = [h for h in results[camera].hands if h.handedness == label]
            if len(candidates) > 1:
                ambiguous = True
                break
            if candidates:
                hand = candidates[0]
                if (hand.image_landmarks.shape == (21, 2)
                        and np.isfinite(hand.image_landmarks).all()):
                    hands[camera] = hand
        if ambiguous or len(hands) < 2:
            continue
        cameras = list(hands)
        pixels, rays = [], []
        for c in cameras:
            xy = cv2.undistortPoints(
                hands[c].image_landmarks.astype(np.float64).reshape(-1, 1, 2),
                matrices[c], distortions[c]).reshape(21, 2)
            directions = np.column_stack((xy, np.ones(len(xy))))
            homogeneous = directions @ matrices[c].T
            pixels.append(homogeneous[:, :2] / homogeneous[:, 2:3])
            world_rays = directions @ rotations[c]
            rays.append(world_rays / np.linalg.norm(world_rays, axis=1, keepdims=True))
        pixels = np.asarray(pixels)
        measured, errors = triangulate_consensus(
            pixels, np.isfinite(pixels).all(axis=2), np.asarray(projections)[cameras],
            np.asarray(rays), max_reprojection_px)
        inliers = np.isfinite(errors)
        contributing = {camera for camera, used in zip(cameras, inliers.any(axis=1)) if used}
        counts = inliers.sum(axis=0)
        mean_errors = np.where(inliers, errors, 0.).sum(axis=0) / np.maximum(counts, 1)
        accepted = np.isfinite(measured).all(axis=1)
        if accepted.sum() < 12 or not accepted[[0, 5, 9, 17]].all():
            continue
        fits = []
        for camera, hand in hands.items():
            if (camera not in contributing or hand.joints.shape != (21, 3)
                    or hand.vertices.shape != (778, 3)
                    or not np.isfinite(hand.joints).all() or not np.isfinite(hand.vertices).all()):
                continue
            try:
                scale, rotation, translation = _similarity(hand.joints[accepted], measured[accepted])
            except (ValueError, np.linalg.LinAlgError):
                continue
            # Place the mesh wrist at the triangulated wrist, not WiLoR's
            # focal-length-dependent monocular camera translation.
            translation = measured[0] - scale * hand.joints[0] @ rotation.T
            joints = scale * hand.joints @ rotation.T + translation
            fit_rms = float(np.sqrt(np.mean(np.sum((joints[accepted]-measured[accepted])**2, axis=1))))
            if fit_rms > .03:
                continue
            vertices = scale * hand.vertices @ rotation.T + translation
            fits.append((fit_rms, camera, scale, joints, vertices))
        if not fits:
            continue
        fit, camera, scale, joints, vertices = min(fits, key=lambda item: item[0])
        reconstructed.append(CalibratedWiLoRHand(
            label, _owned(joints), _owned(vertices), _owned(measured), tuple(sorted(contributing)),
            camera, float(np.sqrt(np.mean(np.square(errors[inliers])))), fit*1000., float(scale),
            _owned(mean_errors), _owned(counts)))
    return tuple(reconstructed)
