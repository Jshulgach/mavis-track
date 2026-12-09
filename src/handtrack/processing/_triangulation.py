"""Robust multi-camera 3D landmark triangulation."""

from itertools import combinations

import cv2
import numpy as np


def triangulate_consensus(pixels, valid, projections, rays, threshold):
    """Choose the most consistent camera pair, then fit all of its inliers."""
    count, joints = valid.shape
    best_count = np.zeros(joints, dtype=int)
    best_error = np.full(joints, np.inf)
    best_inliers = np.zeros_like(valid)
    min_ray_angle = np.cos(np.deg2rad(2.))

    def residuals(points):
        camera_points = np.einsum("cij,nj->cni", projections[:, :, :3], points)
        camera_points += projections[:, None, :, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            reprojection = camera_points[:, :, :2] / camera_points[:, :, 2:3]
        error = np.linalg.norm(reprojection - pixels, axis=-1)
        return np.where(valid & (camera_points[:, :, 2] > 0) & np.isfinite(error), error, np.inf)

    for a, b in combinations(range(count), 2):
        eligible = valid[a] & valid[b] & (np.abs(np.sum(rays[a] * rays[b], axis=1)) < min_ray_angle)
        if not eligible.any():
            continue
        homogeneous = cv2.triangulatePoints(projections[a], projections[b],
                                            pixels[a, eligible].T, pixels[b, eligible].T).T
        points = np.full((joints, 3), np.nan)
        good = np.abs(homogeneous[:, 3]) > 1e-12
        points[np.flatnonzero(eligible)[good]] = homogeneous[good, :3] / homogeneous[good, 3:4]
        errors = residuals(points)
        inliers = errors <= threshold
        n = inliers.sum(axis=0)
        mean = np.where(inliers, errors, 0.).sum(axis=0) / np.maximum(n, 1)
        better = eligible & inliers[a] & inliers[b] & (
            (n > best_count) | ((n == best_count) & (mean < best_error)))
        best_inliers[:, better] = inliers[:, better]
        best_count[better], best_error[better] = n[better], mean[better]

    accepted = best_count >= 2
    output = np.full((joints, 3), np.nan)
    if not accepted.any():
        return output, np.full(valid.shape, np.inf)
    # DLT in batch. Rejected rows contribute zero to the fit.
    rows = (pixels[:, :, :, None] * projections[:, None, 2:3, :]
            - projections[:, None, :2, :])
    rows = np.where(best_inliers[:, :, None, None], rows, 0.)
    systems = rows.transpose(1, 0, 2, 3)[accepted].reshape(-1, 2 * count, 4)
    vectors = np.linalg.svd(systems, full_matrices=False)[2][:, -1, :]
    good = np.abs(vectors[:, 3]) > 1e-12
    output[np.flatnonzero(accepted)[good]] = vectors[good, :3] / vectors[good, 3:4]
    errors = residuals(output)
    rejected = np.any(best_inliers & (errors > threshold), axis=0)
    output[rejected] = np.nan
    best_inliers[:, rejected] = False
    return output, np.where(best_inliers, errors, np.inf)
