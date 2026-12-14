"""Offline, camera-supported hand estimates. No writeback to measured tracks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ._playback import HAND_EDGES

# Each chain starts at the wrist. Cross-palm distances keep the knuckles together.
EDGES = (*HAND_EDGES, (5, 17))
BENDS = tuple((a, b, c) for (a, b), (j, c) in pairwise(HAND_EDGES[:20]) if b == j)
# Numerical guardrails for unsigned changes of segment direction, in degrees.
# These are not clinical ranges of motion.
MAX_BEND = np.array([100, 95, 90] + [100, 125, 90] * 4)
MIN_SAMPLES = 20
MAX_SPAN = 0.60


@dataclass(frozen=True)
class HandModel:
    lengths: np.ndarray
    limits: np.ndarray


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _angles(points):
    a, b, c = np.asarray(BENDS).T
    u = points[:, b] - points[:, a]
    v = points[:, c] - points[:, b]
    size = _norm(u) * _norm(v)
    cosine = (u * v).sum(2) / np.where(size > 1e-10, size, np.nan)
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def calibrate(points, views):
    """Use three-view medians where possible. Reject underdetermined hands."""
    a, b = np.asarray(EDGES).T
    dist = _norm(points[:, b] - points[:, a])
    support = np.minimum(views[:, a], views[:, b])
    lengths = []
    for values, count in zip(dist.T, support.T):
        valid = np.isfinite(values) & (values > 1e-4) & (count >= 2)
        best = valid & (count >= 3)
        if valid.sum() < MIN_SAMPLES:
            return None
        lengths.append(np.median(values[best if best.sum() >= 40 else valid]))
    bends = _angles(points)
    limits = []
    for values, upper in zip(bends.T, MAX_BEND):
        finite = values[np.isfinite(values)]
        if len(finite) < MIN_SAMPLES:
            return None
        cap = np.clip(np.degrees(np.percentile(finite, 97)) + 15, 45, upper)
        limits.append(np.radians(cap))
    return HandModel(np.array(lengths), np.array(limits))


def _prior(points, times):
    """Bracket each landmark independently. No extrapolation."""
    valid = np.isfinite(points).all(2)
    idx = np.arange(len(points))[:, None]
    left = np.maximum.accumulate(np.where(valid, idx, -1), axis=0)
    right = np.minimum.accumulate(np.where(valid, idx, len(points))[::-1], axis=0)[::-1]
    bounded = (left >= 0) & (right < len(points)) & ~valid
    left = np.maximum(left, 0)
    right = np.minimum(right, len(points) - 1)
    span = times[right] - times[left]
    weight = (times[:, None] - times[left]) / np.maximum(span, 1.0e-8)
    joints = np.arange(21)
    start = points[left, joints]
    end = points[right, joints]
    prior = start + weight[..., None] * (end - start)
    bounded &= (span <= MAX_SPAN + 1.0e-6) & (_norm(end - start) < 0.04 + 1.5 * span)
    near = np.minimum(times[:, None] - times[left], times[right] - times[:, None])
    return prior, bounded, near


def _targets(data, rows, prior, active, near):
    """Blend the temporal depth prior with the closest credible calibrated image ray."""
    target = prior.copy()
    support = np.full(active.shape, -1, np.int16)
    best = np.full(active.shape, np.inf)
    for c in range(len(data.videos)):
        xy = data.pixels[rows, c]
        present = np.isfinite(xy).all(2) & (xy >= 0).all(2) & (xy < data.sizes[c]).all(2)
        mask = active & present & (present.sum(1) >= 6)[:, None]
        if not mask.any():
            continue
        rays = data.rays(c, xy[mask])
        delta = prior[mask] - data.centers[c]
        depth = (delta * rays).sum(1)
        shift = rays * depth[:, None] - delta
        error = _norm(shift)
        t = near[mask]
        ok = (depth > 0) & (error < best[mask]) & (error < np.minimum(0.08, 0.018 + 0.5 * t))
        ii, jj = np.nonzero(mask)
        ix = (ii[ok], jj[ok])
        # Very short occlusions have a stronger temporal prior.
        weight = 1.0 / (1.0 + (0.009 / (0.0005 + 0.080 * t[ok])) ** 2)
        target[ix] = prior[ix] + shift[ok] * weight[:, None]
        support[ix] = c
        best[ix] = error[ok]
    return target, support


def _motion_depth(data, points, times, indices, targets, origins, prior):
    """Use locally observed directions of travel to regularize otherwise ambiguous depth."""
    # Local covariance of measured travel around each gap. Unobserved samples
    # never contribute. Ridge regularization shrinks uncertain adjustments toward zero.
    ii, jj = np.nonzero(origins >= 0)
    if not len(ii):
        return targets
    rows = indices[ii]
    step = np.median(np.diff(times))
    radius = min(len(times) - 1, 60, round(0.5 / step))
    offsets = np.arange(-radius, radius + 1)
    for start in range(0, len(ii), 2048):
        part = slice(start, start + 2048)
        stamps = rows[part]
        pos = stamps[:, None] + offsets
        valid = (pos >= 0) & (pos < len(times))
        pos = pos.clip(0, len(times) - 1)
        samples = points[pos, jj[part, None]]
        valid &= np.isfinite(samples).all(2) & (abs(times[pos] - times[stamps, None]) <= 0.50)
        sample_count = np.maximum(valid.sum(1), 1)
        samples = np.where(valid[:, :, None], samples, 0.0)
        avg = samples.sum(1) / sample_count[:, None]
        samples = np.where(valid[:, :, None], samples - avg[:, None], 0.0)
        cov = samples.transpose(0, 2, 1) @ samples / sample_count[:, None, None]
        ix = ii[part], jj[part]
        sight = targets[ix] - data.centers[origins[ix]]
        sight /= np.maximum(_norm(sight)[:, None], 1e-9)
        normal = np.linalg.solve(cov + 0.013**2 * np.eye(3), sight[:, :, None])[:, :, 0]
        change = targets[ix] - prior[ix]
        depth = -(normal * change).sum(1) / (normal * sight).sum(1)
        bound = np.minimum(0.05, _norm(change) * 1.5)
        depth = np.where(sample_count >= 8, np.clip(depth, -bound, bound), 0.0)
        targets[ix] += sight * depth[:, None]
    return targets


def _fit(model, points, targets, free):
    """Project flexible points toward length targets and out of excessive bends."""
    x = np.where(free[..., None], targets, points).astype(float)
    # Alternate forward and backward through the chains. Measured points never move.
    for step in range(10):
        if step < 7:
            x += np.where(free[..., None], 0.28 * (targets - x), 0.0)
        for k in range(len(EDGES)) if step % 2 == 0 else reversed(range(len(EDGES))):
            a, b = EDGES[k]
            vec = x[:, b] - x[:, a]
            size = _norm(vec)
            valid = np.isfinite(size) & (size > 1e-6)
            length = model.lengths[k]
            residual = size - length
            # Preserve small, in-band variations in landmark location and avoid snapping short gaps.
            residual -= np.clip(residual, -0.08 * length, 0.08 * length)
            fraction = np.where(valid, residual / np.maximum(size, 1e-6), 0.0)
            gain = 0.4 if step > 6 else 0.25
            shift = np.nan_to_num(vec) * (gain * fraction)[:, None]
            x[:, a] += shift * free[:, a, None]
            x[:, b] -= shift * free[:, b, None]
        # A bend beyond the limit needs a larger separation between the endpoints.
        for k, (a, b, c) in enumerate(BENDS):
            u = x[:, a] - x[:, b]
            v = x[:, c] - x[:, b]
            r, s = _norm(u), _norm(v)
            distance = _norm(v - u)
            minimum = np.sqrt(np.maximum(0.0, r * r + s * s + 2 * r * s * np.cos(model.limits[k])))
            bad = distance < minimum
            if not bad.any():
                continue
            direction = (v - u) / np.maximum(distance[:, None], 1.0e-8)
            shift = np.where(bad[:, None], 0.55 * (minimum - distance)[:, None] * direction, 0.0)
            x[:, a] -= shift * free[:, a, None]
            x[:, c] += shift * free[:, c, None]
            center = x[:, a] + (x[:, c] - x[:, a]) * (r / np.maximum(r + s, 1e-8))[:, None]
            x[:, b] += np.where((bad & free[:, b])[:, None], 0.3 * (center - x[:, b]), 0.0)
    return x


def _accepted(data, rows, model, solution, cameras):
    candidate = (cameras >= 0) & np.isfinite(solution).all(2)
    # Reject failed constraints instead of forcing measured anchors into the model.
    for k, (a, b) in enumerate(EDGES):
        length = model.lengths[k]
        error = np.abs(_norm(solution[:, a] - solution[:, b]) - length)
        bad = error > max(0.003, 0.18 * length)
        candidate[bad, a] = False
        candidate[bad, b] = False
    for angle, limit, (a, b, c) in zip(_angles(solution).T, model.limits, BENDS):
        invalid = angle > limit + 1.0e-6
        for j in (a, b, c):
            candidate[invalid, j] = False
    for c in range(len(data.videos)):
        xy = data.pixels[rows, c]
        mask = candidate & np.isfinite(xy).all(2)
        if not mask.any():
            continue
        err = _norm(data.project(c, solution[mask]) - xy[mask])
        candidate[mask] &= err <= np.where(cameras[mask] == c, 12.0, 24.0)
    present = data.visible[rows] | candidate
    # Require at least one complete bend around each modeled landmark.
    # A detached pair alone cannot provide an angle constraint.
    bent = np.zeros_like(candidate)
    for a, b, c in BENDS:
        whole = present[:, a] & present[:, b] & present[:, c]
        for j in (a, b, c):
            bent[:, j] |= whole
    return candidate & bent


def estimate_hand(data):
    """Return predicted positions and supporting camera indices, separately from data.xyz."""
    if data.mode != "hand" or not data.calibrated:
        raise ValueError("A calibrated hand track is required")
    out = np.full(data.xyz.shape, np.nan)
    cameras = np.full(data.visible.shape, -1, np.int16)
    breaks = np.flatnonzero(np.r_[True, (np.diff(data.subjects) != 0) | (np.diff(data.times) > 0.25), True])
    for start, stop in pairwise(breaks):
        points = data.xyz[start:stop].astype(float, copy=False)
        if (
            len(points) < MIN_SAMPLES
            or data.visible[start:stop].all()
            or not np.isfinite(data.subjects[start])
        ):
            continue
        model = calibrate(points, data.used[start:stop].sum(1))
        if model is None:
            continue
        prior, active, near = _prior(points, data.times[start:stop])
        pending = np.flatnonzero(active.any(1))
        for batch in range(0, len(pending), 1024):
            indices = pending[batch : batch + 1024]
            rows = indices + start
            targets, sources = _targets(data, rows, prior[indices], active[indices], near[indices])
            if not (sources >= 0).any():
                continue
            targets = _motion_depth(
                data, points, data.times[start:stop], indices, targets, sources, prior[indices]
            )
            solution = _fit(model, points[indices], targets, sources >= 0)
            accepted = _accepted(data, rows, model, solution, sources)
            out[rows] = np.where(accepted[..., None], solution, np.nan)
            cameras[rows] = np.where(accepted, sources, -1)
    return out, cameras
