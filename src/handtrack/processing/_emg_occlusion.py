"""Offline, bounded camera blackouts. No camera observations inside a gap enter predictors.

These estimates are for evaluation only. Neither measured tracks nor Studio's
camera-supported estimates are changed. Future anchors are required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONTEXT = 8
LAG = 5
EMBARGO_S = 2.0


@dataclass(frozen=True)
class Windows:
    left: np.ndarray
    right: np.ndarray
    at: np.ndarray
    weight: np.ndarray

    def __len__(self):
        return len(self.at)


def split_frames(times, fold, folds=5):
    """Disjoint contiguous test blocks with a temporal exclusion zone on both sides."""
    if folds < 2 or not 0 <= fold < folds or len(times) < folds:
        raise ValueError("Invalid blocked split")
    a, b = np.linspace(0, len(times), folds + 1, dtype=int)[fold : fold + 2]
    test = np.zeros(len(times), dtype=bool)
    test[a:b] = True
    train = (times < times[a] - EMBARGO_S) | (times > times[b - 1] + EMBARGO_S)
    return train, test


def windows(times, eligible, gap, *, train):
    """All flank observations and signal features must belong to the same split."""
    if gap < 1:
        raise ValueError("Hide at least one frame")
    left = np.arange(CONTEXT, len(times) - gap - 1 - CONTEXT)
    right = left + gap + 1
    excluded = np.r_[0, np.cumsum(~eligible)]
    keep = excluded[right + CONTEXT + 1] == excluded[left - CONTEXT]
    left = left[keep]
    # Dense training trajectories. Test windows never share hidden frames within a duration.
    if train:
        left = left[::4]
        steps = np.unique(np.rint(np.linspace(1, gap, min(6, gap))).astype(int))
    else:
        left = left[left % (gap + 1) == 0]
        steps = np.arange(1, gap + 1)
    at = (left[:, None] + steps).ravel()
    left = np.repeat(left, len(steps))
    right = left + gap + 1
    weight = ((times[at] - times[left]) / (times[right] - times[left]))[:, None]
    return Windows(left, right, at, weight)


def encode_emg(values, train, rank=64):
    """Fit channel normalization and the activation subspace on training frames only."""
    log = np.log1p(values.astype(float))
    center = np.median(log[train], axis=0)
    scale = np.maximum(0.1, 1.4826 * np.median(abs(log[train] - center), axis=0))
    z = np.clip((log - center) / scale, -5, 5)
    z -= z[train].mean(axis=0)
    _, basis = np.linalg.eigh(z[train].T @ z[train])
    projected = z @ basis[:, -rank:]
    # Retain more weight on coherent multi-channel activity than low-variance modes.
    return projected / np.sqrt(np.maximum(projected[train].std(axis=0), 0.1))


def activity_features(code, w):
    """Deviation from the endpoint trajectory, allowing for activation timing."""

    def residual(lag):
        start, end = code[w.left + lag], code[w.right + lag]
        return code[w.at + lag] - (start + w.weight * (end - start))

    return np.column_stack([residual(lag) for lag in (-LAG, 0, LAG)])


def geometry_features(points, w):
    """One joint in metres. Read only the two measured flanks of each blackout."""
    a, b, u = w.left, w.right, w.weight
    p, q = points[a], points[b]
    line = p + u * (q - p)
    # Displacements encode approach and departure velocity. Missing flank
    # samples fall back to the anchor, never to an observation in the gap.
    features = [q - p]
    for k in (3, CONTEXT):
        features += [p - points[a - k], points[b + k] - q]
    z = np.nan_to_num(np.stack(features, axis=-1))
    return line, np.concatenate((z, (2 * u[:, :, None] - 1) * z), axis=-1)


def ridge(x, y, regularization):
    """Standardized ridge with a fixed penalty per effective example."""
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += regularization * len(x)
    return np.linalg.solve(gram, x.T @ y)


def predict_joint(points, fit, test, emg_fit, emg_test, shifted):
    """Return linear, learned geometric, synchronized and timing-control estimates."""
    base, x = geometry_features(points, fit)
    line, z = geometry_features(points, test)
    truth = points[fit.at]
    valid = np.isfinite(base).all(1) & np.isfinite(truth).all(1)
    if valid.sum() < 100:
        return np.repeat(line[:, None, :], 4, axis=1), False
    # Fit scalar coefficients on 3D displacements. Translation and rotation of
    # the whole hand cannot change the geometric rule.
    x = x[valid]
    scale = np.maximum(np.sqrt(np.mean(x**2, axis=(0, 1))), 0.002)
    x, z = x / scale, z / scale
    # A parabolic taper enforces zero correction at either anchor.
    gain = 4 * fit.weight[valid] * (1 - fit.weight[valid])
    taper = 4 * test.weight * (1 - test.weight)
    y = truth[valid] - base[valid]
    beta = ridge((x * gain[..., None]).reshape(-1, x.shape[-1]), y.ravel(), 0.1)
    geometry = line + taper * (z @ beta)
    remainder = y - gain * (x @ beta)
    gamma = ridge(emg_fit[valid] * gain, remainder, 2.0)
    assisted = geometry + taper * (emg_test @ gamma)
    control = geometry + taper * (shifted @ gamma)
    return np.stack((line, geometry, assisted, control), axis=1), True


def predict_fold(points, times, values, fold, gaps, *, source=None):
    """Predict all joints in each test window without reading any test interior labels."""
    if source is None:
        train, test = split_frames(times, fold)
        shift = 0
    else:
        other, other_times, other_values = source
        shift = len(other)
        train = np.arange(shift + len(times)) < shift
        test = ~train
        points = np.concatenate((other, points))
        values = np.concatenate((other_values, values))
        times = np.r_[other_times, times - times[0] + other_times[-1] + 1.0]
    available = np.isfinite(values).all(1)
    train &= available
    if train.sum() < 100:
        raise ValueError("Insufficient training signal")
    code = encode_emg(values, train)
    # Shift only within this held-out block. No training rows enter the control.
    ix = np.flatnonzero(test & available)
    sham = code.copy()
    sham[ix] = np.roll(code[ix], round(3.0 / np.median(np.diff(times))), axis=0)
    for gap in gaps:
        fit = windows(times, train, gap, train=True)
        trial = windows(times, test & available, gap, train=False)
        if not len(trial):
            continue
        features = (
            activity_features(code, fit),
            activity_features(code, trial),
            activity_features(sham, trial),
        )
        estimates, fitted = zip(
            *(predict_joint(joint, fit, trial, *features) for joint in points.transpose(1, 0, 2))
        )
        local = Windows(trial.left - shift, trial.right - shift, trial.at - shift, trial.weight)
        yield gap, local, np.stack(estimates, axis=1), np.array(fitted)


def predict_blackout(points, times, values, left, right):
    """Reconstruct one offline gap between two complete, measured hand poses.

    Returns a separate array of alternatives. Callers must leave measured
    coordinates intact. Avoid extrapolating to long or unbounded gaps.
    """
    if not (CONTEXT <= left < right - 1 and right + CONTEXT < len(times)):
        raise ValueError("Missing flanks for blackout")
    if times[right] - times[left] > 1.05 or not np.isfinite(points[[left, right]]).all():
        raise ValueError("Need complete measured anchors and a short gap")
    available = np.isfinite(values).all(1)
    if not available[left - CONTEXT : right + CONTEXT + 1].all():
        raise ValueError("Missing EMG in or around blackout")
    train = available & ((times < times[left] - EMBARGO_S) | (times > times[right] + EMBARGO_S))
    fit = windows(times, train, right - left - 1, train=True)
    if len(fit) < 100:
        raise ValueError("Not enough training windows")
    code = encode_emg(values, train)
    at = np.arange(left + 1, right)
    weight = (times[at] - times[left]) / (times[right] - times[left])
    trial = Windows(np.full_like(at, left), np.full_like(at, right), at, weight[:, None])
    features = activity_features(code, fit)
    test = activity_features(code, trial)
    results = []
    for joint in points.transpose(1, 0, 2):
        estimates, fitted = predict_joint(joint, fit, trial, features, test, test)
        if not fitted:
            raise ValueError("Insufficient labels to fit the whole hand")
        results.append(estimates[:, :3])
    return np.stack(results, axis=1)
