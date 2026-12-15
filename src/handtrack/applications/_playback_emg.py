"""Register recorded EMG envelopes against elapsed camera time using paired events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EmgPlayback:
    times: np.ndarray
    values: np.ndarray
    channels: tuple[str, ...]
    scale: float
    offset: float
    residual_ms: float
    anchors: np.ndarray
    window_ms: float
    step: float

    def sample(self, seconds):
        """Latest completed envelope at the displayed frame. Leave missing intervals empty."""
        i = int(np.searchsorted(self.times, seconds + 1e-9, side="right")) - 1
        if i < 0 or seconds > self.times[-1] + 1e-9 or seconds - self.times[i] > self.step * 1.5:
            return None
        return i

    def groups(self):
        """Summarize ports by native channel prefix, without inferring anatomy."""
        ports = {}
        for j, channel in enumerate(self.channels):
            prefix, sep, suffix = channel.rpartition("-")
            if sep and prefix and suffix.isdigit():
                ports.setdefault(prefix, []).append(j)
        return {key: columns for key, columns in ports.items() if len(columns) > 1}


def load_emg(directory, spec, frame_times):
    if not isinstance(spec, dict) or not isinstance(spec.get("file"), str):
        raise TypeError("Expected an EMG sidecar file and paired anchors")
    anchors = np.asarray(spec["anchors_s"], dtype=float)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 2
        or len(anchors) < 2
        or not np.isfinite(anchors).all()
        or (np.diff(anchors, axis=0) <= 0).any()
    ):
        raise ValueError("Expected increasing [EMG, camera] anchor pairs in seconds")
    x, y = anchors.T
    centered = x - x.mean()
    scale = float(centered @ (y - y.mean()) / (centered @ centered))
    offset = float(y.mean() - scale * x.mean())
    residual_ms = 1000 * float(np.sqrt(np.mean((x * scale + offset - y) ** 2)))
    window = float(spec["window_ms"])
    if not np.isfinite([scale, offset, residual_ms, window]).all() or scale <= 0 or window <= 0:
        raise ValueError("Invalid EMG clock fit or RMS window")
    with np.load(directory / spec["file"], allow_pickle=False) as z:
        times, values, names = z["time_s"], z["rms_uv"], z["channels"]
    if (
        times.ndim != 1
        or times.dtype.kind not in "iuf"
        or len(times) < 2
        or names.ndim != 1
        or names.dtype.kind != "U"
        or not len(names)
        or not all(name.strip() for name in names)
        or len(set(names)) != len(names)
        or values.shape != (len(times), len(names))
        or values.dtype.kind not in "iuf"
        or np.isinf(values).any()
        or (values < 0).any()
    ):
        raise ValueError("Invalid EMG times, channel names or RMS matrix")
    registered = times.astype(float) * scale + offset
    dt = np.diff(registered)
    if not np.isfinite(registered).all() or (dt <= 0).any():
        raise ValueError("EMG timestamps must increase strictly")
    if registered[0] > frame_times[-1] or registered[-1] < frame_times[0]:
        raise ValueError("EMG and video do not overlap")
    return EmgPlayback(
        registered,
        values,
        tuple(names.tolist()),
        scale,
        offset,
        residual_ms,
        anchors,
        window,
        float(np.median(dt)),
    )
