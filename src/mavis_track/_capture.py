"""Shared camera snapshot semantics for the optional multi-camera backends."""

import time
from collections import deque

import numpy as np

MAX_RECEIPT_SKEW = 0.05


class FrameBuffer:
    """Workers publish immutable frames with host receipt timestamps.

    These clocks measure receipt time; they do not establish hardware exposure
    synchronization. A snapshot expires after 250 ms by default.
    """

    def publish_frame(self, frame):
        frame.flags.writeable = False
        with self.lock:
            self.height, self.width = frame.shape[:2]
            # Retain a bounded history only while a stereo selector is attached.
            history = getattr(self, "_stereo_history", None)
            if history is not None:
                if getattr(self, "frame_timestamp", None) is None:
                    history.clear()
                elif self.latest_frame is not None:
                    history.append((self.latest_frame, self.frame_timestamp))
            self.latest_frame = frame
            self.frame_timestamp = time.perf_counter()
            self.status = "streaming"
        self.ready.set()

    def get_frame(self, copy=True):
        with self.lock:
            frame = self.latest_frame
            if frame is not None:
                return frame.copy() if copy else frame
        return np.zeros((self.height, self.width, 3), np.uint8)

    def get_snapshot(self, max_age=0.25):
        with self.lock:
            timestamp = getattr(self, "frame_timestamp", None)
            fresh = timestamp is not None and 0 <= time.perf_counter() - timestamp <= max_age
            return (self.latest_frame if fresh else None, timestamp)


def snapshots(workers, max_skew=MAX_RECEIPT_SKEW):
    """Drop expired frames and cameras outside a receipt-time skew window."""
    return snapshot_batch(workers, max_skew=max_skew)[0]


def snapshot_batch(workers, max_skew=MAX_RECEIPT_SKEW):
    """Return matching frames and host receipt times after freshness/skew checks."""
    values = [worker.get_snapshot() for worker in workers]
    latest = max((stamp for frame, stamp in values if frame is not None), default=None)
    accepted = [(frame, stamp) if frame is not None and latest-stamp <= max_skew
                else (None, None) for frame, stamp in values]
    return [frame for frame, _ in accepted], tuple(stamp for _, stamp in accepted)


def _stereo_snapshots(workers, previous):
    """Prefer a fresh stereo pair when the latest receipts miss the skew limit.

    No camera waits for its peer. Keep the normal per-camera preview fallback
    and never feed an earlier timestamp back into either tracking model.
    """
    if len(workers) != 2 or not all(isinstance(w, FrameBuffer) for w in workers):
        return [worker.get_snapshot() for worker in workers]
    pairs = []
    histories = []
    for worker in workers:
        with worker.lock:
            if not hasattr(worker, "_stereo_history"):
                worker._stereo_history = deque(maxlen=3)
            histories.append(tuple(worker._stereo_history))
            pairs.append((worker.latest_frame, worker.frame_timestamp))
    now = time.perf_counter()
    pairs = [(frame if stamp is not None and 0 <= now - stamp <= .25 else None, stamp)
             for frame, stamp in pairs]
    if any(frame is None for frame, _ in pairs):
        return pairs
    fast = int(pairs[1][1] > pairs[0][1])
    slow_stamp = pairs[1-fast][1]
    if pairs[fast][1] - slow_stamp <= MAX_RECEIPT_SKEW:
        return pairs
    for frame, stamp in reversed(histories[fast]):
        if previous and previous[fast] is not None and stamp <= previous[fast]:
            break
        if 0 <= now - stamp <= .25 and abs(stamp - slow_stamp) <= MAX_RECEIPT_SKEW:
            pairs[fast] = frame, stamp
            break
    return pairs


class StereoSnapshots:
    """Own bounded stereo history and per-camera consumption times.

    Keep consumption times across inference settings changes, including missing
    views. Release frame references when capture selection or inference stops.
    This aligns host receipts, not hardware exposure timestamps.
    """

    def __init__(self):
        self.workers = ()
        self.previous = None

    def clear(self):
        for worker in self.workers:
            with worker.lock:
                if hasattr(worker, "_stereo_history"):
                    del worker._stereo_history
        self.workers = ()
        self.previous = None

    def get(self, workers):
        workers = tuple(workers)
        if len(workers) != 2 or not all(isinstance(worker, FrameBuffer) for worker in workers):
            self.clear()
            return [worker.get_snapshot() for worker in workers]
        if workers != self.workers:
            self.clear()
            self.workers = workers
        values = _stereo_snapshots(workers, self.previous)
        previous = self.previous or (None, None)
        self.previous = tuple(stamp if frame is not None else old
                              for (frame, stamp), old in zip(values, previous))
        return values
