"""The public multi-camera compatibility API must not serialize native reads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

from handtrack import MultiCameraTracker


def test_parallel_capture_preserves_indices_after_overlapping_reads():
    barrier = Barrier(2)
    tracker = MultiCameraTracker.__new__(MultiCameraTracker)
    tracker.camera_ids = [2, 5]
    tracker.num_cameras = 2
    tracker.enable_parallel = True
    tracker.capture_times = []

    def read(idx):
        barrier.wait(timeout=1)
        return idx, tracker.camera_ids[idx]

    tracker._capture_single_camera = read
    with ThreadPoolExecutor(2) as tracker.executor:
        assert tracker.capture_frames() == tracker.camera_ids
        assert len(tracker.capture_times) == 1


def test_late_read_does_not_overlap_or_populate_the_next_batch():
    tracker = MultiCameraTracker.__new__(MultiCameraTracker)
    tracker.camera_ids = [2, 5]
    tracker.num_cameras = 2
    tracker.enable_parallel = True
    tracker.capture_times = []
    gate = Event()
    calls = [0, 0]

    def read(idx):
        calls[idx] += 1
        if idx == 0:
            gate.wait(timeout=2)
        return idx, calls[idx]

    tracker._capture_single_camera = read
    with ThreadPoolExecutor(2) as tracker.executor:
        try:
            assert tracker.capture_frames() == [None, 1]
            assert tracker.capture_frames() == [None, 2]
            assert calls == [1, 2]
        finally:
            gate.set()
        tracker._pending_jobs["capture"][0].result(timeout=1)
        assert tracker.capture_frames() == [2, 3]
