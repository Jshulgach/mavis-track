"""Receipt-time stereo matching must stay bounded, fresh and monotonic."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mavis_track import _capture
from mavis_track._capture import FrameBuffer, StereoSnapshots


@pytest.fixture
def clock(monkeypatch):
    value = [10.]
    monkeypatch.setattr(_capture.time, "perf_counter", lambda: value[0])
    return value


def buffer():
    worker = FrameBuffer()
    worker.lock = threading.Lock()
    worker.ready = threading.Event()
    worker.latest_frame = worker.frame_timestamp = None
    worker.publish_frame(np.zeros((8, 10, 3), np.uint8))
    return worker


@pytest.mark.parametrize("fast", [0, 1])
def test_recover_nearby_frame_without_replay_or_expired_input(clock, fast):
    workers = [buffer(), buffer()]
    selector = StereoSnapshots()
    selector.get(workers)
    clock[0] += .02
    workers[fast].publish_frame(np.ones((8, 10, 3), np.uint8))
    matched = workers[fast].latest_frame
    clock[0] += .06
    workers[fast].publish_frame(np.zeros((8, 10, 3), np.uint8))
    values = selector.get(workers)
    assert values[fast][0] is matched and values[fast][1] == 10.02
    assert not matched.flags.writeable
    # A settings revision can request another batch; consumption times survive.
    assert selector.get(workers)[fast][1] == workers[fast].frame_timestamp
    clock[0] += .18
    assert selector.get(workers)[1-fast][0] is None
    selector.clear()


def test_history_is_bounded_and_released_when_source_group_changes(clock):
    workers = [buffer(), buffer()]
    selector = StereoSnapshots()
    selector.get(workers)
    for index in range(20):
        clock[0] += .001
        workers[0].publish_frame(np.full((8, 10, 3), index, np.uint8))
    assert len(workers[0]._stereo_history) == 3
    replacement = [buffer(), buffer()]
    selector.get(replacement)
    assert all(not hasattr(worker, "_stereo_history") for worker in workers)
    selector.clear()
    assert all(not hasattr(worker, "_stereo_history") for worker in replacement)
    replacement[0].publish_frame(np.zeros((8, 10, 3), np.uint8))
    assert not hasattr(replacement[0], "_stereo_history")


def test_missing_view_does_not_erase_consumed_timestamp(clock):
    workers = [buffer(), buffer()]
    selector = StereoSnapshots()
    selector.get(workers)
    clock[0] += .02
    workers[0].publish_frame(np.ones((8, 10, 3), np.uint8))
    selector.get(workers)
    with workers[0].lock:
        workers[0].latest_frame = workers[0].frame_timestamp = None
    assert selector.get(workers)[0][0] is None
    assert selector.previous[0] == 10.02
    clock[0] += .06
    workers[0].publish_frame(np.zeros((8, 10, 3), np.uint8))
    assert selector.get(workers)[0][1] == workers[0].frame_timestamp
    assert not workers[0]._stereo_history  # Reset discarded the previous geometry.
    selector.clear()


@pytest.mark.parametrize("count", [1, 3])
def test_other_group_sizes_use_regular_snapshots_and_release_history(clock, count):
    workers = [buffer(), buffer()]
    selector = StereoSnapshots()
    selector.get(workers)
    group = [buffer() for _ in range(count)]
    assert selector.get(group) == [worker.get_snapshot() for worker in group]
    assert all(not hasattr(worker, "_stereo_history") for worker in workers + group)


def test_non_buffer_workers_keep_their_snapshot_contract(clock):
    selector = StereoSnapshots()
    workers = [SimpleNamespace(get_snapshot=lambda: (None, 7.)) for _ in range(2)]
    assert selector.get(workers) == [(None, 7.), (None, 7.)]


def test_future_receipts_are_rejected(clock):
    workers = [buffer(), buffer()]
    selector = StereoSnapshots()
    clock[0] -= .01
    assert all(frame is None for frame, _ in selector.get(workers))
    selector.clear()


@pytest.mark.parametrize("exit_mode", ["stop", "disable", "uncalibrated", "failure", "revision"])
def test_inference_worker_releases_stereo_history(monkeypatch, clock, exit_mode):
    from handtrack.applications import _region_inference as inference

    workers = [buffer(), buffer()]
    manager = SimpleNamespace(workers=workers)
    tracker = SimpleNamespace(calibration_available=True)
    monkeypatch.setattr(inference, "create_mediapipe", lambda *args, **kwargs: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(inference, "mediapipe_views", lambda *args, **kwargs: ())
    monkeypatch.setattr(inference, "reconstruct_regions", lambda *args, **kwargs: ())
    fail = [False]
    processed = []

    def process(models, frame):
        if fail[0]:
            raise RuntimeError("test inference failure")
        processed.append(int(frame[0, 0, 0]))
        return {}, frame.copy(), np.zeros_like(frame)

    monkeypatch.setattr(inference.RegionInferenceWorker, "_mediapipe_view", staticmethod(process))
    worker = inference.RegionInferenceWorker(manager, tracker=tracker)
    worker.configure(enabled=True, regions=("pose",))

    def wait_for(predicate):
        deadline = time.monotonic() + 4
        while not predicate() and time.monotonic() < deadline:
            threading.Event().wait(.005)
        assert predicate(), worker.snapshot()

    worker.start()
    try:
        wait_for(lambda: worker.snapshot()[0] is not None)
        assert all(hasattr(source, "_stereo_history") for source in workers)
        if exit_mode == "revision":
            clock[0] = 10.02
            workers[0].publish_frame(np.ones((8, 10, 3), np.uint8))
            clock[0] = 10.10
            workers[0].publish_frame(np.full((8, 10, 3), 2, np.uint8))
            wait_for(lambda: worker.snapshot()[0].received_at[0] == 10.10)
            processed.clear()
            worker.configure(enabled=True, regions=("hands",))
            wait_for(lambda: worker.snapshot()[0] is not None)
            assert 1 not in processed  # Do not replay 10.02 after a revision.
            worker.request_stop()
            worker.join(4)
            assert not worker.is_alive()
        elif exit_mode == "stop":
            worker.request_stop()
            worker.join(4)
            assert not worker.is_alive()
        elif exit_mode == "disable":
            worker.configure(enabled=False, regions=("pose",))
        elif exit_mode == "uncalibrated":
            tracker.calibration_available = False
        else:
            fail[0] = True
            worker.configure(enabled=True, regions=("hands",))
            wait_for(lambda: worker.snapshot()[2] is not None)
        wait_for(lambda: all(not hasattr(source, "_stereo_history") for source in workers))
    finally:
        worker.request_stop()
        worker.join(4)
        assert not worker.is_alive()
