"""USB webcam settings must use real readbacks, preserve native ownership and geometry."""
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mavis_track import _webcam_settings as settings
from unity_hand_tracking.webcam import multi_webcam


class Capture:
    def __init__(self):
        self.values = {prop: 0. for prop in [*settings.CONTROLS.values(), *settings.MODE_PROPERTIES.values()]}
        self.values.update({cv2.CAP_PROP_FRAME_WIDTH: 64., cv2.CAP_PROP_FRAME_HEIGHT: 48.,
                            cv2.CAP_PROP_FPS: 30., cv2.CAP_PROP_EXPOSURE: -6.,
                            cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
                            cv2.CAP_PROP_AUTOFOCUS: 2.})
        self.calls = []
        self.reject = set()
        self.coerce_width = False
        self.explode_height = False
        self.released = False

    def isOpened(self):
        return not self.released

    def getBackendName(self):
        return "DSHOW"

    def get(self, prop):
        self.calls.append(("get", threading.get_ident(), prop))
        return self.values.get(prop, -1.)

    def set(self, prop, value):
        self.calls.append(("set", threading.get_ident(), prop))
        if prop in self.reject:
            return False
        if self.explode_height and prop == cv2.CAP_PROP_FRAME_HEIGHT and value != 48:
            raise cv2.error("Driver mode failure")
        self.values[prop] = 64 if prop == cv2.CAP_PROP_FRAME_WIDTH and self.coerce_width else value
        return True

    def read(self):
        self.calls.append(("read", threading.get_ident(), 0))
        time.sleep(.005)
        return True, np.zeros((int(self.values[cv2.CAP_PROP_FRAME_HEIGHT]),
                               int(self.values[cv2.CAP_PROP_FRAME_WIDTH]), 3), np.uint8)

    def release(self):
        self.calls.append(("release", threading.get_ident(), 0))
        self.released = True


def wait_for(predicate, seconds=3):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Camera worker did not reach expected state")


def test_negative_exposure_and_native_manual_focus_readback():
    cap = Capture()
    accepted, errors, actual = settings.apply_settings(
        cap, {"exposure": -7, "focus": 10})
    assert not errors
    assert accepted["exposure"] == -7
    assert accepted["auto_exposure"] is False
    assert actual["exposure"] == -7


def test_missing_directshow_auto_getter_uses_native_flags():
    cap = Capture()
    cap.reject = set()
    original = cap.get
    cap.get = lambda prop: -1 if prop == cv2.CAP_PROP_AUTO_EXPOSURE else original(prop)
    accepted, errors, _ = settings.apply_settings(
        cap, {"exposure": -8}, verify_auto=lambda name: 0.)
    assert not errors and accepted["exposure"] == -8
    accepted, errors, actual = settings.apply_settings(cap, {"exposure": -9})
    assert not errors and accepted["exposure"] == -9
    assert actual["_unverified_controls"] == {"auto_exposure": False}
    assert actual["auto_exposure"] is None
    cap.reject.add(cv2.CAP_PROP_AUTO_EXPOSURE)
    accepted, errors, _ = settings.apply_settings(cap, {"exposure": -10})
    assert "auto_exposure" in errors and "exposure" not in accepted
    assert cap.values[cv2.CAP_PROP_EXPOSURE] == -9


def test_directshow_native_focus_flags_and_unknown_fps():
    cap = Capture()
    cap.values[cv2.CAP_PROP_AUTOFOCUS] = 2
    cap.values[cv2.CAP_PROP_AUTO_EXPOSURE] = -1
    cap.values[cv2.CAP_PROP_FPS] = 0
    actual = settings.read_settings(cap)
    assert actual["autofocus"] == 0
    assert actual["auto_exposure"] is None and actual["fps"] is None
    cap.values[cv2.CAP_PROP_AUTOFOCUS] = 3
    assert settings.read_settings(cap)["autofocus"] == 1


@pytest.mark.parametrize("failure", ["reject", "coerce", "exception"])
def test_bad_mode_restores_previous_size(failure):
    cap = Capture()
    if failure == "reject":
        cap.reject.add(cv2.CAP_PROP_FRAME_WIDTH)
    elif failure == "coerce":
        cap.coerce_width = True
    else:
        cap.explode_height = True
    accepted, errors, actual = settings.apply_settings(cap, {"width": 128, "height": 96})
    assert "mode" in errors and not accepted
    assert (actual["width"], actual["height"]) == (64, 48)


def test_unknown_fps_does_not_prevent_a_confirmed_resolution():
    cap = Capture()
    original = cap.get
    cap.get = lambda prop: 0. if prop == cv2.CAP_PROP_FPS else original(prop)
    accepted, errors, actual = settings.apply_settings(cap, {"width": 128, "height": 96, "fps": 30})
    assert accepted == {"width": 128, "height": 96}
    assert "fps" in errors and actual["fps"] is None
    assert (actual["width"], actual["height"]) == (128, 96)


def test_directshow_reapplies_format_if_fps_change_resets_it():
    cap = Capture()
    original = cap.set

    def set_property(prop, value):
        if prop == cv2.CAP_PROP_FPS:
            cap.values[cv2.CAP_PROP_FOURCC] = cv2.VideoWriter_fourcc(*"YUY2")
        return original(prop, value)

    cap.set = set_property
    accepted, errors, actual = settings.apply_settings(cap, {"fourcc": "MJPG", "fps": 15})
    assert accepted == {"fourcc": "MJPG", "fps": 15}
    assert not errors and actual["fourcc"] == "MJPG"


def test_profile_roundtrip_and_validation(tmp_path):
    path = tmp_path / "settings.json"
    settings.save_profile([2, 0, 1], {"2": {"exposure": -7}, "0": {"autofocus": False, "focus": 11}},
                          "dshow", path, identities={"2": "physical-usb-device"})
    profile = settings.load_profile(path)
    assert profile["indices"] == [2, 0, 1]
    assert profile["cameras"]["2"]["auto_exposure"] is False
    assert profile["identities"]["2"] == "physical-usb-device"
    before = path.read_bytes()
    with pytest.raises(ValueError):
        settings.save_profile([0, 0], {}, path=path)
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        settings.validate_settings({"exposure": float("nan")})
    with pytest.raises(ValueError):
        settings.validate_settings({"width": 640})
    with pytest.raises(ValueError):
        settings.validate_settings({"exposure": -6, "auto_exposure": True})


def test_worker_owns_native_writes_and_expires_old_frames(monkeypatch):
    cap = Capture()
    monkeypatch.setattr(multi_webcam, "_open_camera", lambda *args: cap)
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [])
    worker = multi_webcam.CameraWorker(0)
    worker.start()
    try:
        assert worker.ready.wait(2)
        assert worker.get_snapshot()[0] is not None
        previous_revision = worker.settings_snapshot()["revision"]
        worker.set_exposure(-8)
        wait_for(lambda: worker.settings_snapshot()["revision"] == previous_revision + 1
                 and not worker.settings_snapshot()["pending"])
        state = worker.settings_snapshot()
        assert state["confirmed"]["exposure"] == -8
        assert not state["errors"]
        state["confirmed"]["exposure"] = 100
        assert worker.settings_snapshot()["confirmed"]["exposure"] == -8
        worker.geometry_locked = True
        with pytest.raises(ValueError, match="geometry"):
            worker.request_settings({"width": 128, "height": 96})
        assert all(tid != threading.get_ident() for kind, tid, _ in cap.calls)
    finally:
        worker.stop()
        worker.join(3)
    assert not worker.is_alive() and cap.released


def test_native_camera_limits_reject_out_of_range_without_writing(monkeypatch):
    cap = Capture()
    info = {"index": 0, "name": "USB camera", "device_path": "usb-path",
            "controls": {"exposure": {"minimum": -10, "maximum": -4, "step": 1,
                                     "manual": True, "auto": True}, "focus": {"unsupported": True}}}
    monkeypatch.setattr(multi_webcam, "_open_camera", lambda *args: cap)
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [info])
    worker = multi_webcam.CameraWorker(0)
    worker.start()
    try:
        assert worker.ready.wait(2)
        startup_calls = list(cap.calls)
        with pytest.raises(ValueError, match="steps"):
            worker.set_exposure(10)
        with pytest.raises(ValueError, match="not supported"):
            worker.request_settings({"focus": 5})
        assert cap.calls == startup_calls
    finally:
        worker.stop()
        worker.join(3)


def test_profile_tracks_device_paths_after_index_reordering(monkeypatch, tmp_path):
    path = tmp_path / "profile.json"
    settings.save_profile([0, 1], {"0": {"exposure": -5}, "1": {"exposure": -9}},
                          "dshow", path, identities={"0": "camera-A", "1": "camera-B"})
    devices = [{"index": 1, "device_path": "camera-A"}, {"index": 0, "device_path": "camera-B"}]
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: devices)
    monkeypatch.setattr(multi_webcam, "_open_camera", lambda *args: Capture())
    manager = multi_webcam.CameraManager(profile=path)
    assert manager.camera_indices == [1, 0]
    assert manager.profile["cameras"]["1"]["exposure"] == -5
    assert manager.profile["cameras"]["0"]["exposure"] == -9


@pytest.mark.parametrize("backend", ["webcam", "optitrack_cam_py"])
def test_real_capture_entrypoints_use_shared_workflow(monkeypatch, backend):
    import importlib

    from handtrack.applications import _calibration_capture
    module = importlib.import_module(f"unity_hand_tracking.{backend}.calibration")
    calls = []
    monkeypatch.setattr(_calibration_capture, "run_capture", lambda actual: calls.append(actual))
    module._capture_main()
    assert calls == [module]


def test_native_fallback_recovers_a_driver_requiring_explicit_flags():
    cap = Capture()
    cap.reject.add(cv2.CAP_PROP_EXPOSURE)
    original = cap.get
    cap.get = lambda prop: -1 if prop == cv2.CAP_PROP_AUTO_EXPOSURE else original(prop)
    calls = []
    def native(request):
        calls.append(request)
        cap.values[cv2.CAP_PROP_EXPOSURE] = request["exposure"]
        return {"exposure": {"set_ok": True, "current_auto": False}}
    accepted, errors, actual = settings.apply_settings(cap, {"exposure": -7}, native=native)
    assert calls == [{"exposure": -7, "auto_exposure": False}]
    assert not errors and accepted == {"auto_exposure": False, "exposure": -7}
    assert actual["exposure"] == -7 and actual["auto_exposure"] == 0
    assert actual["_unverified_controls"] == {}

def test_reconfigure_keeps_existing_capture_threads_and_opens_only_added_source(monkeypatch, tmp_path):
    opened = {}
    def open_camera(source, *args):
        cap = Capture()
        opened.setdefault(source, []).append(cap)
        return cap
    monkeypatch.setattr(multi_webcam, "_open_camera", open_camera)
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [])
    manager = multi_webcam.CameraManager([0, 1, 2], backend="dshow", profile=tmp_path / "missing.json")
    manager.start_all()
    original = {worker.cam_index: worker for worker in manager.workers}
    try:
        before = original[0].frame_timestamp
        manager.reconfigure([0, 2])
        assert manager.workers == [original[0], original[2]]
        assert not original[1].is_alive()
        assert len(opened[0]) == len(opened[1]) == len(opened[2]) == 2
        wait_for(lambda: original[0].frame_timestamp > before)
        frames = manager.get_frames_by_source()
        assert set(frames) == {0, 2} and all(frame is not None for frame in frames.values())
        manager.reconfigure([2, 0, 1])
        assert manager.workers[:2] == [original[2], original[0]]
        assert manager.workers[2] is not original[1]
        assert len(opened[0]) == len(opened[2]) == 2
        assert len(opened[1]) == 3  # Reopening this source does not probe the other cameras.
        assert manager.camera_indices == [2, 0, 1]
        manager.lock_geometry()
        with pytest.raises(ValueError, match="Stop tracking"):
            manager.reconfigure([0])
    finally:
        manager.stop_all()
    assert all(not worker.is_alive() for worker in original.values())


def test_reconfigure_failed_new_camera_keeps_healthy_streams(monkeypatch, tmp_path):
    monkeypatch.setattr(multi_webcam, "_open_camera", lambda *args: Capture())
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [])
    manager = multi_webcam.CameraManager([0, 1], backend="dshow", profile=tmp_path / "missing.json")
    manager.start_all()
    original = list(manager.workers)
    worker_class = multi_webcam.CameraWorker
    def create(source, **kwargs):
        worker = worker_class(source, **kwargs)
        if source == 2:
            worker._capture = lambda: (_ for _ in ()).throw(RuntimeError("Camera unplugged"))
        return worker
    monkeypatch.setattr(multi_webcam, "CameraWorker", create)
    try:
        with pytest.raises(RuntimeError, match="unplugged"):
            manager.reconfigure([0, 1, 2])
        assert manager.workers == original and manager.camera_indices == [0, 1]
        assert all(worker.is_alive() for worker in original)
        assert set(manager.get_frames_by_source()) == {0, 1}
    finally:
        manager.stop_all()


def test_stalled_feed_restart_preserves_the_other_camera_and_live_mode(monkeypatch, tmp_path):
    opened = {}
    paused = threading.Event()
    in_read = threading.Event()
    unpause = threading.Event()
    wait_in_driver = threading.Event()

    class StallingCapture(Capture):
        def read(self):
            if paused.is_set():
                in_read.set()
                unpause.wait(5)
                return False, None
            return super().read()

    def open_camera(source, backend, *, mode=None):
        captures = opened.setdefault(source, [])
        cap = StallingCapture() if source == 4 and len(captures) == 1 else Capture()
        captures.append(cap)
        if mode:
            assert mode["fourcc"] == "MJPG"
        return cap

    monkeypatch.setattr(multi_webcam, "_open_camera", open_camera)
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [])
    manager = multi_webcam.CameraManager([4, 1], backend="dshow", profile=tmp_path / "missing.json")
    manager.start_all()
    target, healthy = manager.workers
    try:
        target.request_settings({"width": 80, "height": 60, "fps": 15, "fourcc": "MJPG"})
        wait_for(lambda: target.settings_snapshot()["measured_fps"] > 0
                 and target.get_resolution() == (80, 60))
        manager.lock_geometry()
        paused.set()
        assert in_read.wait(3)
        wait_for(lambda: manager.camera_issues() == {4: "stalled"})
        assert target.settings_snapshot()["measured_fps"] == 0
        assert manager.get_frames_by_source()[4] is None
        assert manager.get_frames_by_source()[1] is not None
        before = healthy.frame_timestamp

        original_join = target.join
        monkeypatch.setattr(target, "join", lambda timeout: wait_in_driver.set())
        with pytest.raises(RuntimeError, match="driver is still stopping"):
            manager.restart_camera(4)
        assert wait_in_driver.is_set() and len(opened[4]) == 2
        assert manager.workers == [target, healthy] and manager.camera_issues() == {4: "failed"}
        monkeypatch.setattr(target, "join", original_join)
        unpause.set()

        manager.restart_camera(4)
        replacement = manager.workers[0]
        assert replacement is not target and manager.workers[1] is healthy
        assert not target.is_alive() and opened[4][1].released
        assert len(opened[1]) == 2 and healthy.frame_timestamp > before
        assert manager.camera_indices == [4, 1] and manager.num_cameras == 2
        assert replacement.geometry_locked and replacement.get_resolution() == (80, 60)
        assert replacement.settings_snapshot()["actual"]["fourcc"] == "MJPG"
        assert replacement.settings_snapshot()["actual"]["fps"] == 15
        assert not manager.camera_issues()
    finally:
        unpause.set()
        manager.stop_all()


def test_restart_refuses_a_changed_calibrated_camera_mode(monkeypatch, tmp_path):
    opened = []

    def open_camera(source, backend, *, mode=None):
        cap = Capture()
        if mode:
            cap.values[cv2.CAP_PROP_FOURCC] = cv2.VideoWriter_fourcc(*"YUY2")
            cap.reject.add(cv2.CAP_PROP_FOURCC)
        opened.append(cap)
        return cap

    monkeypatch.setattr(multi_webcam, "_open_camera", open_camera)
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [])
    manager = multi_webcam.CameraManager([0], backend="dshow", profile=tmp_path / "missing.json")
    manager.start_all()
    manager.lock_geometry()
    try:
        old = manager.workers[0]
        manager.recorder = object()
        try:
            with pytest.raises(RuntimeError, match="Stop recording"):
                manager.restart_camera(0)
            assert old.is_alive()
        finally:
            manager.recorder = None
        with pytest.raises(RuntimeError, match="different video or lens settings"):
            manager.restart_camera(0)
        assert opened[-1].released and manager.workers == [old]
        assert manager.get_frames_by_source() == {0: None}
        assert manager.camera_issues() == {0: "failed"}
    finally:
        manager.stop_all()


def test_auto_uses_one_backend_and_first_frame_failure_keeps_other_sources_live(monkeypatch, tmp_path):
    devices = [{"index": i, "name": f"Webcam {i}", "device_path": f"usb-{i}"} for i in range(4)]
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: devices)
    monkeypatch.setattr(multi_webcam, "os", SimpleNamespace(name="nt"))
    opened = {}
    def open_camera(source, backend):
        assert backend == "dshow"
        if source == 2 and source in opened:
            raise RuntimeError("USB stream unavailable")
        camera = Capture()
        opened[source] = camera
        return camera
    monkeypatch.setattr(multi_webcam, "_open_camera", open_camera)
    manager = multi_webcam.CameraManager(profile=tmp_path / "missing.json")
    try:
        assert manager.backend == "dshow"
        assert manager.camera_indices == [0, 1, 2, 3]
        manager.start_all()
        assert manager.camera_indices == [0, 1, 3]
        assert manager.num_cameras == 3
        assert "Webcam 2" in manager.startup_notice()
        assert "USB stream unavailable" in manager.startup_notice()
        assert set(manager.get_frames_by_source()) == {0, 1, 3}
        assert all(w.is_alive() for w in manager.workers)
        assert manager.get_settings_snapshot()[-1]["device_path"] == "usb-3"
    finally:
        manager.stop_all()


@pytest.mark.parametrize("initial_start", [True, False])
def test_setup_retries_failed_camera_at_lower_bandwidth(monkeypatch, tmp_path, initial_start):
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: [])
    opened = {}

    def open_camera(source, backend, *, mode=None):
        assert backend == "dshow"
        if source == 2 and mode is None:
            raise RuntimeError("Not enough USB bandwidth")
        capture = Capture()
        opened.setdefault(source, []).append(capture)
        if source == 2:
            assert mode == {"width": 640, "height": 480, "fps": 15, "fourcc": "MJPG"}
            assert all(not opened[i][-1].released for i in (0, 1, 3))
        return capture

    monkeypatch.setattr(multi_webcam, "_open_camera", open_camera)
    path = tmp_path / "missing.json"
    sources = [0, 1, 2, 3]
    manager = multi_webcam.CameraManager(sources if initial_start else [0, 1, 3], backend="dshow", profile=path)
    try:
        manager.start_all(retry_bandwidth=initial_start)
        if not initial_start:
            manager.reconfigure(sources, retry_bandwidth=True)
        assert manager.camera_indices == sources
        assert manager.bandwidth_retry_notice and not manager.startup_notice()
        assert len(opened[2]) == 1
        assert all(len(opened[i]) == 2 for i in (0, 1, 3))
        assert all(w.settings_snapshot()["actual"]["fps"] == 15 for w in manager.workers)
        assert all(frame is not None for frame in manager.get_frames_by_source().values())
        assert not path.exists()
    finally:
        manager.stop_all()


def test_stale_setup_index_cannot_open_a_different_device(monkeypatch, tmp_path):
    devices = [{"index": 0, "name": "Other webcam", "device_path": "usb-B"}]
    monkeypatch.setattr(multi_webcam, "enumerate_devices", lambda **kwargs: devices)
    def unexpected_open(*args):
        pytest.fail("Opening this index would capture the wrong physical camera")
    monkeypatch.setattr(multi_webcam, "_open_camera", unexpected_open)
    manager = multi_webcam.CameraManager([0], backend="dshow", profile=tmp_path / "missing.json",
                                        expected_paths={0: "usb-A"})
    assert manager.camera_indices == []
    assert "Device order changed" in manager.startup_notice()
