from pathlib import Path

import pytest

from unity_hand_tracking.optitrack_cam_py import config, multi_mjpeg


class _FakeCamera:
    def __init__(self, index):
        self.index = index
        self.released = False

    def release(self):
        self.released = True


class _FakeWorker:
    def __init__(self, camera, index, exposure, mjpeg_mode):
        self.camera = camera
        self.index = index
        self.exposure = exposure
        self.started = False
        self.name = f'Fake camera {index}'

    def start(self):
        self.started = True

    def stop(self):
        self.camera.release()

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class _DelayedCameraSdk:
    def __init__(self, camera_count=3, never_ready=()):
        self._camera_count = camera_count
        self.never_ready = set(never_ready)
        self.calls = {index: 0 for index in range(camera_count)}
        self.cameras = {
            index: _FakeCamera(index) for index in range(camera_count)
        }

    def initialize_sdk(self):
        return None

    def shutdown_sdk(self):
        return None

    def camera_count(self):
        return self._camera_count

    def get_camera_by_index(self, index):
        self.calls[index] += 1
        if index in self.never_ready or self.calls[index] < 2:
            return None
        return self.cameras[index]



@pytest.fixture(autouse=True)
def close_fake_capture(monkeypatch):
    yield
    sdk = multi_mjpeg.optitrack_cam
    if isinstance(sdk, _DelayedCameraSdk):
        from mavis_track._optitrack_runtime import capture_runtime
        capture_runtime(sdk).close()


def test_optitrack_uses_core_backend_calibration_file():
    calibration = Path(config.CALIBRATION_FILE)

    from mavis_track.calibration import default_calibration_dir
    assert calibration.parent == default_calibration_dir("optitrack")
    assert calibration.name == "multi_camera_calib_latest.npz"
    # Installed packages must not depend on a developer's calibration fixture.


def test_camera_acquisition_retries_every_missing_index(monkeypatch):
    from mavis_track._auto_exposure import optitrack_exposure_profile, save_optitrack_exposures

    sdk = _DelayedCameraSdk()
    monkeypatch.setattr(multi_mjpeg, "optitrack_cam", sdk)
    monkeypatch.setattr(multi_mjpeg, "CameraWorker", _FakeWorker)
    monkeypatch.setattr(multi_mjpeg.time, "sleep", lambda _seconds: None)

    manager = multi_mjpeg.CameraManager(discovery_wait=0)
    save_optitrack_exposures(optitrack_exposure_profile(), {0: 175, 2: 320})
    workers = manager.start_all(acquisition_rounds=2, retry_delay=0)

    assert [worker.index for worker in workers] == [0, 1, 2]
    assert [worker.exposure for worker in workers] == [175, config.CAMERA_EXPOSURE, 320]
    assert manager.auto_exposure
    assert sdk.calls == {0: 2, 1: 2, 2: 2}


def test_camera_start_fails_before_workers_start_when_a_handle_is_missing(
    monkeypatch,
):
    sdk = _DelayedCameraSdk(never_ready={1})
    monkeypatch.setattr(multi_mjpeg, "optitrack_cam", sdk)
    monkeypatch.setattr(multi_mjpeg, "CameraWorker", _FakeWorker)
    monkeypatch.setattr(multi_mjpeg.time, "sleep", lambda _seconds: None)

    manager = multi_mjpeg.CameraManager(discovery_wait=0)

    with pytest.raises(RuntimeError, match=r"indices \[1\] after 2 attempts"):
        manager.start_all(acquisition_rounds=2, retry_delay=0)

    assert manager.workers == []
    assert sdk.cameras[0].released
    assert sdk.cameras[2].released



def test_partial_worker_start_releases_unstarted_handles_and_can_stop(monkeypatch):
    sdk = _DelayedCameraSdk()
    class Worker(_FakeWorker):
        def __init__(self, camera, index, exposure, mjpeg_mode):
            super().__init__(camera, index, exposure, mjpeg_mode)
            if index == 1:
                raise RuntimeError("worker startup failed")
    monkeypatch.setattr(multi_mjpeg, "optitrack_cam", sdk)
    monkeypatch.setattr(multi_mjpeg, "CameraWorker", Worker)
    manager = multi_mjpeg.CameraManager(discovery_wait=0)
    with pytest.raises(RuntimeError, match="worker startup failed"):
        manager.start_all(acquisition_rounds=2, retry_delay=0)
    assert not sdk.cameras[0].released
    assert sdk.cameras[1].released and sdk.cameras[2].released
    manager.stop_all()
    assert all(camera.released for camera in sdk.cameras.values())
    replacement = multi_mjpeg.CameraManager(discovery_wait=0)
    replacement.stop_all()
