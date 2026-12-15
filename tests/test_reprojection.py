"""Exercise camera indexing, reprojection and the read-only camera pair comparison."""

import json

import cv2
import numpy as np
import pytest

from handtrack.applications._reprojection import Review, discrepancies


def review_files(tmp_path):
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    R = np.eye(3)
    ts = [[offset, 0.0, 0.0] for offset in (0.0, -0.3, 0.3, -0.5)]
    D = np.array([-0.03, 0.001, 0.002, -0.001] + [0.0] * 10)
    xyz = np.full((4, 33, 3), np.nan)
    xyz[:, 11] = [0.2, 0.2, 2.0]
    pixels = np.full((4, 4, 33, 2), np.nan)
    for c, t in enumerate(ts):
        pixels[:, c, 11] = cv2.projectPoints(xyz[:, 11].copy(), np.zeros(3), np.array(t), K, D)[0][:, 0]
    used = np.zeros((4, 4, 33), bool)
    used[0, [1, 2], 11] = True
    used[1:, [1, 3], 11] = True
    recovered = np.zeros((4, 33), bool)
    recovered[0, 11] = True
    baseline = xyz.copy()
    baseline[0, 11] = np.nan
    baseline[1, 11, 0] += 0.15
    np.savez(
        tmp_path / "poses.npz",
        K=[K] * 4,
        R=[R] * 4,
        P=[K @ np.column_stack((R, t)) for t in ts],
        D=[D] * 4,
        sdk=np.arange(500, 504),
        subjects=np.ones(4, int),
        xyz=xyz,
        filtered=xyz,
        baseline=baseline,
        pixels=pixels,
        used=used,
        extra=np.zeros((4, 4), bool),
        recovered=recovered,
    )
    np.save(tmp_path / "index.npy", np.arange(16).reshape(4, 4))
    return {
        "name": "Test",
        "videos": ["cam.avi"] * 4,
        "poses": "poses.npz",
        "index": "index.npy",
        "hz": 50,
        "size": [640, 480],
        "threshold_px": 16,
    }


def test_distorted_rays_and_retry_preserve_recorded_pose(tmp_path):
    d = Review(tmp_path, review_files(tmp_path))
    assert d.events == [(1, 11)]
    assert d.previous_recovery(1, 11) == 0
    assert d.pair(1, 11) == "1 + 3"
    before = d.xyz.copy()
    d.xyz[1, 11, 0] += 0.1
    retry, _ = d.retry_pair(0, 1, 11)
    np.testing.assert_allclose(retry, before[1, 11], atol=1e-6)
    assert d.xyz[1, 11, 0] == pytest.approx(0.3)
    assert np.isfinite(d.sensitivity(1, 11)).all()
    for c in range(4):
        ray = d.rays(c, d.pixels[0, c, 11])[0]
        expected = before[0, 11] - d.centers[c]
        np.testing.assert_allclose(ray, expected / np.linalg.norm(expected), atol=1e-6)
        assert np.isnan(d.project(c, [[0.0, 0.0, -1.0]])).all()
    d.pixels[1, 2, 11] = np.nan
    assert d.retry_pair(0, 1, 11)[0] is None
    d.subjects[1] = 2
    assert d.previous_recovery(1, 11) is None


def test_event_threshold_skips_occlusions_and_keeps_both_sides():
    filtered = np.zeros((4, 33, 3))
    old = filtered.copy()
    old[0, 11] = np.nan
    old[1, 11, 0] = 0.1
    old[2, 11:13, 0] = 0.12
    assert discrepancies(old, filtered)[1] == [(2, 11), (2, 12)]


def test_reject_ambiguous_indices(tmp_path):
    take = review_files(tmp_path)
    np.save(tmp_path / "index.npy", np.zeros((4, 4), int))
    with pytest.raises(ValueError, match="increasing"):
        Review(tmp_path, take)


def test_review_cli_does_not_start_capture(monkeypatch):
    from handtrack.applications import _cli, _reprojection_qt

    seen = []
    monkeypatch.setattr(_reprojection_qt, "launch", lambda path, **kwargs: seen.append(path) or 0)
    assert _cli.main(["gui", "--reprojection", "rig.mavis.json"]) == 0
    assert seen == ["rig.mavis.json"]


def test_studio_switches_takes_and_keeps_frames_together(tmp_path, monkeypatch):
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from handtrack.applications._reprojection_qt import Decoder, ReprojectionWindow

    app = QApplication.instance() or QApplication([])
    take = review_files(tmp_path)
    path = tmp_path / "demo.mavis.json"
    path.write_text(json.dumps({"takes": [take, {**take, "name": "Second"}]}))
    monkeypatch.setattr(Decoder, "read", lambda self, i: [None] * 4)
    host = ReprojectionWindow(path)
    window = host.review

    def wait_for_frame(i):
        for _ in range(200):
            QTest.qWait(10)
            if window.loaded == i and window.pending is None:
                break
        assert window.i == window.loaded == i and window.images == [None] * 4

    try:
        wait_for_frame(1)
        assert window.event.count() == 1
        window.seek(3)
        window.tick()
        window.take.setCurrentIndex(1)
        wait_for_frame(1)
        assert window.data.name == "Second"
        window.seek(0)
        wait_for_frame(0)
        window.event_step(1)
        wait_for_frame(1)
    finally:
        host.close()
        app.processEvents()


@pytest.mark.parametrize("start_live", [True, False])
def test_studio_uses_one_window_and_preserves_both_modes(tmp_path, monkeypatch, start_live):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from handtrack.applications import _reprojection_qt as ui
    from unity_hand_tracking.webcam.mocap_handracker_gui import StereoHandTrackerGUI

    app = QApplication.instance() or QApplication([])
    path = tmp_path / "demo.mavis.json"
    path.write_text(json.dumps({"takes": [review_files(tmp_path)]}))
    monkeypatch.setattr(ui.Decoder, "read", lambda self, i: [None] * 4)
    monkeypatch.setattr(StereoHandTrackerGUI, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(ui, "pick_file", lambda parent: str(path))
    host = StereoHandTrackerGUI() if start_live else ui.ReprojectionWindow(path)
    host.show()
    bar = host.mode_bar
    buttons = (bar.live, bar.playback)

    def check_mode(is_live):
        app.processEvents()
        assert host.mode_bar is bar
        assert all(button.isVisible() and button.isEnabled() for button in buttons)
        assert bar.live.isChecked() == is_live
        assert bar.playback.isChecked() != is_live
        assert bar.live.geometry().right() < bar.playback.geometry().left()
        assert bar.mapTo(host, bar.rect().topLeft()).y() == 0

    try:
        check_mode(start_live)
        positions = [button.geometry().topLeft() for button in buttons]
        if start_live:
            with monkeypatch.context() as patch:
                patch.setattr(ui, "pick_file", lambda parent: "")
                bar.playback.click()
                check_mode(True)
                assert getattr(host, "_playback", None) is None
            live = host
            bar.playback.click()
            player = live._playback
        else:
            player = host
            assert player.live_window is None
            bar.live.click()
            live = player.live_window
            bar.playback.click()
        check_mode(False)
        assert [button.geometry().topLeft() for button in buttons] == positions
        assert live.window() is player.window() is host
        assert player.review.isVisible() and not live.control_panel.isVisible()
        player.review.seek(2)
        for _ in range(100):
            QTest.qWait(10)
            if player.review.loaded == 2:
                break
        assert player.review.i == 2
        player.review.diagnostics.click()
        player.review.toggle()
        bar.playback.click()
        assert player.review.playing
        bar.live.click()
        check_mode(True)
        assert [button.geometry().topLeft() for button in buttons] == positions
        assert not player.review.playing and not player.review.timer.isActive()
        assert live.control_panel.isVisible() and not player.review.isVisible()
        live.control_panel.tabs.setCurrentIndex(1)
        with monkeypatch.context() as patch:
            patch.setattr(type(live.recording), "busy", property(lambda self: True))
            patch.setattr(ui, "pick_file", lambda parent: pytest.fail("Recording was already open"))
            bar.playback.click()
            assert player.capture_status.isVisible() and "Recording" in player.capture_status.text()
            assert (
                player.review.timer.isActive()
                and player.review.i == 2
                and player.review.diagnostics.isChecked()
            )
        app.setActiveWindow(host)
        bar.playback.setFocus()
        QTest.keyClick(bar.playback, Qt.Key_Escape)
        assert host.isVisible() and live.control_panel.isVisible()
        assert live.control_panel.tabs.currentIndex() == 1
        check_mode(True)
        live.control_panel.tabs.setFocus()
        QTest.keyClick(live.control_panel.tabs, Qt.Key_Space)
        assert not player.review.playing
        bar.playback.click()
        with monkeypatch.context() as patch:
            patch.setattr(live.recording, "finish_before", lambda *args, **kwargs: True)
            assert not host.close()
            assert not player.closed and player.review.timer.isActive()
        assert host.close() and player.closed and player.review.stop_job.is_set()
    finally:
        if host.isVisible():
            host.close()
        app.processEvents()


def test_replay_cli_landmarks_share_studio(tmp_path, monkeypatch):
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from handtrack.applications import _replay
    from handtrack.applications._landmark_replay_qt import LandmarkWindow
    from unity_hand_tracking.webcam.mocap_handracker_gui import StereoHandTrackerGUI

    app = QApplication.instance() or QApplication([])
    np.savez(tmp_path / "landmarks.npz", landmarks=np.full((3, 21, 3), 0.5))
    monkeypatch.setattr(StereoHandTrackerGUI, "start_udp_broadcast", lambda self: None)

    def run():
        (host,) = [w for w in app.topLevelWidgets() if isinstance(w, LandmarkWindow) and w.isVisible()]
        try:
            for _ in range(100):
                QTest.qWait(10)
                if not host.review.timer.isActive():
                    break
            assert host.review.index == 3 and host.review.preview.pixmap() is not None
            host.review.play.click()
            assert host.review.timer.isActive()
            host.mode_bar.live.click()
            assert host.live_window.window() is host and not host.review.timer.isActive()
            host.mode_bar.playback.click()
            assert host.review.isVisible() and not host.review.timer.isActive()
        finally:
            host.close()
        return 0

    monkeypatch.setattr(app, "exec_", run)
    assert _replay.main([str(tmp_path), "--fps", "50"]) == 0


def test_failed_playback_leaves_live_widget_in_place(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget

    from handtrack.applications import _reprojection_qt as ui

    app = QApplication.instance() or QApplication([])
    host = QMainWindow()
    live = QWidget()
    host.setCentralWidget(live)
    path = tmp_path / "broken.mavis.json"
    path.write_text(json.dumps({"takes": [{"name": "missing data"}]}))
    warnings = []
    monkeypatch.setattr(ui, "pick_file", lambda parent: str(path))
    monkeypatch.setattr(ui.QMessageBox, "warning", lambda *args: warnings.append(args))
    try:
        ui.open_review(host)
        assert warnings and host.centralWidget() is live
        assert not host.findChildren(ui.StudioWindow)
    finally:
        host.close()
        app.processEvents()


def test_playback_first_passes_optitrack_options_lazily(app, tmp_path, monkeypatch):
    from handtrack.applications import _cli
    from handtrack.applications import _reprojection_qt as ui
    from unity_hand_tracking.optitrack_cam_py.mocap_handtrack_gui import (
        StereoHandTrackerGUI,
    )

    path = tmp_path / "demo.mavis.json"
    path.write_text(json.dumps({"takes": [review_files(tmp_path)]}))
    monkeypatch.setattr(StereoHandTrackerGUI, "start_udp_broadcast", lambda self: None)
    monkeypatch.setattr(ui.Decoder, "read", lambda self, i: [None] * 4)

    def inspect(path, *, live_options):
        window = ui.ReprojectionWindow(path, live_options=live_options)
        window.show()
        try:
            assert window.live_window is None
            window.mode_bar.live.click()
            live = window.live_window
            assert isinstance(live, StereoHandTrackerGUI)
            assert live.tracking_mode == "face" and live.window() is window
            assert not live.isWindow()
            assert live._wilor_options["batch_size"] == 4
            window.mode_bar.playback.click()
            assert window.review.isVisible()
        finally:
            window.close()
            app.processEvents()
        return 0

    monkeypatch.setattr(ui, "launch", inspect)
    assert (
        _cli.main(
            [
                "gui",
                "--playback",
                str(path),
                "--backend",
                "optitrack",
                "--mode",
                "face",
                "--wilor-batch-size",
                "4",
            ]
        )
        == 0
    )


def test_damaged_recordings_keep_current_review_and_history(app, tmp_path, monkeypatch):
    from handtrack.applications import _reprojection_qt as ui
    from handtrack.applications._landmark_replay_qt import LandmarkPage
    from handtrack.applications._recent_recordings import recent

    take = review_files(tmp_path)
    path = tmp_path / "demo.mavis.json"
    (tmp_path / "empty.npy").touch()
    (tmp_path / "invalid.npz").write_bytes(b"PK\x03\x04")
    bad = [dict(take, index="empty.npy"), dict(take, poses="invalid.npz")]
    path.write_text(json.dumps({"takes": [take, *bad]}))
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, "warning", lambda *args: warnings.append(args[1]))
    monkeypatch.setattr(ui.Decoder, "read", lambda self, i: [None] * 4)
    window = ui.ReprojectionWindow(path)
    window.show()
    try:
        first = window.review
        first.seek(2)
        for i, t in enumerate(bad, 1):
            broken = tmp_path / "bad.mavis.json"
            broken.write_text(json.dumps({"takes": [t]}))
            ui.open_review(window, str(broken))
            first.take.setCurrentIndex(i)
            assert first.take.currentIndex() == 0 and first.want == 2
            assert window.review is first and first.isVisible()
        assert len(warnings) == 4 and len(recent()) == 1
        landmarks = tmp_path / "landmarks.npz"
        np.savez(landmarks, landmarks=np.full((3, 21, 3), 0.5))
        monkeypatch.setattr(ui, "pick_file", lambda parent: str(landmarks))
        window.mode_bar.open_button.click()
        assert isinstance(window.review, LandmarkPage) and window.review.isVisible()
        assert not first.timer.isActive() and first.stop_job.is_set()
        assert [r["path"] for r in recent()] == [str(landmarks), str(path)]
        window.mode_bar.populate_menu()
        action = next(a for a in window.mode_bar.menu.actions() if a.toolTip() == str(path))
        action.trigger()
        assert isinstance(window.review, ui.ReprojectionPage)
        assert recent()[0]["path"] == str(path) and len(recent()) == 2
        window.mode_bar.clear_history()
        assert not recent()
    finally:
        window.close()
        app.processEvents()


def test_review_last_ignores_incomplete_capture(app, tmp_path):
    from handtrack.applications._recent_recordings import completed_capture, recent

    file = tmp_path / "manifest.json"
    payload = {"schema": "mavis-camera-video-v1", "complete": False, "frames_written": 10, "camera_ids": [0]}
    for data in (
        payload,
        dict(payload, complete=True, error="writer failed"),
        dict(payload, complete=True, frames_written=0),
    ):
        file.write_text(json.dumps(data))
        assert completed_capture(tmp_path) is None and not recent()


def test_match_camera_ids_missing_ambiguous_and_host_time():
    from handtrack.applications._playback import camera_index

    def rows(ids):
        return [{"sdk_frame_id": k, "video_frame_index": i} for i, k in enumerate(ids)]

    ids, index, times, clock = camera_index({1: rows([30, 31, 32]), 3: rows([30, 30, 32, 34])}, [1, 3], 50)
    assert ids.tolist() == [30, 31, 32, 34] and clock == "SDK"
    assert index.tolist() == [[0, -1], [1, -1], [2, 2], [-1, 3]]
    np.testing.assert_allclose(times, [0, 0.02, 0.04, 0.08])
    frames = {
        c: [{"host_received_monotonic": t} for t in row]
        for c, row in enumerate(([0, 0.009, 0.04], [0.008, 0.06]))
    }
    _, index, _, clock = camera_index(frames, [0, 1], 50)
    assert clock == "Host" and index[:, 1].tolist() == [-1, 0, -1]


def test_tracking_gaps_and_smoothing_do_not_impute_or_cross_subjects():
    from handtrack.applications._playback import gap_events, smooth

    times = np.arange(12) / 50
    points = np.zeros((12, 21, 3))
    points[1:6, 8] = np.nan
    points[6:, 8] = 1.0
    points[8:, 8] = 2.0
    points[2:6, 12] = np.nan
    points[5:, 4] = np.nan
    assert gap_events(points, [4, 8, 12], times) == [(1, 8)]
    filtered = smooth(points, times, 0.04, np.arange(12) // 8)
    assert np.isnan(filtered[1:6, 8]).all()
    assert filtered[6, 8, 0] == 1.0 and filtered[8, 8, 0] == 2.0


@pytest.mark.parametrize(
    ("mode", "count"), [("hand", 21), ("combined", 54), ("body", 33), ("face", 468), ("face", 478)]
)
def test_playback_modalities(tmp_path, mode, count):
    from threading import Event

    from handtrack.applications._offline_hands import reprocess

    take = review_files(tmp_path)
    with np.load(tmp_path / "poses.npz") as archive:
        data = dict(archive)
    for name in ("xyz", "filtered", "baseline", "used", "pixels"):
        axis = 2 if name in ("used", "pixels") else 1
        data[name] = np.take(data[name], [11] * count, axis=axis)
    data["pixels"][1, :, 8] = np.nan
    np.savez(tmp_path / "poses.npz", **data)
    d = Review(tmp_path, {**take, "mode": mode, "count": count})
    assert len(d.labels) == count
    assert d.events == []
    assert d.deviations.shape == (4, len(d.edges))
    if mode == "hand":
        progress = [0]
        result = reprocess(d, "Saved detections", "Right", 0.5, 8, 40, Event(), progress)
        assert progress == [100] and result is not d and d.threshold == 16
        assert np.isnan(result.filtered[1, 8]).all() and d.visible[1, 8]
        np.testing.assert_allclose(result.xyz[0], d.xyz[0], atol=1e-6)
        stop = Event()
        stop.set()
        with pytest.raises(InterruptedError):
            reprocess(d, "Saved detections", "Right", 0.5, 8, 40, stop, progress)


def test_ir_crop_returns_full_image_points(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    import mavis_track
    from handtrack.applications._offline_hands import _detect

    take = review_files(tmp_path)
    take.update(ir_regions=[[20, 50, 120, 250]] * 4, source_labels=True)
    review = Review(tmp_path, take)

    class Reader:
        def __init__(self, path):
            self.pos = 0

        def isOpened(self):
            return True

        def set(self, prop, frame):
            self.pos = frame
            return True

        def read(self):
            self.pos += 1
            return True, np.zeros((480, 640, 3), np.uint8)

        def get(self, prop):
            return self.pos

        def release(self):
            pass

    class Tracker:
        def __init__(self, *, confidence, mirrored):
            assert mirrored

        def process(self, image, timestamp):
            assert image.shape == (200, 100, 3)
            hand = SimpleNamespace(
                handedness="Right", raw_landmarks=np.full((21, 3), 0.5), handedness_score=0.9
            )
            return SimpleNamespace(hands=[hand])

        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Reader)
    monkeypatch.setattr(mavis_track, "HandTracker", Tracker)
    points, scores = _detect(review, "MediaPipe · IR crop", "Right", 0.5, Event(), [0])
    assert np.all(points == [70, 150]) and (scores == 0.9).all()
    with pytest.raises(ValueError, match="infrared crop"):
        Review(tmp_path, {**take, "ir_regions": [[0, 0, 1000, 200]] * 4})


def test_raw_video_entry_and_live_preview(tmp_path, monkeypatch):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from handtrack.applications import _cli, _reprojection_qt
    from handtrack.applications._display import CameraGrid, ImagePreview
    from handtrack.applications._reprojection import read_manifest

    seen = []
    monkeypatch.setattr(_reprojection_qt, "launch", lambda path, **kwargs: seen.append(path) or 0)
    assert _cli.main(["gui", "--playback", str(tmp_path)]) == 0
    assert seen == [str(tmp_path)]
    manifest = {"schema": "mavis-camera-video-v1", "nominal_video_fps": 50}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "frames.jsonl").write_text(
        json.dumps({"camera_index": 0, "video_frame_index": 0, "sdk_frame_id": 15})
    )
    (tmp_path / "camera_0.avi").touch()

    class Cap:
        def __init__(self, path):
            pass

        def isOpened(self):
            return True

        def get(self, k):
            return 100

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    raw = Review(*read_manifest(tmp_path)[0])
    assert raw.mode == "video" and not raw.calibrated and raw.sdk.tolist() == [15]
    app = QApplication.instance() or QApplication([])
    grid = CameraGrid()
    layout = grid.reset(4)
    tiles = [ImagePreview() for _ in range(4)]
    for k, tile in enumerate(tiles):
        layout.addWidget(tile, k // 2, k % 2)
    grid.show()
    app.processEvents()
    try:
        QTest.mouseDClick(tiles[2], Qt.LeftButton)
        assert layout.count() == 1 and layout.itemAt(0).widget() is tiles[2]
        grid.resize(720, 320)
        QTest.mouseDClick(tiles[2], Qt.LeftButton)
        assert [layout.itemAt(k).widget() for k in range(4)] == tiles
        assert all(tile.isVisible() for tile in tiles)
    finally:
        grid.close()
