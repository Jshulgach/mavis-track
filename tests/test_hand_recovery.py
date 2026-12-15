"""Camera retries may fill gaps but must never replace captured hand measurements."""

from __future__ import annotations

import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from handtrack.applications._hand_recovery import (
    _candidate,
    merge_views,
    recover,
    search_centers,
    short_bridges,
)
from handtrack.applications._reprojection import Review


def make_hand(path):
    n = 40
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    r = np.eye(3)
    translations = ([0.0, 0.0, 0.0], [-0.30, 0.0, 0.0], [0.22, 0.0, 0.0])
    xyz = np.zeros((n, 21, 3))
    xyz[:, :, 2] = 1.0
    for finger in range(5):
        start = 1 + 4 * finger
        xyz[:, start : start + 4, 0] = (finger - 2) * 0.022
        xyz[:, start : start + 4, 1] = [0.065, 0.103, 0.126, 0.144]
    xyz[:, :, 0] += np.arange(n)[:, None] * 0.001
    p = np.stack([k @ np.column_stack([r, t]) for t in translations])
    pixels = np.stack([((xyz + t) @ k.T)[:, :, :2] for t in translations], axis=1)
    fresh = np.full_like(pixels, np.nan)
    fresh[15:18, 1] = pixels[15:18, 1]
    pixels[15:18, 1:] = np.nan
    xyz[15:18] = np.nan
    used = np.isfinite(pixels[:, :, :, 0])
    used[15:18] = False
    np.savez(
        path / "hand.npz",
        K=[k] * 3,
        D=np.zeros((3, 14)),
        R=[r] * 3,
        P=p,
        sdk=np.arange(n),
        subjects=np.ones(n, int),
        xyz=xyz,
        filtered=xyz,
        baseline=xyz,
        pixels=pixels,
        used=used,
    )
    np.save(path / "index.npy", np.tile(np.arange(n)[:, None], (1, 3)))
    take = {
        "name": "Hand",
        "mode": "hand",
        "side": "Right hand",
        "poses": "hand.npz",
        "index": "index.npy",
        "hz": 50,
        "threshold_px": 8,
        "size": [640, 480],
        "videos": ["test.avi"] * 3,
    }
    (path / "hand.mavis.json").write_text(json.dumps({"takes": [take]}))
    return Review(path, take), fresh


def test_recovery_only_adds_consistent_two_view_points(tmp_path):
    d, fresh = make_hand(tmp_path)
    scores = np.full((40, 3), 0.9)
    result = merge_views(d, fresh, scores)
    assert result.visible.all()
    assert result.reacquired.sum() == 63
    assert np.all(result.used[15:18].sum(1) == 2)
    assert np.isnan(d.xyz[15:18]).all()
    np.testing.assert_array_equal(result.xyz[d.visible], d.xyz[d.visible])
    np.testing.assert_allclose(result.xyz[16, 8], [0.016 - 0.022, 0.144, 1.0], atol=1e-6)
    # An incorrect depth can still have zero reprojection error along the epipolar line.
    fresh[15:18, 1, 8, 0] += 36
    bad = merge_views(d, fresh, scores)
    assert not bad.visible[15:18, 8].any()
    assert bad.visible[15:18, 12].all()
    fresh[15:18, 1] = np.nan
    assert not merge_views(d, fresh, scores).reacquired.any()
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        recover(d, 0.35, stop, [0])


def test_extra_camera_conflict_is_not_counted_as_recovery(tmp_path):
    d, fresh = make_hand(tmp_path)
    # Two perfectly agreeing cameras are insufficient here. A third sees a
    # conflicting fingertip more than three residual limits away.
    fresh[15:18, 2] = d.pixels[15:18, 0] + [110, 0]
    fresh[15:18, 2, 8, 1] += 40.0
    result = merge_views(d, fresh, np.ones((40, 3)))
    assert not result.visible[15:18, 8].any()
    assert result.reacquired[15:18, 12].all()
    assert not result.used[15:18, :, 8].any()


def test_search_windows_and_interpolation_respect_boundaries(tmp_path):
    d, _ = make_hand(tmp_path)
    assert np.isfinite(search_centers(d)[16]).all()
    np.testing.assert_allclose(short_bridges(d)[16, 8], [-0.006, 0.144, 1.0])
    assert np.isnan(short_bridges(d)[d.visible]).all()
    d.subjects[16] = 3
    assert np.isnan(short_bridges(d)).all()
    assert np.isnan(search_centers(d)[16]).all()
    d.subjects[:] = 1
    d.xyz[18, :, 0] += 0.15
    assert np.isnan(short_bridges(d)).all()
    d.xyz[18, :, 0] -= 0.15
    d.times[16:] += 3.0
    assert np.isnan(short_bridges(d)).all()
    assert np.isfinite(search_centers(d)[16]).all()  # still has a future anchor
    d.visible[16:] = False
    assert np.isnan(search_centers(d)[16:]).all()


def test_quarter_turn_coordinates_and_side():
    class Detector:
        calls = 0

        def process(self, image):
            self.calls += 1
            point = SimpleNamespace(x=0.4, y=0.6)
            label = SimpleNamespace(score=0.95, label="Right" if self.calls == 3 else "Left")
            return SimpleNamespace(
                multi_hand_landmarks=[SimpleNamespace(landmark=[point] * 21)],
                multi_handedness=[SimpleNamespace(classification=[label])],
            )

    result = _candidate(Detector(), np.zeros((100, 100, 3), np.uint8), "Right", None)
    np.testing.assert_allclose(result[0][0], [39, 40])


def test_bridge_display_is_optional_and_excluded_from_coverage(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication

    from handtrack.applications._reprojection_qt import Decoder, ReprojectionWindow

    app = QApplication.instance() or QApplication([])
    make_hand(tmp_path)
    monkeypatch.setattr(Decoder, "read", lambda self, i: [None] * 3)
    host = ReprojectionWindow(tmp_path / "hand.mavis.json")
    w = host.review
    try:
        w.i = 16
        w.diagnostics.click()
        assert not w.bridge.isChecked() and np.isnan(w.display_pose()).all()
        w.bridge.click()
        assert w.estimated().all() and np.isfinite(w.display_pose()).all()
        assert "Interpolated" in w.metrics.text() and w.data.coverage[8] == 92.5
        assert np.isnan(w.data.filtered[16]).all()
        w.bridge.click()
        assert not w.estimated().any()
    finally:
        host.close()
        app.processEvents()


def test_adaptive_fit_reduces_short_gap_noise_without_losing_support(tmp_path):
    from handtrack.applications._constrained_hand import _motion_gain, estimate_hand

    data, _ = make_hand(tmp_path)
    data.pixels[15:18, 0, :, 0] += 4  # Coherent jitter in the only remaining view.
    raw = data.xyz.copy()
    fixed, before = estimate_hand(data, adaptive=False)
    adaptive, after = estimate_hand(data)
    np.testing.assert_array_equal(data.xyz, raw)
    np.testing.assert_array_equal(before, after)
    assert (after[16] == 0).all()
    reference = (raw[14] + raw[18]) / 2
    assert np.linalg.norm(adaptive[16] - reference) < np.linalg.norm(fixed[16] - reference)
    assert 0 < _motion_gain(0.08, 0.02) < _motion_gain(0.08, 0.18) < 1
    assert _motion_gain(0.4, 0.0) == _motion_gain(0.08, 0.5) == 1


def test_emg_follows_displayed_frame_and_detaches_on_take_switch(app, tmp_path, monkeypatch):
    from handtrack.applications._reprojection_qt import Decoder, ReprojectionWindow

    make_hand(tmp_path)
    path = tmp_path / "hand.mavis.json"
    take = json.loads(path.read_text())["takes"][0]
    spec = {"file": "emg.npz", "anchors_s": [[0, 0.1], [0.4, 0.5]], "window_ms": 100}
    path.write_text(json.dumps({"takes": [dict(take, emg=spec), take]}))
    np.savez(
        tmp_path / "emg.npz",
        time_s=np.arange(5) / 10,
        rms_uv=np.column_stack((np.arange(5), np.arange(5) + 2)),
        channels=["A-000", "A-001"],
    )
    monkeypatch.setattr(Decoder, "read", lambda self, i: [None] * 3)
    host = ReprojectionWindow(path)
    w = host.review
    try:
        host.show()
        app.processEvents()
        assert w.emg.isVisible() and "No EMG" in w.emg.value.text()
        w.i, w.want = 15, 25
        w.update_info()
        assert "3.0 µV" in w.emg.value.text()
        w.emg.channel.setCurrentIndex(w.emg.channel.findText("A-000"))
        assert "2.0 µV" in w.emg.value.text()
        w.emg.scale.setCurrentIndex(2)
        assert w.emg.trace.fixed_limit == 250
        assert "2.0 µV" in w.emg.value.text()
        w.emg.toggle.click()
        assert w.emg.trace.isHidden()
        w.take.setCurrentIndex(1)
        assert w.emg.isHidden() and w.emg.trace.data is None
        w.take.setCurrentIndex(0)
        assert w.emg.trace.data is w.data.emg
    finally:
        host.close()
        app.processEvents()


def test_hand_model_uses_camera_without_relabeling_measurements(tmp_path):
    from handtrack.applications._constrained_hand import estimate_hand

    d, _ = make_hand(tmp_path)
    original = d.xyz.copy()
    prior, source = estimate_hand(d)
    assert (source[15:18] == 0).all()
    assert np.isnan(prior[d.visible]).all()
    np.testing.assert_allclose(prior[16, 8], [-0.006, 0.144, 1.0], atol=1.0e-9)
    d.pixels[16, 0, :, 0] += 6
    shifted, _ = estimate_hand(d)
    assert shifted[16, 8, 0] > prior[16, 8, 0]
    np.testing.assert_array_equal(d.xyz, original)
    assert not d.visible[16].any() and not d.used[16].any()
    assert d.coverage[8] == 92.5


def test_hand_model_rejects_unsupported_estimates(tmp_path):
    from handtrack.applications._constrained_hand import estimate_hand

    d, _ = make_hand(tmp_path)
    d.pixels[15] = np.nan
    d.pixels[16, 2] = d.pixels[16, 0] + [110, 80]
    d.pixels[17, 0, :, 0] += 180
    estimates, cameras = estimate_hand(d)
    assert np.isnan(estimates).all() and (cameras == -1).all()
    for scenario in ("subject", "clock", "uncalibrated", "insufficient"):
        d, _ = make_hand(tmp_path)
        if scenario == "subject":
            d.subjects[16] = 2
        elif scenario == "clock":
            d.times[16:] += 1.0
        elif scenario == "uncalibrated":
            d.calibrated = False
            with pytest.raises(ValueError, match="calibrated"):
                estimate_hand(d)
            continue
        else:
            d.used[10:] = False
        assert np.isnan(estimate_hand(d)[0]).all()


def test_individual_lengths_and_bend_limits(tmp_path):
    from handtrack.applications._constrained_hand import (
        BENDS,
        EDGES,
        _accepted,
        _angles,
        _fit,
        calibrate,
    )

    d, _ = make_hand(tmp_path)
    d.xyz[:, 12, 1] += 0.008
    model = calibrate(d.xyz, d.used.sum(1))
    assert model is not None
    assert model.lengths[7] == pytest.approx(0.018)
    assert model.lengths[11] == pytest.approx(0.026)
    assert len(model.limits) == 15
    assert np.all(model.limits > 0)
    # Fold the index tip back through its parent, with the correct length.
    folded = d.xyz[[14]].copy()
    folded[0, 8, 1] -= 0.036
    cameras = np.full((1, 21), -1, int)
    cameras[0, 8] = 0
    d.pixels[14, 0, 8] = d.project(0, folded[0, 8])[0]
    d.pixels[14, 1:, 8] = np.nan
    assert not _accepted(d, np.array([14]), model, folded, cameras)[0, 8]
    # Move a free tip too far. Fit toward the calibrated length without moving the anchors.
    target = d.xyz[[14]].copy()
    target[0, 8, 1] += 0.015
    pose = _fit(model, d.xyz[[14]], target, cameras >= 0)
    np.testing.assert_array_equal(pose[0, :8], d.xyz[14, :8])
    assert pose[0, 8, 1] < target[0, 8, 1]
    assert np.all(_angles(pose) <= model.limits + 1e-6)
    assert EDGES[7] == (7, 8) and BENDS[5] == (6, 7, 8)


def test_compact_recording_toolbar_keeps_modes_and_controls_separate(app, tmp_path, monkeypatch):
    from PyQt5.QtCore import QPoint

    from handtrack.applications._reprojection_qt import Decoder, ReprojectionWindow

    make_hand(tmp_path)
    monkeypatch.setattr(Decoder, "read", lambda self, i: [None] * 3)
    host = ReprojectionWindow(tmp_path / "hand.mavis.json")
    host.show()
    page = host.review
    bar = host.mode_bar
    try:
        page.model.click()
        page.diagnostics.click()
        host.status_timer.stop()
        host.capture_status.setText("● Recording")
        host.capture_status.show()
        for width in (1280, 800, 980, 1400):
            host.resize(width, 600)
            app.processEvents()
            rects = []
            for widget in (
                bar.live,
                bar.playback,
                bar.open_button,
                host.capture_status,
                page.take,
                page.diagnostics,
                page.model,
                page.model_next,
            ):
                assert widget.isVisible()
                rect = widget.rect()
                rect.moveTopLeft(widget.mapTo(host, QPoint(0, 0)))
                assert host.rect().contains(rect)
                assert all(not rect.intersects(other) for other in rects)
                rects.append(rect)
            if width == 800:
                assert page.tools.parentWidget() is page
    finally:
        host.close()
        app.processEvents()


def test_model_playback_toggle_and_next_estimate(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication

    from handtrack.applications._reprojection_qt import Decoder, ReprojectionWindow

    app = QApplication.instance() or QApplication([])
    make_hand(tmp_path)
    monkeypatch.setattr(Decoder, "read", lambda self, i: [None] * 3)
    host = ReprojectionWindow(tmp_path / "hand.mavis.json")
    w = host.review
    try:
        w.diagnostics.click()
        w.bridge.click()
        w.next_estimate()
        assert w.want == 16 and w.model.isChecked() and not w.bridge.isChecked()
        w.i = 16
        w.update_info()
        assert w.estimated().all() and np.isfinite(w.display_pose()).all()
        assert "Modeled" in w.metrics.text() and "Model input" in w.cam_status[0]
        assert w.modeled_count == 3 and w.data.coverage[8] == 92.5
        assert np.isnan(w.data.xyz[16]).all()
        w.model.click()
        assert not w.estimated().any() and np.isnan(w.display_pose()).all()
        w.model.click()
        w.bridge.click()
        assert not w.model.isChecked()
    finally:
        host.close()
        app.processEvents()
