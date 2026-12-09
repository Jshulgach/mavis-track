import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from handtrack.processing._workspace_origin import estimate_workspace, load_workspace, save_workspace


def test_recovers_metric_pose_from_different_visible_corners(tmp_path):
    board = cv2.aruco.CharucoBoard(
        (7, 5), .04, .03, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250))
    K = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    dist = np.array([.01, -.004, .001, .002, 0.])
    rotations = [np.eye(3), cv2.Rodrigues(np.array([0., .13, 0.]))[0]]
    translations = [np.zeros(3), np.array([-.27, .04, .01])]
    board_rvec = np.array([.17, -.24, .09])
    board_rotation = cv2.Rodrigues(board_rvec)[0]
    board_translation = np.array([-.1, -.07, 1.2])
    observations = []
    for camera, ids in enumerate((np.arange(1, 15), np.arange(12, 24))):
        camera_points = ((board.getChessboardCorners()[ids] @ board_rotation.T + board_translation)
                         @ rotations[camera].T + translations[camera])
        pixels, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), K, dist)
        observations.append((camera, pixels, ids[:, None]))
    calibration = ([K, K], [dist, dist], rotations, translations)

    with pytest.raises(ValueError, match="two calibrated cameras"):
        estimate_workspace(board, observations[:1], calibration)
    workspace = estimate_workspace(board, observations, calibration)
    origin = board.getChessboardCorners()[0] @ board_rotation.T + board_translation
    np.testing.assert_allclose(workspace.origin, origin, atol=1e-6)
    np.testing.assert_allclose(workspace.axes, board_rotation * [1., -1., -1.], atol=1e-6)
    np.testing.assert_allclose(workspace.transform(origin), np.zeros(3), atol=1e-6)
    assert np.linalg.det(workspace.axes) == pytest.approx(1.)

    path = tmp_path / "calibration.workspace.json"
    save_workspace(path, "original-calibration", workspace)
    assert load_workspace(path, "replacement-calibration") is None
    restored = load_workspace(path, "original-calibration")
    np.testing.assert_allclose(restored.axes, workspace.axes)
    np.testing.assert_allclose(restored.origin, workspace.origin)


def test_metric_view_displays_workspace_coordinates_and_preserves_landmark_mask(app):
    from handtrack.applications._metric_view import MetricScene
    from handtrack.processing._workspace_origin import WorkspaceOrigin

    scene = MetricScene()
    origin = np.array([0., 0., 1.])
    scene.set_workspace(WorkspaceOrigin(origin, np.diag([1., -1., -1.])))
    landmarks = np.array([origin, [0., 0., 0.], [.1, -.1, .9]])
    original = landmarks.copy()
    scene.set_scene([landmarks])
    points, visible, *_ = scene._objects[0]
    np.testing.assert_array_equal(visible, [True, False, True])
    np.testing.assert_allclose(points[visible], [[0., 0., 0.], [.1, .1, .1]])
    np.testing.assert_array_equal(landmarks, original)

    scene.set_scene([], regions=[SimpleNamespace(points=landmarks, valid=[True, False, True],
                                                  region="hand")])
    np.testing.assert_allclose(scene._objects[0][0][visible], points[visible])
    assert not scene.grab().isNull()


def test_capture_button_detects_the_board_and_restores_saved_workspace(app, tmp_path):
    from PyQt5.QtWidgets import QCheckBox, QDialog, QLabel, QWidget

    from handtrack.applications._metric_view import ReconstructionPanel
    from handtrack.applications._workspace_origin_qt import WorkspaceOriginControls

    board = cv2.aruco.CharucoBoard(
        (7, 5), .04, .03, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250))
    image = board.generateImage((700, 500))
    K = np.array([[1200., 0., 400.], [0., 1200., 300.], [0., 0., 1.]])
    dist = np.zeros(5)
    board_position = np.array([.01, -.09, 1.])
    offsets = [np.zeros(3), np.array([-.22, 0., 0.])]
    object_corners = np.float32([[0., 0., 0.], [.28, 0., 0.], [.28, .2, 0.], [0., .2, 0.]])
    image_corners = np.float32([[0, 0], [700, 0], [700, 500], [0, 500]])
    workers = []
    for offset in offsets:
        pixels, _ = cv2.projectPoints(object_corners, np.zeros(3), board_position + offset, K, dist)
        warp = cv2.getPerspectiveTransform(image_corners, pixels.reshape(4, 2))
        frame = cv2.warpPerspective(image, warp, (800, 600), borderValue=255)
        workers.append(SimpleNamespace(get_snapshot=lambda frame=frame: (frame, time.perf_counter())))
    path = tmp_path / "calibration.npz"
    path.write_bytes(b"active calibration")
    tracker = SimpleNamespace(calibration_available=True, camera_matrices=[K, K],
                              dist_coeffs=[dist, dist], R_matrices=[np.eye(3), np.eye(3)],
                              T_vectors=offsets)
    owner = QWidget()
    owner.tracker = tracker
    owner._dashboard_modes = SimpleNamespace(manager=lambda: SimpleNamespace(workers=workers))
    owner.view_3d_panel = ReconstructionPanel(QLabel())
    owner.interactive_3d_checkbox = QCheckBox()
    owner.interactive_3d_checkbox.toggled.connect(owner.view_3d_panel.set_interactive)
    owner.show_3d_checkbox = QCheckBox()
    module = SimpleNamespace(build_charuco_detector=lambda **_: (board, cv2.aruco.CharucoDetector(board)),
                             auto_detect_dictionary=lambda frame: (None, 0))
    controls = WorkspaceOriginControls(owner, path, module)
    controls.timer.stop()
    controls._refresh()
    controls.capture.click()
    result = controls.pending[1].result(timeout=10)
    controls._refresh()
    assert not owner.show_3d_checkbox.isChecked()
    assert not owner.view_3d_panel.interactive
    assert all(corners >= 6 and np.any(np.all(frame == [0, 255, 0], axis=2))
               for _, frame, corners in result.images)
    dialog = owner.findChild(QDialog, "workspaceCapturePreview")
    assert dialog is not None and dialog.isVisible() and not dialog.isModal()
    assert "origin saved" in controls.status.text()
    captured = owner.view_3d_panel.scene.workspace
    np.testing.assert_allclose(captured.origin, board_position + [.04, .04, 0.], atol=.005)
    owner.interactive_3d_checkbox.click()
    assert owner.view_3d_panel.interactive
    owner.interactive_3d_checkbox.click()
    assert not owner.view_3d_panel.interactive
    workers.pop()
    controls.capture.click()
    result = controls.pending[1].result(timeout=10)
    controls._refresh()
    assert result.workspace is None
    assert len(result.images) == 1
    assert np.any(np.all(result.images[0][1] == [0, 255, 0], axis=2))
    assert owner.view_3d_panel.scene.workspace is captured
    owner.tracker = None
    controls._refresh()
    assert not controls.capture.isEnabled()
    assert owner.view_3d_panel.scene.workspace is None
    owner.tracker = tracker
    controls._refresh()
    np.testing.assert_allclose(owner.view_3d_panel.scene.workspace.origin, captured.origin)
    assert not owner.view_3d_panel.interactive
    owner.close()


@pytest.mark.parametrize("capture_origin", [True, False])
def test_calibration_completion_offers_optional_workspace_capture(app, tmp_path, monkeypatch, capture_origin):
    import hashlib
    from concurrent.futures import Future

    from PyQt5.QtWidgets import QPushButton

    from handtrack.applications import _workspace_origin_qt
    from handtrack.applications._calibration_preview import CalibrationControls
    from handtrack.applications._calibration_qt import CalibrationPreview
    from handtrack.processing._workspace_origin import WorkspaceOrigin

    manager = SimpleNamespace(num_cameras=2, get_all_frames=lambda: [np.zeros((50, 60, 3), np.uint8)] * 2)
    controls = CalibrationControls(manager)
    controls.finished = True  # The alignment stage already received its finish request.
    window = CalibrationPreview(controls, "Calibration completion")
    path = tmp_path / "calibration.npz"
    path.write_bytes(b"published calibration")
    board_module = object()
    calibration = object()
    expected = WorkspaceOrigin(np.array([.1, .2, .3]), np.eye(3))
    captures = []

    def start(*args):
        captures.append(args)
        future = Future()
        future.set_result(_workspace_origin_qt.WorkspaceCapture([(0, manager.get_all_frames()[0], 8)], expected))
        return future

    monkeypatch.setattr(_workspace_origin_qt, "start_workspace_capture", start)
    show = window.show_frames
    messages = []

    def drive(frames, message):
        show(frames, message)
        buttons = {button.text(): button for button in window.findChildren(QPushButton)}
        messages.append(message)
        if capture_origin and len(messages) == 1:
            buttons["Set workspace origin"].click()
            assert not buttons["Done"].isEnabled()
        else:
            buttons["Done"].click()

    monkeypatch.setattr(window, "show_frames", drive)
    try:
        window.offer_workspace_origin(path, calibration, board_module, "DICT_5X5_250")
    finally:
        window.shutdown()
    assert messages[0].startswith("Calibration saved.")
    assert path.read_bytes() == b"published calibration"
    restored = load_workspace(path.with_suffix(".workspace.json"),
                              hashlib.sha256(path.read_bytes()).hexdigest())
    if capture_origin:
        assert captures == [(manager, calibration, board_module, "DICT_5X5_250")]
        assert messages[-1].startswith("Workspace origin saved.")
        np.testing.assert_allclose(restored.origin, expected.origin)
    else:
        assert not captures
        assert restored is None
