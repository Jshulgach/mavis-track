"""Shared workspace origin capture and marker feedback."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from handtrack.applications._branding import brand_window
from handtrack.processing._workspace_origin import (
    WorkspaceOrigin,
    estimate_workspace,
    load_workspace,
    save_workspace,
)
from mavis_track._capture import snapshots

_capture_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workspace-origin")


@dataclass
class WorkspaceCapture:
    images: list
    workspace: WorkspaceOrigin | None
    error: str = ""


def _capture_workspace(frames, calibration, board_module, dictionary=None):
    def detect(dictionary=None):
        board, detector = board_module.build_charuco_detector(dict_name=dictionary)
        return board, [(index, *detector.detectBoard(frame)) for index, frame in frames]

    board, detections = detect(dictionary)
    if dictionary is None and sum(ids is not None and len(ids) >= 6 for _, _, ids, _, _ in detections) < 2:
        for _, frame in frames:
            dictionary, count = board_module.auto_detect_dictionary(frame)
            if dictionary is not None and count >= 6:
                board, detections = detect(dictionary)
                break
    images = []
    for (_, frame), (index, _, ids, marker_corners, marker_ids) in zip(frames, detections):
        image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
        if marker_ids is not None and len(marker_ids):
            cv2.aruco.drawDetectedMarkers(image, marker_corners, marker_ids, (0, 255, 0))
        images.append((index, image, 0 if ids is None else len(ids)))
    observations = [(index, corners, ids) for index, corners, ids, _, _ in detections]
    try:
        return WorkspaceCapture(images, estimate_workspace(board, observations, calibration))
    except (ValueError, cv2.error) as exc:
        return WorkspaceCapture(images, None, str(exc))


def start_workspace_capture(manager, calibration, board_module, dictionary=None):
    frames = [(index, frame) for index, frame in enumerate(snapshots(manager.workers))
              if frame is not None] if manager is not None else []
    if not frames:
        raise ValueError("Waiting for fresh camera frames. Try again.")
    return _capture_executor.submit(_capture_workspace, frames, calibration, board_module, dictionary)


def finish_workspace_capture(path, fingerprint, result):
    if result.workspace is None:
        raise ValueError(result.error)
    if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
        raise ValueError("Calibration changed. Reload it before setting the origin.")
    save_workspace(path.with_suffix(".workspace.json"), fingerprint, result.workspace)
    return result.workspace


def show_workspace_detections(parent, result, message):
    """Show the actual capture frames while leaving the live views available."""
    previous = parent.findChild(QDialog, "workspaceCapturePreview")
    if previous is not None:
        previous.close()
    dialog = QDialog(parent)
    dialog.setObjectName("workspaceCapturePreview")
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    brand_window(dialog, "Workspace origin capture")
    layout = QVBoxLayout(dialog)
    status = QLabel(message)
    status.setTextFormat(Qt.PlainText)
    status.setWordWrap(True)
    layout.addWidget(status)
    content = QWidget()
    grid = QGridLayout(content)
    for tile, (index, frame, corners) in enumerate(result.images):
        camera = QLabel(f"Camera {index} · {corners} ChArUco corners")
        preview = QLabel()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
        preview.setPixmap(QPixmap.fromImage(image).scaled(320, 210, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        row, column = divmod(tile, 2)
        grid.addWidget(camera, row * 2, column)
        grid.addWidget(preview, row * 2 + 1, column)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(content)
    layout.addWidget(scroll)
    close = QPushButton("Close")
    close.clicked.connect(dialog.close)
    layout.addWidget(close)
    dialog.resize(690 if len(result.images) > 1 else 370, 340)
    dialog.show()


class WorkspaceOriginControls(QWidget):
    def __init__(self, owner, calibration_file, board_module):
        super().__init__(owner)
        self.owner = owner
        self.calibration_file = calibration_file
        self.board_module = board_module
        self.tracker = None
        self.fingerprint = None
        self.pending = None
        self.scene = owner.view_3d_panel.scene

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.capture = QPushButton("Set workspace origin")
        self.capture.setToolTip("Place the ChArUco board flat, printed side up, in view of two cameras.")
        self.capture.clicked.connect(self._capture)
        self.capture.setEnabled(False)
        self.status = QLabel("Start calibrated cameras to set the workspace origin.")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.capture)
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(200)

    def _refresh(self):
        tracker = self.owner.tracker
        if not getattr(tracker, "calibration_available", False):
            tracker = None
        if tracker is not self.tracker:
            self.tracker = tracker
            self.fingerprint = None
            self.scene.set_workspace(None)
            self.status.setText("Start calibrated cameras to set the workspace origin.")
            if tracker is not None:
                self.path = Path(getattr(tracker, "calibration_path", None)
                                 or getattr(tracker, "calibration_file", self.calibration_file))
                self.sidecar = self.path.with_suffix(".workspace.json")
                try:
                    self.fingerprint = hashlib.sha256(self.path.read_bytes()).hexdigest()
                    workspace = load_workspace(self.sidecar, self.fingerprint)
                    self.scene.set_workspace(workspace)
                    if workspace is not None and getattr(self.owner, "show_3d_view", False):
                        self.owner.view_3d_panel.redraw(self.owner.update_3d_view)
                    self.status.setText("Workspace origin loaded." if workspace else
                                        "Place the ChArUco board flat in view of two cameras.")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self.status.setText(f"Workspace origin: {exc}")
        if self.pending is not None and self.pending[1].done():
            capture_tracker, future = self.pending
            self.pending = None
            if capture_tracker is self.tracker:
                result = None
                try:
                    result = future.result()
                    workspace = finish_workspace_capture(self.path, self.fingerprint, result)
                    self.scene.set_workspace(workspace)
                    if getattr(self.owner, "show_3d_view", False):
                        self.owner.view_3d_panel.redraw(self.owner.update_3d_view)
                    self.status.setText("Workspace origin saved. You can remove the board.")
                except (OSError, ValueError, cv2.error) as exc:
                    self.status.setText(f"Workspace origin: {exc}")
                if result is not None:
                    show_workspace_detections(self.owner, result, self.status.text())
        self.capture.setEnabled(self.fingerprint is not None and self.pending is None)

    def _capture(self):
        self._refresh()
        if not self.capture.isEnabled():
            return
        manager = self.owner._dashboard_modes.manager()
        tracker = self.tracker
        if hasattr(tracker, "camera_matrices"):
            calibration = (tracker.camera_matrices, tracker.dist_coeffs,
                           tracker.R_matrices, tracker.T_vectors)
        else:
            calibration = tracker._calibration[:4]
        try:
            self.pending = (tracker, start_workspace_capture(manager, calibration, self.board_module))
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.capture.setEnabled(False)
        self.status.setText("Capturing workspace origin. Keep the board still.")
