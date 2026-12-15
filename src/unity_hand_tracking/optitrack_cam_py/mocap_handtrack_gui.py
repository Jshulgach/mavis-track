"""
Stereo Hand Tracker with Control Panel and Joint Angle Broadcasting
Multi-camera hand tracking application with:
- OptiTrack cameras via CameraManager (multi_mjpeg.py)
- Calibration loaded from our .npz calibration files
- Threaded MediaPipe hand detection per camera
- 3D triangulation from calibrated cameras
- Kalman filter smoothing on 3D landmarks
- Broadcasting landmarks on port 5005
- Broadcasting joint angles on port 5010
"""

import argparse
import importlib
import os
import sys
import time
import threading
from pathlib import Path
from mavis_track._trial import trial_directory

# Preload MediaPipe before importing cv2/PyQt native stacks.
# This minimizes Windows DLL initialization order conflicts.
try:
    importlib.import_module("mavis_track._mediapipe")
    _MP_PRELOAD_OK = True
    _MP_PRELOAD_ERROR = ""
except Exception as _mp_exc:
    _MP_PRELOAD_OK = False
    _MP_PRELOAD_ERROR = str(_mp_exc)

importlib.import_module("mavis_track.rtmpose").preload_studio_runtime()

import cv2
import numpy as np
from handtrack.applications._illumination_qt import IlluminationPanel

from handtrack.applications._branding import brand_window
from handtrack.applications._studio_qt import StudioModeBar

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSplitter,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# Optional: use LSL local_clock for tighter time sync
try:
    from pylsl import local_clock

    HAS_LSL_CLOCK = True
except Exception:
    local_clock = None
    HAS_LSL_CLOCK = False

if __package__:
    from ._processing_thread import ProcessingThread
    from .broadcast import LSLBroadcaster, UDPBroadcaster
    from .config import (
        ANGLE_NAMES,
        CALIBRATION_FILE,
        CAMERA_EXPOSURE,
        EMA_1D_ALPHA,
        EMA_3D_ALPHA,
        KALMAN_1D_MEASUREMENT_NOISE,
        KALMAN_1D_PROCESS_NOISE,
        KALMAN_3D_MEASUREMENT_NOISE,
        KALMAN_3D_PROCESS_NOISE,
        MAX_HANDS,
        MAX_REPROJECTION_ERROR,
        MIN_DETECTION_CONFIDENCE,
        MIN_TRACKING_CONFIDENCE,
        NUM_LANDMARKS,
        SMOOTHING_METHOD,
        UDP_IP,
        UDP_PORT_ANGLES,
        UDP_PORT_LANDMARKS,
    )
else:
    from _processing_thread import ProcessingThread
    from broadcast import LSLBroadcaster, UDPBroadcaster
    from config import (
        ANGLE_NAMES,
        CALIBRATION_FILE,
        CAMERA_EXPOSURE,
        EMA_1D_ALPHA,
        EMA_3D_ALPHA,
        KALMAN_1D_MEASUREMENT_NOISE,
        KALMAN_1D_PROCESS_NOISE,
        KALMAN_3D_MEASUREMENT_NOISE,
        KALMAN_3D_PROCESS_NOISE,
        MAX_HANDS,
        MAX_REPROJECTION_ERROR,
        MIN_DETECTION_CONFIDENCE,
        MIN_TRACKING_CONFIDENCE,
        NUM_LANDMARKS,
        SMOOTHING_METHOD,
        UDP_IP,
        UDP_PORT_ANGLES,
        UDP_PORT_LANDMARKS,
    )

try:
    from handtrack.processing import (
        SPLAY_REF_STORE,
        build_smoother_factories,
        finger_bend_angles,
        finger_splay_angles_v2,
        set_splay_zero,
    )
except ImportError:
    from pathlib import Path

    _src_root = Path(__file__).resolve().parents[2]
    if str(_src_root) not in sys.path:
        sys.path.insert(0, str(_src_root))
    from handtrack.processing import (
        SPLAY_REF_STORE,
        build_smoother_factories,
        finger_bend_angles,
        finger_splay_angles_v2,
        set_splay_zero,
    )


def _get_multi_camera_tracker_class():
    if __package__:
        from .mocap_tracker import MultiCameraTracker
    else:
        from mocap_tracker import MultiCameraTracker
    return MultiCameraTracker


def _preload_mediapipe_runtime() -> tuple[bool, str]:
    """Eagerly load MediaPipe native bindings before other native stacks.

    This reduces Windows DLL initialization conflicts that can appear when
    `_framework_bindings` is imported later in the session.
    """
    try:
        importlib.import_module("mavis_track._mediapipe")

        return True, ""
    except Exception as exc:
        return False, str(exc)


from handtrack.applications._dashboard_qt import (
    DashboardControls, DashboardStatus, add_view_visibility_buttons, apply_dashboard_palette,
)
from handtrack.applications._display import (
    ImagePreview as _ImageLabel, CameraGrid, configure_high_dpi,
    fit_window_to_screen, apply_text_font,
)
from handtrack.processing._wilor_geometry import WiLoRLandmarkSmoother


# =============================================================================
# GUI
# =============================================================================
class StereoHandTrackerGUI(QMainWindow):
    """Main window with multi-camera display and control panel."""

    def __init__(self, calc_splay: bool = False, *, model="mediapipe", mode="hands",
                 wilor_root=None, wilor_device="auto", wilor_fast=False, wilor_batch_size=2, studio_parent=None):
        super().__init__(studio_parent)
        if studio_parent is not None:
            self.setWindowFlags(Qt.Widget)
        self.inference_model = model
        self.tracking_mode = mode
        self._wilor_options = dict(root=wilor_root, device=wilor_device,
                                   fast=wilor_fast, batch_size=wilor_batch_size)
        self._wilor_session = None
        self._wilor_grid_ready = False
        self._analysis_wilor_packet = None
        self._wilor_draw_packet = None
        self._wilor_draw_cache = {}
        self._wilor_3d_key = None
        self._closing_wilor = False
        self._inference_error = None
        self._record_stop_thread = None
        self._record_stop_error = None
        self._record_stop_recording = None
        self._stop_after_recording = False
        self._closing_capture = False
        self._nexus_remote = None
        self._nexus_trial = None
        self._nexus_error = None
        self._active_recording = None
        self._mediapipe_ready = _MP_PRELOAD_OK
        self._mediapipe_error = _MP_PRELOAD_ERROR
        if not self._mediapipe_ready:
            # Retry once in case environment was adjusted between import and init.
            self._mediapipe_ready, self._mediapipe_error = _preload_mediapipe_runtime()
        # Tracking state
        self.is_running = False
        self.apply_kalman = True
        self.show_raw_video = True
        self.show_3d_view = False
        self.show_3d_top = False
        self.show_3d_front = False
        self.show_3d_side = False
        self.show_3d_iso = True
        self.show_3d_palm = False
        self.calc_splay = bool(calc_splay)
        self.show_splay_vf_vectors = True
        self.frame_count = 0
        self.max_hands = MAX_HANDS
        self.show_raw_filtered_overlay = False
        # Multi-camera tracker
        self.tracker = None
        self._proc_thread: ProcessingThread | None = None
        self.num_cameras = 0
        self._display_fps = 0.0
        self._display_t_prev = time.perf_counter()
        # Per-camera exposure (default 10 each, max 6 cameras)
        self.default_exposure = CAMERA_EXPOSURE
        self._startup_sync_error = None
        self._startup_sync_pending = False
        self._sync_retry_after = 0.
        self.exposure_spinboxes: list[QSpinBox] = []
        # Per-camera triangulation enable (all on by default)
        self.cam_enabled_checkboxes: list[QCheckBox] = []
        self.enabled_cameras: set[int] = set()  # Will be populated dynamically
        # UDP Broadcasting state
        self.udp_enabled = True  # Auto-enable broadcasting on startup
        self.udp_ip = UDP_IP
        self.udp_port_landmarks = UDP_PORT_LANDMARKS
        self.udp_port_angles = UDP_PORT_ANGLES
        self.broadcaster = None
        self.lsl_broadcaster = None
        self.use_lsl_clock = True
        self.hand_preference = "Right"
        self.remap_selected_hand = True
        # Debug flag for LSL stream info
        self._debug_stream_logged = False
        # Kalman parameters (tunable)
        self.kalman_3d_process_noise = KALMAN_3D_PROCESS_NOISE
        self.kalman_3d_measurement_noise = KALMAN_3D_MEASUREMENT_NOISE
        self.kalman_1d_process_noise = KALMAN_1D_PROCESS_NOISE
        self.kalman_1d_measurement_noise = KALMAN_1D_MEASUREMENT_NOISE
        self.smoothing_method = str(SMOOTHING_METHOD).strip().lower()
        if self.smoothing_method not in ("kalman", "ema"):
            self.smoothing_method = "kalman"
        self.ema_3d_alpha = float(EMA_3D_ALPHA)
        self.ema_1d_alpha = float(EMA_1D_ALPHA)
        self.kalman_filters = []
        self.angle_kalman_filters = []
        self.reset_kalman_filters()
        # Jitter tracking
        self.prev_raw_landmarks = None
        self.prev_filtered_landmarks = None
        self.raw_jitter_window = []
        self.filtered_jitter_window = []
        self.jitter_window_size = 30
        self._control_font = QFont(QApplication.font())
        if self._control_font.pointSizeF() <= 0:
            self._control_font.setPointSizeF(10.)
        self._display_screen = None
        self._display_refresh_timer = QTimer(self)
        self._display_refresh_timer.setSingleShot(True)
        self._display_refresh_timer.timeout.connect(self._refresh_display)
        self.init_ui()
        self.setup_timer()
        # Auto-start broadcasting after UI is initialized
        if model == "mediapipe":
            self.start_udp_broadcast()
        self._sync_model_controls()

        if not self._mediapipe_ready:
            print(f"[Startup] MediaPipe preload failed: {self._mediapipe_error}")

    # ------------------------------------------------------------------ #
    # UI
    # ------------------------------------------------------------------ #
    def init_ui(self):
        """Initialize the user interface."""
        brand_window(self, "OptiTrack dashboard")
        self.setMinimumSize(640, 360)
        self.resize(1280, 800)
        self._initial_geometry_applied = False
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        if self.isWindow():
            StudioModeBar.install(self)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(4, 4, 4, 4)
        self.display_splitter = QSplitter(Qt.Horizontal)
        self.display_splitter.setChildrenCollapsible(False)
        main_layout.addWidget(self.display_splitter)
        self.video_grid = CameraGrid()
        self.video_layout = self.video_grid.grid
        self.video_labels = []
        # We will populate video_labels dynamically when cameras are initialized
        from handtrack.applications._landmark_analysis import LandmarkDashboard
        self._landmarks = LandmarkDashboard(self, self.video_grid, self.display_splitter)
        # 3D Visualization Widget (hidden by default)
        self.vis_3d_label = _ImageLabel()
        self.vis_3d_label.setStyleSheet(
            "background-color: #000; border: 1px solid #555;"
        )
        self.vis_3d_label.setAlignment(Qt.AlignCenter)
        from handtrack.applications._metric_view import ReconstructionPanel

        self.view_3d_panel = ReconstructionPanel(self.vis_3d_label)
        self.view_3d_panel.hide()
        self.display_splitter.addWidget(self.view_3d_panel)
        # Control panel (right side)
        self.control_panel = self.create_control_panel()
        self.display_splitter.addWidget(self.control_panel)
        self.display_splitter.setStretchFactor(0, 1)
        self.display_splitter.setStretchFactor(1, 1)
        self.display_splitter.setStretchFactor(2, 0)
        self._set_reconstruction_available(False)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._initial_geometry_applied:
            self._initial_geometry_applied = True
            if self.isWindow():
                self._fit_to_screen()
            handle = self.window().windowHandle()
            if handle is not None:
                handle.screenChanged.connect(self._on_display_screen_changed)
                self._on_display_screen_changed(handle.screen())
            self._refresh_display()

    def _fit_to_screen(self):
        fit_window_to_screen(self)

    def _on_display_screen_changed(self, screen):
        if self._display_screen is not None:
            try:
                self._display_screen.logicalDotsPerInchChanged.disconnect(self._queue_display_refresh)
            except (TypeError, RuntimeError):
                pass
        self._display_screen = screen
        if screen is not None:
            screen.logicalDotsPerInchChanged.connect(self._queue_display_refresh)
            available = screen.availableGeometry().adjusted(12, 12, -12, -12)
            frame = self.window().frameGeometry()
            if frame.width() > available.width() or frame.height() > available.height():
                fit_window_to_screen(self.window(), preferred=(self.width(), self.height()))
        self._queue_display_refresh()

    def _queue_display_refresh(self, *args):
        self._display_refresh_timer.start(0)

    def _refresh_display(self):
        font = QFont(self._control_font)
        font.setPointSizeF(max(1., self._control_font.pointSizeF()) * self.text_size_spin.value()/100)
        apply_text_font(self.control_panel, font)
        self.landmark_panel.apply_font(font)
        self.view_3d_panel.setFont(font)
        self.control_panel.ensurePolished()
        self.control_panel.layout().activate()
        width = self.control_panel.display_width(self.width())
        remaining = max(1, self.display_splitter.width()-width-12)
        if self.view_3d_panel.isHidden():
            self.display_splitter.setSizes([remaining, 0, width])
        else:
            self.display_splitter.setSizes([remaining*2//5, remaining*3//5, width])
        self.video_grid.refresh_geometry()
        for label in [*self.video_labels, self.vis_3d_label]:
            label.refresh_image()

    def _on_camera_view_changed(self, *args):
        fill = self.camera_view_combo.currentData() == "fill"
        self.video_grid.set_fill_mode(fill)
        for label in self.video_labels:
            label.set_fill_mode(fill)

    def _set_reconstruction_available(self, available):
        """Keep preview controls active while gating features that require 3D."""
        measured_skeleton = (available and self.inference_model != 'wilor'
                             and not self._dashboard_modes.uses_regions)
        smoothing_available = available and (self.inference_model == 'wilor' or measured_skeleton)
        self.show_3d_checkbox.setEnabled(available)
        self.interactive_3d_checkbox.setEnabled(available)
        self.views_3d_group.setEnabled(available)
        self.occlusion_spin.setEnabled(available)
        self.kalman_checkbox.setEnabled(smoothing_available)
        self.smoothing_group.setEnabled(smoothing_available)
        self.splay_calib_btn.setEnabled(measured_skeleton and self.calc_splay)
        self.splay_vf_checkbox.setEnabled(measured_skeleton and self.calc_splay)
        for checkbox in self.cam_enabled_checkboxes:
            checkbox.setEnabled(available)
        if not available:
            self.show_3d_checkbox.setChecked(False)
            self.show_3d_view = False
            self.view_3d_panel.clear()
            self.view_3d_panel.hide()

    def _show_calibration_status(self):
        available = self.tracker.calibration_available
        self._set_reconstruction_available(available)
        if available:
            self.calibration_label.setText(
                'Calibration ready: WiLoR mesh + skeleton in calibrated 3D.'
                if self.inference_model == 'wilor' else 'Calibration ready: 3D reconstruction enabled.')
            self.calibration_label.setStyleSheet("color: #44ff44;")
            self.status_label.setText("Status: Running")
            self.status_label.setStyleSheet("color: #44ff44;")
        else:
            self.calibration_label.setText(
                "Calibration unavailable: live preview and 2D tracking only. "
                "3D reconstruction and joint angles are disabled."
            )
            self.calibration_label.setStyleSheet("color: #ffcc66;")
            self.status_label.setText("Status: Live preview (2D only)")
            self.status_label.setStyleSheet("color: #ffcc66;")
        reason = self.tracker.calibration_error or "Calibration validated for the connected cameras."
        self.calibration_label.setToolTip(
            f"{reason}\nCalibration file: {CALIBRATION_FILE}\n"
            "To calibrate: stop preview, run 'mavis-track calibrate --backend optitrack', "
            "then start tracking again."
        )
        if self.inference_model == 'wilor' and available:
            self.calibration_label.setToolTip(
                f'Calibration file: {self.tracker.calibration_path}\n'
                'Multi-view joints determine mesh placement and scale. Mesh and displayed skeleton remain model estimates. '
                'One hand per handedness; ambiguous matches are suppressed. Camera receipt timestamps do not guarantee exposure synchronization.')

    def create_control_panel(self):
        """Create the right-side control panel."""
        panel = DashboardControls()
        tracking, tracking_layout = panel.group("Tracking")
        diagnostics, diagnostics_layout = panel.group("Tracking diagnostics")
        preview, preview_layout = panel.group("View")
        preview_row = QHBoxLayout()
        preview_layout.addLayout(preview_row)
        trial, trial_layout = panel.group("Trial")
        self.start_btn = QPushButton("Start Cameras")
        self.start_btn.setProperty("primary", True)
        self.start_btn.clicked.connect(self.toggle_tracking)
        panel.actions.addWidget(self.start_btn, 1)
        self.inference_checkbox = QCheckBox("Inference")
        self.inference_checkbox.setAccessibleName("Enable inference")
        self.inference_checkbox.setChecked(False)
        self.inference_checkbox.toggled.connect(self._on_inference_toggled)
        model_row = QHBoxLayout()
        model_row.addWidget(self.inference_checkbox)
        tracking_layout.addLayout(model_row)
        self.camera_preview_checkbox = QCheckBox("Show Camera Preview")
        self.camera_preview_checkbox.setChecked(True)
        self.camera_preview_checkbox.setToolTip(
            "Show or hide live camera images and overlays. Cameras and recording continue when hidden.")
        self.camera_preview_checkbox.toggled.connect(self._on_camera_preview_toggled)
        self.trial_name_edit = QLineEdit()
        self.trial_name_edit.setPlaceholderText("Trial name (match Nexus)")
        self.trial_name_edit.setToolTip("Enter the intended unique trial name, e.g. Trial004. Network start sends this name to Nexus; it cannot read Nexus's current name.")
        self.trial_name_edit.setAccessibleName("Trial name")
        trial_layout.addWidget(self.trial_name_edit)
        directory_row = QHBoxLayout()
        self.record_directory_edit = QLineEdit()
        self.record_directory_edit.setPlaceholderText("Video output folder")
        self.record_directory_btn = QPushButton("Browse…")
        self.record_directory_btn.clicked.connect(self._choose_record_directory)
        directory_row.addWidget(self.record_directory_edit, 1)
        directory_row.addWidget(self.record_directory_btn)
        trial_layout.addLayout(directory_row)
        self.record_btn = QPushButton("Start Recording")
        self.record_btn.clicked.connect(self._toggle_recording)
        self.record_btn.setEnabled(False)
        panel.actions.addWidget(self.record_btn, 1)
        self.record_fps = QDoubleSpinBox()
        self.record_fps.setRange(1, 1000)
        self.record_fps.setValue(50)
        self.record_fps.setPrefix("Playback FPS: ")
        self.record_fps.setToolTip("AVI playback rate only. Actual frame timestamps are saved separately.")
        self.sync_settings = QWidget()
        sync_layout = QVBoxLayout(self.sync_settings)
        sync_layout.setContentsMargins(3, 3, 3, 3)
        sync_layout.addWidget(self.record_fps)
        self.record_codec_combo = QComboBox()
        self.record_codec_combo.addItem("MJPG — smaller files", "MJPG")
        self.record_codec_combo.addItem("FFV1 — lossless", "FFV1")
        self.record_codec_combo.setAccessibleName("Video codec")
        sync_layout.addWidget(self.record_codec_combo)
        self.ttl_checkbox = QCheckBox("Record TTL over USB serial")
        sync_layout.addWidget(self.ttl_checkbox)
        self.ttl_port_edit = QLineEdit()
        self.ttl_port_edit.setPlaceholderText("TTL bridge serial port (e.g. COM4)")
        self.ttl_port_edit.setAccessibleName("TTL bridge serial port")
        sync_layout.addWidget(self.ttl_port_edit)
        self.ttl_status = QLabel("TTL recording off")
        self.ttl_status.setWordWrap(True)
        sync_layout.addWidget(self.ttl_status)
        self.record_status = DashboardStatus("Recording: off")
        self.sync_status = QLabel("OptiHub 2: start cameras to read sync configuration")
        self.sync_status.setWordWrap(True)
        self.sync_status.setToolTip("OptiHub 2 (2011): SDK configuration is sampled; electrical input edges/levels are unavailable.")
        sync_layout.addWidget(self.sync_status)
        self.sync_preset_combo = QComboBox()
        self.sync_preset_combo.addItem("Vicon Nexus — external 50 Hz", "vicon_external_50hz")
        self.sync_preset_combo.addItem("Internal — 50 Hz (free run)", "internal_50hz")
        self.sync_preset_combo.setCurrentIndex(1)
        sync_layout.addWidget(self.sync_preset_combo)
        self.sync_apply_btn = QPushButton("Apply Sync Mode")
        self.sync_apply_btn.setEnabled(False)
        self.sync_apply_btn.clicked.connect(self._apply_sync_preset)
        self.sync_apply_btn.setToolTip("Start cameras first; stop recording before changing sync. External mode requires Vicon pulses.")
        sync_layout.addWidget(self.sync_apply_btn)
        self.sync_action_status = QLabel(
            "Camera startup applies the selected mode (default: internal 50 Hz) and exposure timing on External Sync Out.\nAfter startup, use Apply to change the mode.")
        self.sync_action_status.setWordWrap(True)
        sync_layout.addWidget(self.sync_action_status)
        self.exposure_output_btn = QPushButton("Enable exposure output")
        self.exposure_output_btn.setToolTip("Send exposure timing on OptiHub External Sync Out.")
        self.exposure_output_btn.clicked.connect(self._apply_exposure_output)
        sync_layout.addWidget(self.exposure_output_btn)
        exposure_help = QLabel("Record this output on a suitable Lock Lab analog input. "
                               "Electrical remote start/stop requires a separate trigger device.")
        exposure_help.setWordWrap(True)
        sync_layout.addWidget(exposure_help)
        self.nexus_network_checkbox = QCheckBox("Trigger Nexus over network")
        self.nexus_network_checkbox.setToolTip("Send optional start/stop requests to Nexus.")
        sync_layout.addWidget(self.nexus_network_checkbox)
        network_row = QHBoxLayout()
        self.nexus_address_edit = QLineEdit('172.26.116.93')
        self.nexus_address_edit.setPlaceholderText('Nexus computer IPv4 address')
        self.nexus_port_spin = QSpinBox()
        self.nexus_port_spin.setRange(1, 65535)
        self.nexus_port_spin.setValue(30)
        network_row.addWidget(self.nexus_address_edit)
        network_row.addWidget(self.nexus_port_spin)
        sync_layout.addLayout(network_row)
        network_help = QLabel(
            "In Nexus: select a writable session and verify cameras are live.\n"
            "Capture > Auto Capture Setup (Advanced): enable Start/Stop Over Network, "
            "select Receive, the receiving adapter (or All), and port 30. Click Arm; "
            "enable Lock to remain armed between trials.\n"
            "The MAVIS trial name replaces Nexus's trial name. Use a unique name. "
            "A name change alone does not confirm capture; check Nexus's frame counter.")
        network_help.setWordWrap(True)
        sync_layout.addWidget(network_help)
        from handtrack.applications._capture_control_qt import LocalCaptureSettings
        self.local_udp = LocalCaptureSettings(self, self.sync_settings)
        sync_layout.addWidget(self.local_udp)
        panel.status_layout.addWidget(self.local_udp.outgoing.live_status)
        self.model_combo = QComboBox()
        self.model_combo.addItem("MediaPipe", "mediapipe")
        self.model_combo.addItem("WiLoR", "wilor")
        self.model_combo.setCurrentIndex(1 if self.inference_model == "wilor" else 0)
        self.model_combo.currentIndexChanged.connect(self._on_model_selected)
        self.model_combo.setAccessibleName("Inference model")
        model_row.addWidget(self.model_combo, 1)
        from handtrack.applications._dashboard_modes import DashboardModes
        self._dashboard_modes = DashboardModes(self, tracking_layout, diagnostics_layout)
        self.wilor_view_combo = QComboBox()
        self.wilor_view_combo.addItem("Mesh overlays (matched frames)", "matched")
        self.wilor_view_combo.addItem("Live camera feeds", "live")
        self.wilor_view_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.wilor_view_combo.setMinimumContentsLength(12)
        self.wilor_view_combo.setToolTip(
            "Mesh overlays show the exact inference frames with their age. "
            "Live feeds continue at camera speed while inference runs.")
        preview_layout.addWidget(self.wilor_view_combo)
        self.status_label = DashboardStatus("Status: Stopped")
        self.calibration_label = DashboardStatus("Calibration: checked at startup")
        self.calibration_label.setStyleSheet("color: #ffcc66;")
        status_row = QHBoxLayout()
        status_row.setSpacing(4)
        self.frame_label = QLabel("Frames: 0")
        self.frame_label.setStyleSheet("color: #aaa;")
        self.hands_label = QLabel("Hands: 0")
        self.hands_label.setStyleSheet("color: #aaa;")
        self.tracked_hand_label = QLabel("Hand: N/A")
        self.tracked_hand_label.setStyleSheet("color: #aaa;")
        for status_widget in (self.frame_label, self.hands_label, self.tracked_hand_label):
            status_widget.setWordWrap(True)
        status_row.addWidget(self.frame_label)
        status_row.addWidget(self.hands_label)
        status_row.addWidget(self.tracked_hand_label)
        diagnostics_layout.addLayout(status_row)
        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setStyleSheet(
            "color: #00ff00; font-weight: bold; "
        )
        self.fps_label.setAlignment(Qt.AlignCenter)
        self.timing_label = QLabel("Capture: 0ms | Detect: 0ms | Tri: 0ms")
        self.timing_label.setStyleSheet("color: #aaa; ")
        self.timing_label.setAlignment(Qt.AlignCenter)
        self.timing_label.setWordWrap(True)
        diagnostics_layout.addWidget(self.timing_label)
        panel.add_status(self.status_label, self.fps_label, self.calibration_label, self.record_status)
        display_group = QGroupBox("Display")
        display_layout = QGridLayout(display_group)
        display_layout.addWidget(QLabel("Text size"), 0, 0)
        self.text_size_spin = QSpinBox()
        self.text_size_spin.setRange(80, 200)
        self.text_size_spin.setSingleStep(10)
        self.text_size_spin.setSuffix("%")
        self.text_size_spin.setValue(100)
        self.text_size_spin.valueChanged.connect(self._queue_display_refresh)
        display_layout.addWidget(self.text_size_spin, 0, 1)
        self.camera_view_combo = QComboBox()
        self.camera_view_combo.addItem("Fit full image", "fit")
        self.camera_view_combo.addItem("Fill (crop)", "fill")
        self.camera_view_combo.setAccessibleName("Camera view")
        self.camera_view_combo.currentIndexChanged.connect(self._on_camera_view_changed)
        preview_row.addWidget(self.camera_view_combo, 1)
        display_layout.addWidget(self.camera_preview_checkbox, 1, 0, 1, 2)
        # ---- Camera Setup group ----
        camera_group, camera_layout = panel.group("Camera sources")
        self.camera_info_label = QLabel("Cameras: \u2014")
        self.camera_info_label.setStyleSheet("color: #aaa;")
        camera_layout.addWidget(self.camera_info_label)
        self.auto_exposure_checkbox = QCheckBox("Auto exposure")
        self.auto_exposure_checkbox.setChecked(True)
        self.auto_exposure_checkbox.setToolTip("Adjust exposure from the live images. Holds exposure during recording.")
        self.auto_exposure_checkbox.toggled.connect(self._set_auto_exposure)
        camera_layout.addWidget(self.auto_exposure_checkbox)
        # Per-camera exposure controls
        exp_title = QLabel("Exposure and 3D selection")
        exp_title.setWordWrap(True)
        exp_title.setStyleSheet("color: #ccc; font-weight: bold; margin-top: 6px;")
        camera_layout.addWidget(exp_title)
        self.exposure_spinboxes = []
        self.cam_enabled_checkboxes = []
        self.exposure_grid = QGridLayout()
        self.exposure_grid.setSpacing(4)
        # Header row
        hdr_use = QLabel("Tri")
        hdr_use.setStyleSheet("color: #888; ")
        hdr_use.setAlignment(Qt.AlignCenter)
        self.exposure_grid.addWidget(hdr_use, 0, 0)
        hdr_cam = QLabel("Camera")
        hdr_cam.setStyleSheet("color: #888; ")
        self.exposure_grid.addWidget(hdr_cam, 0, 1)
        hdr_exp = QLabel("Exposure")
        hdr_exp.setToolTip("SDK exposure units: microseconds on Flex13 cameras. 50 = 0.05 ms.")
        hdr_exp.setStyleSheet("color: #888; ")
        self.exposure_grid.addWidget(hdr_exp, 0, 2)
        # We will populate the grid dynamically when cameras are initialized
        camera_layout.addLayout(self.exposure_grid)
        # "Set all" convenience row
        apply_all_row = QHBoxLayout()
        apply_all_label = QLabel("Set all:")
        apply_all_label.setStyleSheet("color: #aaa; ")
        self.exposure_all_spin = QSpinBox()
        self.exposure_all_spin.setRange(1, 480)
        self.exposure_all_spin.setValue(self.default_exposure)
        self.exposure_all_spin.setToolTip("Flex13: exposure in microseconds. 50 = 0.05 ms.")
        apply_all_btn = QPushButton("Apply")
        apply_all_btn.setStyleSheet(
            "padding: 4px 10px; background-color: #555;"
        )
        apply_all_btn.clicked.connect(self._on_apply_all_exposure)
        apply_all_row.addWidget(apply_all_label)
        apply_all_row.addWidget(self.exposure_all_spin)
        apply_all_row.addWidget(apply_all_btn)
        camera_layout.addLayout(apply_all_row)
        self.illumination_panel = IlluminationPanel()
        camera_buttons = QHBoxLayout()
        exposure_button = QPushButton("Exposure…")
        exposure_button.clicked.connect(lambda: panel.show_settings("Cameras and calibration"))
        illumination_button = QPushButton("IR lights…")
        illumination_button.setToolTip("Adjust camera IR intensity and high power where supported.")
        illumination_button.clicked.connect(lambda: panel.show_settings("IR illumination"))
        camera_buttons.addWidget(exposure_button, 1)
        camera_buttons.addWidget(illumination_button, 1)
        preview_layout.addLayout(camera_buttons)
        # ---- Processing Options ----
        processing_group = QGroupBox("Processing")
        processing_layout = QVBoxLayout(processing_group)

        # MediaPipe Confidences
        mp_layout = QGridLayout()
        mp_layout.addWidget(QLabel("Min Detection Conf:"), 0, 0)
        self.min_det_spin = QDoubleSpinBox()
        self.min_det_spin.setRange(0.1, 1.0)
        self.min_det_spin.setSingleStep(0.1)
        self.min_det_spin.setValue(MIN_DETECTION_CONFIDENCE)
        self.min_det_spin.valueChanged.connect(self.on_mp_params_changed)
        mp_layout.addWidget(self.min_det_spin, 0, 1)

        mp_layout.addWidget(QLabel("Min Tracking Conf:"), 1, 0)
        self.min_track_spin = QDoubleSpinBox()
        self.min_track_spin.setRange(0.1, 1.0)
        self.min_track_spin.setSingleStep(0.1)
        self.min_track_spin.setValue(MIN_TRACKING_CONFIDENCE)
        self.min_track_spin.valueChanged.connect(self.on_mp_params_changed)
        mp_layout.addWidget(self.min_track_spin, 1, 1)

        mp_layout.addWidget(QLabel("Occlusion Threshold:"), 2, 0)
        self.occlusion_spin = QDoubleSpinBox()
        self.occlusion_spin.setRange(5.0, 200.0)
        self.occlusion_spin.setSingleStep(5.0)
        self.occlusion_spin.setValue(MAX_REPROJECTION_ERROR)
        self.occlusion_spin.valueChanged.connect(self.on_occlusion_changed)
        mp_layout.addWidget(self.occlusion_spin, 2, 1)

        processing_layout.addLayout(mp_layout)

        self.kalman_checkbox = QCheckBox("Enable Smoothing")
        self.kalman_checkbox.toggled.connect(self.on_kalman_toggled)
        self.kalman_checkbox.setChecked(True)
        processing_layout.addWidget(self.kalman_checkbox)
        self.raw_video_checkbox = QCheckBox("Show Camera Background")
        self.raw_video_checkbox.setToolTip("Camera background under overlays. Turn off Inference for a raw camera-only preview.")
        self.raw_video_checkbox.setChecked(True)
        self.raw_video_checkbox.toggled.connect(self.on_raw_video_toggled)
        display_layout.addWidget(self.raw_video_checkbox, 2, 0, 1, 2)
        self.show_3d_checkbox = QCheckBox("Show 3D")
        self.show_3d_checkbox.setChecked(False)
        self.show_3d_checkbox.toggled.connect(self.on_show_3d_toggled)
        preview_row.addWidget(self.show_3d_checkbox)

        # ---- 3D View Toggles ----
        from handtrack.applications._metric_view import select_fixed_view, select_interactive_view
        views_3d_group = QGroupBox("3D Views")
        self.views_3d_group = views_3d_group
        views_3d_layout = QGridLayout(views_3d_group)
        views_3d_layout.setContentsMargins(4, 4, 4, 4)

        self.cb_3d_top = QCheckBox("Top")
        self.cb_3d_top.setChecked(self.show_3d_top)
        self.cb_3d_top.toggled.connect(lambda checked: select_fixed_view(self, "show_3d_top", checked))
        views_3d_layout.addWidget(self.cb_3d_top, 0, 0)

        self.cb_3d_front = QCheckBox("Front")
        self.cb_3d_front.setChecked(self.show_3d_front)
        self.cb_3d_front.toggled.connect(lambda checked: select_fixed_view(self, "show_3d_front", checked))
        views_3d_layout.addWidget(self.cb_3d_front, 0, 1)

        self.cb_3d_side = QCheckBox("Side")
        self.cb_3d_side.setChecked(self.show_3d_side)
        self.cb_3d_side.toggled.connect(lambda checked: select_fixed_view(self, "show_3d_side", checked))
        views_3d_layout.addWidget(self.cb_3d_side, 0, 2)

        self.cb_3d_iso = QCheckBox("Iso")
        self.cb_3d_iso.setChecked(self.show_3d_iso)
        self.cb_3d_iso.toggled.connect(lambda checked: select_fixed_view(self, "show_3d_iso", checked))
        views_3d_layout.addWidget(self.cb_3d_iso, 1, 0)

        self.cb_3d_palm = QCheckBox("Palm")
        self.cb_3d_palm.setChecked(self.show_3d_palm)
        self.cb_3d_palm.toggled.connect(lambda checked: select_fixed_view(self, "show_3d_palm", checked))
        views_3d_layout.addWidget(self.cb_3d_palm, 1, 1)

        self.interactive_3d_checkbox = QCheckBox("Interactive 3D")
        self.interactive_3d_checkbox.setChecked(True)
        self.view_3d_panel.set_interactive(True)
        self.interactive_3d_checkbox.setToolTip("Orbit, pan, and zoom the calibrated workspace in metres.")
        self.interactive_3d_checkbox.toggled.connect(lambda checked: select_interactive_view(self, checked))
        display_layout.addWidget(self.interactive_3d_checkbox, 3, 0, 1, 2)
        display_layout.addWidget(views_3d_group, 4, 0, 1, 2)
        # ---- Splay Calibration ----
        splay_group = QGroupBox("Splay")
        splay_layout = QVBoxLayout(splay_group)
        splay_layout.setSpacing(3)
        self.splay_calib_btn = QPushButton("Set Splay Reference")
        self.splay_calib_btn.setToolTip(
            "Hold the desired reference pose, then click to capture projected MCP-to-tip reference vectors."
        )
        self.splay_calib_btn.clicked.connect(self.calibrate_splay_bias)
        splay_layout.addWidget(self.splay_calib_btn)
        self.splay_bias_label = QLabel("Reference — not set")
        self.splay_bias_label.setStyleSheet("color: #aaa;")
        splay_layout.addWidget(self.splay_bias_label)
        self.splay_vf_checkbox = QCheckBox("Show projected v_f")
        self.splay_vf_checkbox.setChecked(self.show_splay_vf_vectors)
        self.splay_vf_checkbox.toggled.connect(
            lambda c: setattr(self, "show_splay_vf_vectors", c)
        )
        splay_layout.addWidget(self.splay_vf_checkbox)
        self.splay_calib_btn.setEnabled(self.calc_splay)
        self.splay_vf_checkbox.setEnabled(self.calc_splay)
        if not self.calc_splay:
            self.splay_bias_label.setText("Disabled (--calc_splay false)")
        # ---- Smoothing / Jitter ----
        smooth_group = QGroupBox("Smoothing")
        self.smoothing_group = smooth_group
        smooth_layout = QVBoxLayout(smooth_group)
        smooth_layout.setSpacing(3)

        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method"))
        self.smooth_method_combo = QComboBox()
        self.smooth_method_combo.addItem("Kalman (adaptive)", "kalman")
        self.smooth_method_combo.addItem("EMA (low-latency)", "ema")
        idx = self.smooth_method_combo.findData(self.smoothing_method)
        self.smooth_method_combo.setCurrentIndex(max(idx, 0))
        self.smooth_method_combo.currentIndexChanged.connect(
            self.on_smoothing_method_changed
        )
        method_row.addWidget(self.smooth_method_combo)
        smooth_layout.addLayout(method_row)

        self.kalman_fields = QWidget()
        kalman_grid = QGridLayout(self.kalman_fields)
        kalman_grid.setContentsMargins(0, 0, 0, 0)
        kalman_grid.setSpacing(2)
        kalman_grid.addWidget(QLabel("3D Proc"), 0, 0)
        self.k3d_p = QDoubleSpinBox()
        self.k3d_p.setDecimals(6)
        self.k3d_p.setRange(1e-6, 1.0)
        self.k3d_p.setSingleStep(1e-4)
        self.k3d_p.setValue(self.kalman_3d_process_noise)
        self.k3d_p.valueChanged.connect(self.on_kalman_params_changed)
        kalman_grid.addWidget(self.k3d_p, 0, 1)
        kalman_grid.addWidget(QLabel("3D Meas"), 1, 0)
        self.k3d_m = QDoubleSpinBox()
        self.k3d_m.setDecimals(6)
        self.k3d_m.setRange(1e-6, 1.0)
        self.k3d_m.setSingleStep(1e-4)
        self.k3d_m.setValue(self.kalman_3d_measurement_noise)
        self.k3d_m.valueChanged.connect(self.on_kalman_params_changed)
        kalman_grid.addWidget(self.k3d_m, 1, 1)
        kalman_grid.addWidget(QLabel("Ang Proc"), 2, 0)
        self.k1d_p = QDoubleSpinBox()
        self.k1d_p.setDecimals(6)
        self.k1d_p.setRange(1e-6, 10.0)
        self.k1d_p.setSingleStep(1e-3)
        self.k1d_p.setValue(self.kalman_1d_process_noise)
        self.k1d_p.valueChanged.connect(self.on_kalman_params_changed)
        kalman_grid.addWidget(self.k1d_p, 2, 1)
        kalman_grid.addWidget(QLabel("Ang Meas"), 3, 0)
        self.k1d_m = QDoubleSpinBox()
        self.k1d_m.setDecimals(6)
        self.k1d_m.setRange(1e-6, 100.0)
        self.k1d_m.setSingleStep(1e-2)
        self.k1d_m.setValue(self.kalman_1d_measurement_noise)
        self.k1d_m.valueChanged.connect(self.on_kalman_params_changed)
        kalman_grid.addWidget(self.k1d_m, 3, 1)
        smooth_layout.addWidget(self.kalman_fields)

        self.ema_fields = QWidget()
        ema_grid = QGridLayout(self.ema_fields)
        ema_grid.setContentsMargins(0, 0, 0, 0)
        ema_grid.setSpacing(2)
        ema_grid.addWidget(QLabel("EMA 3D α"), 0, 0)
        self.ema3d_alpha_spin = QDoubleSpinBox()
        self.ema3d_alpha_spin.setDecimals(3)
        self.ema3d_alpha_spin.setRange(0.01, 1.0)
        self.ema3d_alpha_spin.setSingleStep(0.01)
        self.ema3d_alpha_spin.setValue(self.ema_3d_alpha)
        self.ema3d_alpha_spin.valueChanged.connect(self.on_ema_params_changed)
        ema_grid.addWidget(self.ema3d_alpha_spin, 0, 1)

        ema_grid.addWidget(QLabel("EMA Ang α"), 1, 0)
        self.ema1d_alpha_spin = QDoubleSpinBox()
        self.ema1d_alpha_spin.setDecimals(3)
        self.ema1d_alpha_spin.setRange(0.01, 1.0)
        self.ema1d_alpha_spin.setSingleStep(0.01)
        self.ema1d_alpha_spin.setValue(self.ema_1d_alpha)
        self.ema1d_alpha_spin.valueChanged.connect(self.on_ema_params_changed)
        ema_grid.addWidget(self.ema1d_alpha_spin, 1, 1)
        smooth_layout.addWidget(self.ema_fields)
        self.jitter_label = QLabel("Jitter: N/A")
        self.jitter_label.setStyleSheet("color: #aaa;")
        smooth_layout.addWidget(self.jitter_label)
        self.overlay_checkbox = QCheckBox("Overlay raw vs filtered")
        self.overlay_checkbox.toggled.connect(self.on_overlay_toggled)
        smooth_layout.addWidget(self.overlay_checkbox)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.kalman_reset_btn = QPushButton("Reset")
        self.kalman_reset_btn.clicked.connect(self.on_kalman_reset)
        self.kalman_save_btn = QPushButton("Save")
        self.kalman_save_btn.clicked.connect(self.on_kalman_save)
        btn_row.addWidget(self.kalman_reset_btn)
        btn_row.addWidget(self.kalman_save_btn)
        smooth_layout.addLayout(btn_row)
        self._set_smoothing_ui_state()
        # ---- UDP Broadcasting ----
        udp_group = QGroupBox("UDP Broadcasting")
        udp_layout = QVBoxLayout(udp_group)
        self.udp_checkbox = QCheckBox("Broadcast over UDP/LSL")
        self.udp_checkbox.setChecked(True)  # Auto-enable on startup
        self.udp_checkbox.toggled.connect(self.on_udp_toggled)
        udp_layout.addWidget(self.udp_checkbox)
        self.lsl_clock_checkbox = QCheckBox("Use LSL clock")
        self.lsl_clock_checkbox.setChecked(True)
        self.lsl_clock_checkbox.toggled.connect(self.on_lsl_clock_toggled)
        self.lsl_clock_checkbox.setEnabled(HAS_LSL_CLOCK)
        udp_layout.addWidget(self.lsl_clock_checkbox)
        hand_pref_row = QHBoxLayout()
        hand_pref_label = QLabel("Broadcast Hand")
        self.hand_pref_combo = QComboBox()
        from handtrack.applications._dashboard_modes import BOTH_HANDS, SINGLE_HAND_AS_RIGHT

        self.hand_pref_combo.addItems(["Any", "Left", "Right", BOTH_HANDS, SINGLE_HAND_AS_RIGHT])
        self.hand_pref_combo.setToolTip("Both hands tracks left and right separately in MediaPipe. "
                                        "Use Single hand as Right for a single right hand. "
                                        "It sends one calibrated hand as Right regardless of the detected label.")
        self.hand_pref_combo.setCurrentText(self.hand_preference)
        self.hand_pref_combo.currentTextChanged.connect(self.on_hand_pref_changed)
        hand_pref_row.addWidget(hand_pref_label)
        hand_pref_row.addWidget(self.hand_pref_combo)
        processing_layout.addLayout(hand_pref_row)
        self.remap_checkbox = QCheckBox("Remap hand to slot 0")
        self.remap_checkbox.setChecked(True)
        self.remap_checkbox.toggled.connect(self.on_remap_toggled)
        udp_layout.addWidget(self.remap_checkbox)
        ports_info = QLabel(
            f"Landmarks: {UDP_PORT_LANDMARKS}\nAngles: {UDP_PORT_ANGLES}"
        )
        ports_info.setStyleSheet("color: #aaa; ")
        udp_layout.addWidget(ports_info)
        self.lsl_info = QLabel("LSL: landmarks and joint angles")
        self.lsl_info.setToolTip("Stream names: StereoHandTracker_Landmarks / StereoHandTracker_Angles")
        self.lsl_info.setWordWrap(True)
        self.lsl_info.setStyleSheet("color: #aaa; ")
        udp_layout.addWidget(self.lsl_info)
        self.udp_status = QLabel("Broadcasting: Disabled")
        self.udp_status.setStyleSheet("color: #888;")
        udp_layout.addWidget(self.udp_status)
        add_view_visibility_buttons(preview_layout, self)
        self._dashboard_modes.add_device_control(processing_layout)
        for group in (tracking, preview, trial):
            panel.live_layout.addWidget(group)
        from handtrack.applications._workspace_origin_qt import WorkspaceOriginControls
        from unity_hand_tracking.optitrack_cam_py import calibration as board_module

        camera_layout.addWidget(WorkspaceOriginControls(self, CALIBRATION_FILE, board_module))
        panel.add_section("Cameras and calibration", camera_group)
        panel.add_section("IR illumination", self.illumination_panel)
        panel.add_section("Inference and smoothing", processing_group, smooth_group, splay_group)
        panel.add_section("Recording and sync", self.sync_settings)
        panel.add_section("Streaming", udp_group)
        panel.add_section("Display", display_group)
        panel.add_section("Diagnostics", diagnostics)
        return panel

    def setup_timer(self):
        """Setup the frame update timer."""
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    # ------------------------------------------------------------------ #
    # Exposure callbacks
    # ------------------------------------------------------------------ #
    def _on_exposure_changed(self, cam_index, value):
        """Called when an individual camera exposure spinbox changes."""
        if self.tracker and cam_index < self.num_cameras:
            try:
                self.tracker.set_exposure(cam_index, value)
            except (RuntimeError, ValueError, OSError) as exc:
                self.camera_info_label.setToolTip(f"Camera {cam_index} exposure: {exc}")
                return
            print(f"[GUI] Camera {cam_index} exposure -> {value}")

    def _on_apply_all_exposure(self):
        """Set all camera exposure spinboxes to the 'Set all' value."""
        val = self.exposure_all_spin.value()
        for spin in self.exposure_spinboxes:
            spin.setValue(val)  # triggers _on_exposure_changed per camera

    def _set_auto_exposure(self, enabled):
        manager = self._capture_manager()
        if manager is not None:
            manager.auto_exposure = enabled

    def _refresh_exposure_values(self):
        manager = self._capture_manager()
        if manager is None:
            return
        for worker, spin in zip(getattr(manager, "workers", ()), self.exposure_spinboxes):
            exposure = getattr(worker, "capture_settings", {}).get("exposure")
            if exposure is not None and spin.value() != exposure:
                blocked = spin.blockSignals(True)
                spin.setValue(exposure)
                spin.blockSignals(blocked)

    def _on_cam_enabled_toggled(self, cam_index, checked):
        """Called when a per-camera triangulation checkbox changes."""
        if checked:
            self.enabled_cameras.add(cam_index)
        else:
            self.enabled_cameras.discard(cam_index)
        # Push to tracker
        if self.tracker:
            self.tracker.set_enabled_cameras(set(self.enabled_cameras))
        active = sorted(self.enabled_cameras)
        print(f"[GUI] Triangulation cameras: {active}")

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    def _set_smoothing_ui_state(self):
        is_kalman = self.smoothing_method == "kalman"
        self.kalman_fields.setVisible(is_kalman)
        self.ema_fields.setVisible(not is_kalman)

    def on_smoothing_method_changed(self, _index):
        self.smoothing_method = self.smooth_method_combo.currentData()
        if self.smoothing_method not in ("kalman", "ema"):
            self.smoothing_method = "kalman"
        self._set_smoothing_ui_state()
        if self.apply_kalman:
            self.reset_kalman_filters()

    def on_kalman_toggled(self, checked):
        self.apply_kalman = checked
        if checked:
            self.reset_kalman_filters()

    def on_udp_toggled(self, checked):
        self.udp_enabled = checked
        if checked:
            self.start_udp_broadcast()
        else:
            self.stop_udp_broadcast()

    def on_lsl_clock_toggled(self, checked):
        self.use_lsl_clock = checked and HAS_LSL_CLOCK

    def on_hand_pref_changed(self, value):
        was_using_regions = self._dashboard_modes.uses_regions
        self.hand_preference = value
        if was_using_regions != self._dashboard_modes.uses_regions:
            self._dashboard_modes.changed()

    def on_remap_toggled(self, checked):
        self.remap_selected_hand = checked

    def on_raw_video_toggled(self, checked):
        self.show_raw_video = checked

    def _on_camera_preview_toggled(self, enabled):
        self.video_grid.setVisible(enabled)
        self.raw_video_checkbox.setEnabled(enabled)
        self._wilor_draw_cache.clear()
        for label in self.video_labels:
            label.clear()
        manager = self._capture_manager()
        recorder = getattr(manager, 'recorder', None)
        if recorder is not None:
            recorder.event('camera_preview_changed', enabled=bool(enabled))

    def _capture_manager(self):
        if self._wilor_session is not None:
            return self._wilor_session.capture_manager()
        return getattr(self.tracker, "cam_mgr", None) if self.tracker is not None else None

    def _on_inference_toggled(self, enabled):
        self.landmark_panel.invalidate("Waiting for inference" if enabled else "Inference off", clear_observations=True)
        self._inference_error = None
        if self._proc_thread is not None:
            self._proc_thread.set_inference_enabled(enabled and not self._dashboard_modes.uses_regions)
        if self._wilor_session is not None:
            self._wilor_session.set_inference_enabled(enabled)
        manager = self._capture_manager()
        if manager is not None:
            manager.inference_enabled = bool(enabled)
        self.reset_kalman_filters()
        self.hands_label.setText("Hands: --")
        self.tracked_hand_label.setText("Inference off" if not enabled else "Waiting for inference")
        self._wilor_draw_cache.clear()
        self._wilor_3d_key = None
        if not enabled:
            self.update_3d_view([], [])
        else:
            self._dashboard_modes.error = None
        self._dashboard_modes.apply()

    def _show_ttl_status(self, status, *, finished=False):
        if status is None:
            self.ttl_status.setText("TTL recording off")
            return
        counts = f"{status['edges']} edges"
        if status["error"]:
            self.ttl_status.setText(f"TTL input error ({counts} saved): {status['error']}")
            return
        if status["malformed"] or status["missing_sequences"] or status["sequence_discontinuities"]:
            counts += (f" · {status['malformed']} malformed · {status['missing_sequences']} missing"
                       f" · {status['sequence_discontinuities']} sequence discontinuities")
        self.ttl_status.setText(f"TTL {status['port']} · {counts}" + (" saved" if finished else ""))

    def _toggle_recording(self, *, directory=None):
        manager = self._capture_manager()
        if manager is None:
            return
        try:
            if manager.recorder is not None:
                self._begin_recording_stop(manager)
            else:
                issue = self._recording_sync_issue(manager)
                if issue:
                    raise RuntimeError(issue)
                name = self.trial_name_edit.text().strip()
                remote = None
                if self.nexus_network_checkbox.isChecked():
                    from mavis_track._nexus_remote import NexusRemote
                    remote = NexusRemote(self.nexus_address_edit.text().strip(), self.nexus_port_spin.value())
                    remote.validate_name(name)
                if directory is None:
                    parent = self.record_directory_edit.text().strip() or self._choose_record_directory()
                    if not parent:
                        return
                    directory = trial_directory(parent, name)
                calibration_path = getattr(self._wilor_session, 'calibration_path', None) or CALIBRATION_FILE
                ttl_port = self.ttl_port_edit.text().strip() if self.ttl_checkbox.isChecked() else None
                if ttl_port == "":
                    raise ValueError("Enter the TTL bridge serial port in Settings → Recording and sync")
                manager.start_recording(directory, nominal_fps=self.record_fps.value(), trial_name=name,
                                        calibration_path=calibration_path,
                                        codec=self.record_codec_combo.currentData(),
                                        ttl_port=ttl_port,
                                        session_metadata=dict(nexus_trial_name=name, inference_model=self.inference_model,
                                                              camera_preview_enabled=self.camera_preview_checkbox.isChecked(),
                                                              nexus_trigger='UDP requests' if remote else 'external device',
                                                              nexus_address=remote.address if remote else None,
                                                              nexus_port=remote.port if remote else None))
                self._nexus_remote, self._nexus_trial, self._nexus_error = remote, name, None
                self._active_recording = manager.recorder
                self.local_udp.start_outgoing(manager.recorder)
                if remote is not None:
                    self._send_nexus_request(manager.recorder, 'start')
                self.record_status.setText("Recording")
                self.record_status.setToolTip(str(directory))
        except Exception as exc:
            self.record_status.setText(f"Recording error: {exc}")
        self._update_capture_controls()

    def _choose_record_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select recording parent folder",
                                                     self.record_directory_edit.text())
        if directory:
            self.record_directory_edit.setText(directory)
        return directory

    def _begin_recording_stop(self, manager):
        if self._record_stop_thread is not None:
            return
        self._record_stop_recording = manager.recorder
        self.local_udp.outgoing.stop()
        if self._nexus_remote is not None:
            self._send_nexus_request(manager.recorder, 'stop')
            self._nexus_remote = None
        self._record_stop_error = None
        def finish():
            try:
                manager.stop_recording()
            except Exception as exc:
                self._record_stop_error = str(exc)
        self._record_stop_thread = threading.Thread(target=finish, name="stop-recording", daemon=True)
        self._record_stop_thread.start()

    def _send_nexus_request(self, recorder, action):
        try:
            result = self._nexus_remote.send(action, self._nexus_trial)
        except Exception as exc:
            self._nexus_error = str(exc)
            result = dict(action=action, status='send_failed', error=str(exc))
        try:
            recorder.control_event('nexus_capture_request', **result)
        except Exception as exc:
            self._nexus_error = f"Could not log Nexus request: {exc}"

    def _apply_sync_preset(self):
        manager = self._capture_manager()
        if manager is None:
            return
        try:
            preset = self.sync_preset_combo.currentData()
            manager.configure_sync_preset(preset)
            manager.configure_exposure_output()
            self._startup_sync_error = None
            self._startup_sync_pending = False
            self.record_fps.setValue(50)
            self._on_inference_toggled(self.inference_checkbox.isChecked())
            self.sync_action_status.setText(
                "Applied: external, rising edge, divider 1, offset 0 µs.\n"
                "Expected: Vicon 50 Hz pulses. Signal lock is not measured."
                if preset == "vicon_external_50hz" else
                "Applied: internal generator 50 Hz, offset 0 µs. Cameras free run.")
        except Exception as exc:
            self._startup_sync_error = str(exc)
            self.sync_action_status.setText(f"Sync change failed: {exc}")
        self._update_capture_controls()

    def _apply_startup_sync(self):
        self._startup_sync_error = None
        self._startup_sync_pending = False
        manager = self._capture_manager()
        if manager is None or not hasattr(manager, 'configure_sync_preset'):
            self.sync_action_status.setText("Automatic sync setup unavailable for this camera backend.")
            return
        try:
            manager.configure_sync_preset(self.sync_preset_combo.currentData())
            self.record_fps.setValue(50)
            manager.configure_exposure_output()
            self.sync_action_status.setText(
                "Applied at startup: " + self.sync_preset_combo.currentText() +
                "; External Sync Out = active-high exposure timing.")
        except Exception as exc:
            self._startup_sync_error = str(exc)
            self._startup_sync_pending = True
            self._sync_retry_after = time.perf_counter() + 2
            self.sync_action_status.setText(f"Startup sync setup failed; check settings before recording: {exc}")

    def _recording_sync_issue(self, manager):
        if self._startup_sync_error:
            return self._startup_sync_error
        check = getattr(manager, 'recording_sync_issue', None)
        return check() if check is not None else None

    def _apply_exposure_output(self):
        manager = self._capture_manager()
        if manager is None:
            return
        try:
            manager.configure_exposure_output()
            self.sync_action_status.setText("External Sync Out: active-high exposure timing. Input mode preserved.")
        except Exception as exc:
            self.sync_action_status.setText(f"Exposure output change failed: {exc}")
        self._update_capture_controls()

    def _update_capture_controls(self):
        manager = self._capture_manager()
        self.local_udp.outgoing.set_busy(getattr(manager, "recorder", None) is not None
                                  or self._record_stop_thread is not None)
        sync = manager.get_sync_status() if manager is not None and hasattr(manager, "get_sync_status") else {}
        if (self._startup_sync_pending and sync.get('available') and
                getattr(manager, 'recorder', None) is None and self._record_stop_thread is None and
                time.perf_counter() >= self._sync_retry_after):
            self._apply_startup_sync()
        can_configure = bool(sync.get("available") and sync.get("configurable") and self.is_running
                             and getattr(manager, "recorder", None) is None
                             and self._record_stop_thread is None)
        self.sync_apply_btn.setEnabled(can_configure)
        self.sync_preset_combo.setEnabled(can_configure)
        self.exposure_output_btn.setEnabled(bool(sync.get('exposure_output_configurable') and can_configure))
        if self._record_stop_thread is not None:
            if self._record_stop_thread.is_alive():
                self.record_btn.setEnabled(False)
                self.record_btn.setText("Finishing…")
                return
            self._record_stop_thread.join(timeout=0)
            self._record_stop_thread = None
            recording = self._record_stop_recording
            status = recording.status()
            self.record_status.setText("Recording error — see details" if self._record_stop_error else
                                      f"Saved · {status['written']} frames · {status['dropped']} queue drops")
            self.record_status.setToolTip(f"{recording.directory}\n{self._record_stop_error or status}")
            self._show_ttl_status(status.get("ttl"), finished=True)
            self._active_recording = None
            if not self._record_stop_error and not status.get("error"):
                StudioModeBar.recording_finished(self, recording.directory)
            if self._nexus_error:
                self.record_status.setText("Saved video · Nexus trigger error — see log")
                self.record_status.setToolTip(self.record_status.toolTip()+'\n'+self._nexus_error)
            if self._stop_after_recording:
                self._stop_after_recording = False
                if manager is not None and manager.recorder is not None:
                    self._closing_capture = self._closing_wilor = False
                else:
                    self.stop_tracking()
                    if self._closing_capture and self._wilor_session is None:
                        self.window().close()
                    return
        self.record_btn.setEnabled(manager is not None and self.is_running)
        recorder = getattr(manager, "recorder", None)
        for field in (self.trial_name_edit, self.record_directory_edit, self.record_directory_btn):
            field.setEnabled(recorder is None and self._record_stop_thread is None)
        for field in (self.nexus_network_checkbox, self.nexus_address_edit, self.nexus_port_spin):
            field.setEnabled(recorder is None and self._record_stop_thread is None)
        self.record_btn.setText("Stop Recording" if recorder is not None else "Start Recording")
        issue = self._recording_sync_issue(manager) if manager is not None and self.is_running else None
        if issue and recorder is None:
            self.record_btn.setEnabled(False)
            self.record_status.setText('Recording unavailable: ' + issue)
            self.record_status.setToolTip(issue)
        self.record_fps.setEnabled(recorder is None)
        self.record_codec_combo.setEnabled(recorder is None)
        self.ttl_checkbox.setEnabled(recorder is None)
        self.ttl_port_edit.setEnabled(recorder is None)
        if recorder is not None:
            status = recorder.status()
            self._show_ttl_status(status.get("ttl"))
            problems = status['dropped'] + status.get('sdk_missing', 0) + status.get('sdk_discontinuities', 0)
            self.record_status.setText("Recording error — see details" if status['error'] else
                                      f"REC · {status['written']} frames · " + ("gap/drop warning" if problems else "OK"))
            self.record_status.setToolTip(f"{recorder.directory}\n{status}")
            if issue:
                self.record_status.setText('REC · sync warning — see details')
                self.record_status.setToolTip(self.record_status.toolTip() + '\n' + issue)
            if self._nexus_remote is not None:
                self.record_status.setToolTip(self.record_status.toolTip()+'\nNexus UDP start sent; capture unconfirmed.')
            if self._nexus_error:
                self.record_status.setText("REC · Nexus trigger error — see details")
                self.record_status.setToolTip(self.record_status.toolTip() + '\n' + self._nexus_error)
            failures = [f"Camera {worker.index}: {worker.error}" for worker in manager.workers
                        if getattr(worker, "error", "")]
            if failures:
                self.record_status.setText("REC · camera error — see details")
                self.record_status.setToolTip(self.record_status.toolTip() + "\n" + "\n".join(failures))
            elif manager.workers and all(hasattr(worker, 'frame_timestamp') for worker in manager.workers):
                fresh = sum(worker.frame_timestamp is not None and
                            time.perf_counter()-worker.frame_timestamp < .25 for worker in manager.workers)
                if fresh == 0 and not self._nexus_error and not status['error']:
                    self.record_status.setText("REC armed · waiting for camera frames")
                elif fresh < len(manager.workers) and not self._nexus_error and not status['error']:
                    self.record_status.setText("REC · camera stall — see log")
            if ttl := status.get("ttl"):
                if ttl["error"] or ttl["malformed"] or ttl["missing_sequences"] or ttl["sequence_discontinuities"]:
                    self.record_status.setText(self.record_status.text() + " · TTL warning")
                else:
                    self.record_status.setText(self.record_status.text() + f" · TTL {ttl['edges']} edges")
        if manager is not None and hasattr(manager, "get_sync_status"):
            status = manager.get_sync_status()
            if status.get("available"):
                sources = {0: "internal", 2: "external", 3: "external rising", 4: "external falling",
                           5: "external high gate", 6: "external low gate", 7: "USB"}
                source = sources.get(status.get("input_source"), str(status.get("input_source")))
                triggers = {2: "either edge", 3: "rising", 4: "falling", 5: "high gate", 6: "low gate"}
                self.sync_status.setText(f"{status.get('device_name') or 'OptiHub 2'} | source: {source} | "
                                         f"trigger: {triggers.get(status.get('input_trigger'), '--')} | "
                                         f"divider: {status.get('input_divider')}\nInput pulses/level: unavailable (SDK)")
                camera_status = status.get("cameras", [])
                rates = [f"Cam {c['camera_index']}: {c['observed_rate_hz']:.1f} Hz"
                         for c in camera_status if c.get('observed_rate_hz') is not None]
                if rates:
                    self.sync_status.setText(self.sync_status.text() + '\nObserved: ' + ', '.join(rates))
                if status.get("input_source") in (2, 3, 4, 5, 6) and camera_status and not any(
                        camera.get("last_frame_host_monotonic") is not None and
                        time.perf_counter() - camera["last_frame_host_monotonic"] < .25
                        for camera in camera_status):
                    self.sync_status.setText(self.sync_status.text() + "\nNo fresh camera frames; check Vicon pulses.")
            else:
                self.sync_status.setText(f"Sync unavailable: {status.get('reason', 'No hub detected')}")

    def _display_raw_cameras(self, snapshots):
        preview = self.camera_preview_checkbox.isChecked()
        if not preview:
            snapshots = ()
        for (frame, _), label in zip(snapshots, self.video_labels):
            if frame is None:
                label.clear()
                label.setText("Waiting for camera frames")
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
            label.setPixmap(QPixmap.fromImage(image))
            self.video_grid.set_image_aspect(width / height)
        self.hands_label.setText("Hands: -- (inference off)")
        self.fps_label.setText("Inference: off")
        self.frame_label.setText("Frames: live preview" if preview else "Camera preview hidden")
        self.timing_label.setText("Live cameras; inference off" if preview else
                                  "Cameras running; preview hidden; inference off")
        self.status_label.setText("Status: Cameras running; inference off")
        if self._inference_error:
            self.status_label.setText(f"Inference unavailable: {self._inference_error}; cameras remain running")

    def on_show_3d_toggled(self, checked):
        if checked and not self.show_3d_checkbox.isEnabled():
            self.show_3d_checkbox.setChecked(False)
            return
        self.show_3d_view = checked
        if checked:
            self.analysis_tabs.setCurrentIndex(0)
        self.view_3d_panel.setVisible(checked)
        if checked:
            self.view_3d_panel.redraw(self.update_3d_view)
        self._queue_display_refresh()

    def on_overlay_toggled(self, checked):
        self.show_raw_filtered_overlay = checked

    def on_mp_params_changed(self):
        if hasattr(self, "_dashboard_modes") and self.tracker:
            self._dashboard_modes.apply()
        if self.tracker:
            if self._proc_thread is not None:
                self._proc_thread.request_params(self.min_det_spin.value(), self.min_track_spin.value())
            else:
                self.tracker.update_mp_params(self.min_det_spin.value(), self.min_track_spin.value())

    def on_occlusion_changed(self):
        if self.tracker:
            self.tracker.max_reprojection_error = self.occlusion_spin.value()

    def on_kalman_params_changed(self):
        self.kalman_3d_process_noise = float(self.k3d_p.value())
        self.kalman_3d_measurement_noise = float(self.k3d_m.value())
        self.kalman_1d_process_noise = float(self.k1d_p.value())
        self.kalman_1d_measurement_noise = float(self.k1d_m.value())
        if self.apply_kalman:
            self.reset_kalman_filters()

    def on_ema_params_changed(self):
        self.ema_3d_alpha = float(self.ema3d_alpha_spin.value())
        self.ema_1d_alpha = float(self.ema1d_alpha_spin.value())
        if self.apply_kalman and self.smoothing_method == "ema":
            self.reset_kalman_filters()

    def on_kalman_reset(self):
        self.k3d_p.setValue(KALMAN_3D_PROCESS_NOISE)
        self.k3d_m.setValue(KALMAN_3D_MEASUREMENT_NOISE)
        self.k1d_p.setValue(KALMAN_1D_PROCESS_NOISE)
        self.k1d_m.setValue(KALMAN_1D_MEASUREMENT_NOISE)
        self.ema3d_alpha_spin.setValue(EMA_3D_ALPHA)
        self.ema1d_alpha_spin.setValue(EMA_1D_ALPHA)
        self.on_kalman_params_changed()

    def on_kalman_save(self):
        try:
            config_path = os.path.join(os.path.dirname(__file__), "config.py")
            with open(config_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            def replace_value(key, value):
                for i, line in enumerate(lines):
                    if line.strip().startswith(f"{key} ="):
                        lines[i] = f"{key} = {value}\n"

            replace_value("KALMAN_3D_PROCESS_NOISE", self.kalman_3d_process_noise)
            replace_value(
                "KALMAN_3D_MEASUREMENT_NOISE", self.kalman_3d_measurement_noise
            )
            replace_value("KALMAN_1D_PROCESS_NOISE", self.kalman_1d_process_noise)
            replace_value(
                "KALMAN_1D_MEASUREMENT_NOISE", self.kalman_1d_measurement_noise
            )
            replace_value("SMOOTHING_METHOD", f'"{self.smoothing_method}"')
            replace_value("EMA_3D_ALPHA", self.ema_3d_alpha)
            replace_value("EMA_1D_ALPHA", self.ema_1d_alpha)
            with open(config_path, "w", encoding="utf-8") as f:
                f.writelines(lines)
            self.status_label.setText("Status: Saved smoothing params")
        except Exception as exc:
            self.status_label.setText(f"Status: Save failed - {exc}")

    def reset_kalman_filters(self):
        """Reset smoothing filters for landmarks and angles."""
        landmark_factory, angle_factory = build_smoother_factories(
            method=self.smoothing_method,
            kalman_3d_process_noise=self.kalman_3d_process_noise,
            kalman_3d_measurement_noise=self.kalman_3d_measurement_noise,
            kalman_1d_process_noise=self.kalman_1d_process_noise,
            kalman_1d_measurement_noise=self.kalman_1d_measurement_noise,
            ema_3d_alpha=self.ema_3d_alpha,
            ema_1d_alpha=self.ema_1d_alpha,
        )

        self.kalman_filters = [
            [landmark_factory() for _ in range(NUM_LANDMARKS)]
            for _ in range(self.max_hands)
        ]
        self.angle_kalman_filters = [
            {name: angle_factory() for name in ANGLE_NAMES}
            for _ in range(self.max_hands)
        ]
        self._wilor_smoother = WiLoRLandmarkSmoother(landmark_factory)
        self._wilor_smoothing_packet = None
        self._wilor_smoothed_hands = {}

    # ------------------------------------------------------------------ #
    # Broadcasting
    # ------------------------------------------------------------------ #
    def start_udp_broadcast(self):
        """Initialize broadcaster (UDP + LSL)."""
        try:
            self.broadcaster = UDPBroadcaster(
                self.udp_ip, self.udp_port_landmarks, self.udp_port_angles
            )
            self.lsl_broadcaster = LSLBroadcaster(
                stream_name="StereoHandTracker", include_splay=self.calc_splay
            )
            self.udp_status.setText("Broadcasting: Active (UDP+LSL)")
            self.udp_status.setStyleSheet("color: #44ff44;")
            # Print LSL stream info
            print("\n" + "=" * 70)
            print("LSL STREAM INFORMATION")
            print("=" * 70)
            print("Landmarks Stream: StereoHandTracker_Landmarks")
            print("  - Type: MOCAP")
            print("  - Channels: 126 (2 hands × 21 landmarks × 3 coords)")
            print("  - Format: float32")
            print("  - Sample Rate: Irregular (0 Hz)")
            print("\nAngles Stream: StereoHandTracker_Angles")
            print("  - Type: MOCAP")
            angle_keys = getattr(self.lsl_broadcaster, "angle_keys", ANGLE_NAMES)
            print(
                f"  - Channels: {2 * len(angle_keys)} (2 hands × {len(angle_keys)} angles)"
            )
            print("  - Format: float32")
            print("  - Sample Rate: Irregular (0 Hz)")
            print(f"  - Angle Names: {angle_keys}")
            print("=" * 70 + "\n")
            self._debug_stream_logged = False
        except Exception as e:
            print(f"Error initializing broadcasters: {e}")
            self.udp_enabled = False
            self.udp_checkbox.setChecked(False)
            self.udp_status.setText(f"Error: {str(e)}")
            self.udp_status.setStyleSheet("color: #ff4444;")

    def stop_udp_broadcast(self):
        """Close broadcasters."""
        if self.broadcaster:
            self.broadcaster.close()
            self.broadcaster = None
        if self.lsl_broadcaster:
            self.lsl_broadcaster.close()
        self.lsl_broadcaster = None
        self.udp_status.setText("Broadcasting: Disabled")
        self.udp_status.setStyleSheet("color: #888;")

    def broadcast_landmarks(self, frame_landmarks, num_hands):
        if not (self.broadcaster or self.lsl_broadcaster):
            return
        hands_data = []
        for hand_idx, landmarks in enumerate(frame_landmarks):
            hands_data.append({"hand_index": hand_idx, "landmarks": landmarks.tolist()})

        # Debug: Print example packet once
        if not self._debug_stream_logged and hands_data:
            print("\n" + "=" * 70)
            print("EXAMPLE LANDMARK PACKET")
            print("=" * 70)
            print(f"Frame: {self.frame_count}")
            print(f"Timestamp: {self._broadcast_time():.6f}")
            print(f"Number of hands: {len(hands_data)}")
            for hand in hands_data:
                print(f"\n  Hand {hand['hand_index']}:")
                landmarks = hand["landmarks"]
                print(f"    Total landmarks: {len(landmarks)}")
                print("    First 3 landmarks (wrist, thumb_cmc, thumb_mcp):")
                for i in range(min(3, len(landmarks))):
                    print(
                        f"      L{i}: [{landmarks[i][0]:.4f}, {landmarks[i][1]:.4f}, {landmarks[i][2]:.4f}]"
                    )
            print("=" * 70 + "\n")

        if self.broadcaster:
            self.broadcaster.send_landmarks(
                self.frame_count, self._broadcast_time(), hands_data
            )
        if self.lsl_broadcaster:
            self.lsl_broadcaster.send_landmarks(
                self.frame_count, self._broadcast_time(), hands_data
            )

    def broadcast_joint_angles(self, hand_angle_packets):
        if not (self.broadcaster or self.lsl_broadcaster):
            return

        # Debug: Print example packet once
        if not self._debug_stream_logged and hand_angle_packets:
            print("\n" + "=" * 70)
            print("EXAMPLE ANGLE PACKET")
            print("=" * 70)
            print(f"Frame: {self.frame_count}")
            print(f"Timestamp: {self._broadcast_time():.6f}")
            print(f"Number of hands: {len(hand_angle_packets)}")
            for hand in hand_angle_packets:
                print(f"\n  Hand {hand['hand_index']} Angles (degrees):")
                angles = hand["angles"]
                print(f"    Total angles: {len(angles)}")
                # Print in organized groups
                print("    Thumb:")
                for key in ["thumb_cmc_mcp", "thumb_ip"]:
                    if key in angles:
                        print(f"      {key}: {angles[key]:.2f}°")
                print("    Index:")
                for key in ["index_mcp", "index_pip", "index_dip"]:
                    if key in angles:
                        print(f"      {key}: {angles[key]:.2f}°")
                print("    Middle:")
                for key in ["middle_mcp", "middle_pip", "middle_dip"]:
                    if key in angles:
                        print(f"      {key}: {angles[key]:.2f}°")
                print("    Ring:")
                for key in ["ring_mcp", "ring_pip", "ring_dip"]:
                    if key in angles:
                        print(f"      {key}: {angles[key]:.2f}°")
                print("    Pinky:")
                for key in ["pinky_mcp", "pinky_pip", "pinky_dip"]:
                    if key in angles:
                        print(f"      {key}: {angles[key]:.2f}°")
            print("=" * 70 + "\n")
            self._debug_stream_logged = True

        if self.broadcaster:
            self.broadcaster.send_angles(
                self.frame_count, self._broadcast_time(), hand_angle_packets
            )
        if self.lsl_broadcaster:
            self.lsl_broadcaster.send_angles(
                self.frame_count, self._broadcast_time(), hand_angle_packets
            )

    def _broadcast_time(self):
        if self.use_lsl_clock and HAS_LSL_CLOCK and local_clock:
            return local_clock()
        return time.time()

    # ------------------------------------------------------------------ #
    # Handedness helpers
    # ------------------------------------------------------------------ #
    def _handedness_labels(self, all_results):
        """Best-effort handedness labels from the first camera with results."""
        if not all_results:
            return []
        # Find first camera that has results (not necessarily camera 0)
        ref_result = None
        for result in all_results:
            if (
                result is not None
                and hasattr(result, "multi_handedness")
                and result.multi_handedness
            ):
                ref_result = result
                break
        if ref_result is None:
            return []
        labels = []
        for h in ref_result.multi_handedness:
            try:
                label = h.classification[0].label
                # MediaPipe mirrors, so flip
                if label.lower() == "left":
                    label = "Right"
                elif label.lower() == "right":
                    label = "Left"
                labels.append(label)
            except Exception:
                labels.append("Unknown")
        return labels

    def _hand_matches_preference(self, label):
        if self.hand_preference in ("Any", "Both hands"):
            return True
        return label.lower() == self.hand_preference.lower()

    # ------------------------------------------------------------------ #
    # Tracking start / stop
    # ------------------------------------------------------------------ #
    def _on_model_selected(self, *_):
        self.inference_model = self.model_combo.currentData()
        self._sync_model_controls()
        self._dashboard_modes.changed()
        if self.inference_model == "mediapipe":
            self.udp_status.setText("UDP: active" if self.udp_enabled else "UDP: disabled")

    def _sync_model_controls(self):
        wilor = self.inference_model == "wilor"
        self.wilor_view_combo.setVisible(wilor)
        self.min_track_spin.setEnabled(not wilor)
        self.udp_checkbox.parentWidget().setEnabled(not wilor)
        self.udp_checkbox.setEnabled(not wilor)
        self.min_det_spin.setToolTip(
            "WiLoR hand-box score threshold; not joint confidence." if wilor
            else "MediaPipe minimum detection confidence.")
        if wilor:
            self.min_det_spin.setValue(.3)
            self.udp_checkbox.setChecked(False)
            self.udp_enabled = False
            self.stop_udp_broadcast()
            self.udp_status.setText("WiLoR mesh preview; streams disabled")
            self._set_reconstruction_available(False)

    def _start_wilor(self):
        self._landmarks.reset("Waiting for WiLoR inference")
        from handtrack.applications._wilor_multicam import WiLoRCameraSession
        if self._wilor_session is not None:
            return
        self._wilor_session = WiLoRCameraSession(
            **self._wilor_options, confidence=self.min_det_spin.value(),
            max_reprojection_error=self.occlusion_spin.value(),
            auto_exposure=self.auto_exposure_checkbox.isChecked())
        self._wilor_session.set_inference_enabled(self.inference_checkbox.isChecked())
        self.reset_kalman_filters()
        self.tracker = self._wilor_session
        self._wilor_grid_ready = False
        self._analysis_wilor_packet = None
        self._wilor_draw_packet = None
        self._wilor_draw_cache.clear()
        self._wilor_3d_key = None
        self.frame_count = 0
        for label in self.video_labels:
            label.clear()
            label.setText("Starting cameras...")
        self.is_running = True
        self.model_combo.setEnabled(False)
        self.start_btn.setText("Stop Cameras")
        self.start_btn.setStyleSheet("background-color: #d43333;")
        self._set_reconstruction_available(False)
        self.calibration_label.setText(
            'Starting WiLoR cameras; checking saved calibration...')
        self.calibration_label.setToolTip(
            'A matching calibration enables multi-view mesh placement and the shared 3D view.')
        self.status_label.setText("Status: Starting cameras / WiLoR...")
        self._wilor_session.start()
        self.timer.start(33)

    def _finish_wilor(self):
        self.landmark_panel.invalidate("WiLoR capture stopped")
        session = self._wilor_session
        if session is None or session.is_alive():
            return
        _, state, error = session.snapshot()
        if self._nexus_remote is not None and self._active_recording is not None:
            self._send_nexus_request(self._active_recording, 'stop')
            self._nexus_remote = None
            self.record_status.setText('Camera session ended · Nexus stop requested, unconfirmed')
        self._active_recording = None
        session.join(timeout=0)
        self.illumination_panel.bind_manager(None)
        self._wilor_session = None
        self._analysis_wilor_packet = None
        self._wilor_draw_packet = None
        self._wilor_draw_cache.clear()
        self.tracker = None
        self.is_running = False
        self.record_btn.setEnabled(False)
        self.record_btn.setText('Start Recording')
        self.record_fps.setEnabled(True)
        self.record_codec_combo.setEnabled(True)
        for field in (self.trial_name_edit, self.record_directory_edit, self.record_directory_btn,
                      self.nexus_network_checkbox, self.nexus_address_edit, self.nexus_port_spin):
            field.setEnabled(True)
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.start_btn.setText("Start Cameras")
        self.start_btn.setStyleSheet("")
        self.model_combo.setEnabled(True)
        self._set_reconstruction_available(False)
        for spin in self.exposure_spinboxes:
            spin.setEnabled(False)
        for label in self.video_labels:
            label.clear()
        self.status_label.setText(f"Status: {error or state}")
        if self._closing_wilor:
            self.window().close()

    def _update_wilor(self):
        self._update_capture_controls()
        session = self._wilor_session
        if not session.is_alive():
            self._finish_wilor()
            return
        if not session.ready.is_set():
            _, state, error = session.snapshot()
            self.status_label.setText(f"Status: {error or state}")
            return
        if not self._wilor_grid_ready:
            self._configure_camera_views()
            self._show_calibration_status()
            self._wilor_grid_ready = True
        packet, state, error = session.snapshot()
        snapshots = session.raw_snapshots()
        if not self.inference_checkbox.isChecked():
            self.landmark_panel.invalidate("Inference off", clear_observations=True)
            self._display_raw_cameras(snapshots)
            return
        matched = self.wilor_view_combo.currentData() == "matched" and packet is not None and not error
        now = time.perf_counter()
        for index, ((live_frame, _), label) in enumerate(zip(snapshots, self.video_labels)):
            if self.analysis_tabs.currentIndex() != 0:
                break
            if not self.camera_preview_checkbox.isChecked():
                break
            if live_frame is None:
                label.clear()
                label.setText(f"Camera {index}: waiting for fresh frames")
                continue
            frame, result = live_frame, None
            age = None
            if matched and packet.frames[index] is not None:
                frame, result = packet.frames[index], packet.results[index]
                received = packet.received_at[index]
                age = now - received if received is not None else None
            cache_key = (index, self.show_raw_video)
            if packet is not self._wilor_draw_packet:
                self._wilor_draw_cache.clear()
                self._wilor_draw_packet = packet
            if matched and result is not None and cache_key in self._wilor_draw_cache:
                display = self._wilor_draw_cache[cache_key].copy()
            else:
                display = frame.copy()
                if not self.show_raw_video:
                    display[:] = 0
                if result is not None and session.faces is not None:
                    from handtrack.applications._wilor_preview import draw_wilor
                    draw_wilor(display, result, session.faces)
                    self._wilor_draw_cache[cache_key] = display.copy()
            caption = f"Camera {index}"
            if age is not None:
                caption += f" | WiLoR age {age:.1f}s | hands {len(result.hands) if result else 0}"
            else:
                caption += " | live"
            cv2.putText(display, caption, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (0, 220, 255) if matched else (80, 230, 80), 2, cv2.LINE_AA)
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
            label.setPixmap(QPixmap.fromImage(image))
            if index == 0:
                self.video_grid.set_image_aspect(width / height)
        self.frame_count += 1
        self.frame_label.setText(f"Frames: {self.frame_count}")
        device = session.device.upper() if session.device else "device pending"
        if packet is not None:
            count = max((len(result.hands) for result in packet.results if result is not None), default=0)
            self.hands_label.setText(f"Hands/view: {count}")
            self.fps_label.setText(f"{device} | Batch: {1/max(packet.inference_seconds,1e-6):.2f} FPS")
            self.timing_label.setText(
                f"Batch #{session.completed_batches} | All views: {packet.inference_seconds*1000:.0f} ms")
            if not error and count == 0:
                state += " | No hands detected in last batch"
            if not matched and not error:
                state += " | Live feeds: overlays off"
        else:
            self.hands_label.setText("Hands/view: --")
            self.fps_label.setText("WiLoR unavailable" if error else
                                   f"{device} | {session.stage_seconds:.0f}s in stage")
            self.timing_label.setText("Live camera preview; no inference result yet")
        analysis_hands = packet.calibrated_hands if packet is not None and not error and session.calibration_available else ()
        fresh_cameras = {c for c, (frame, _) in enumerate(snapshots) if frame is not None}
        analysis_hands = tuple(hand for hand in analysis_hands if len(set(hand.cameras) & fresh_cameras) >= 2)
        if packet is not None and now-packet.finished_at > max(1., 2*packet.inference_seconds):
            analysis_hands = ()
        raw_hands = {hand.handedness: hand for hand in analysis_hands}
        if not analysis_hands:
            self._wilor_smoother.filters.clear()
            self._wilor_smoothing_packet = None
            self._wilor_smoothed_hands.clear()
        elif self.apply_kalman:
            if packet is not self._wilor_smoothing_packet:
                stamp = max(packet.received_at[c] for hand in analysis_hands for c in hand.cameras
                            if packet.received_at[c] is not None)
                smoothed = self._wilor_smoother.update(analysis_hands, stamp)
                self._wilor_smoothed_hands = {hand.handedness: hand for hand in smoothed}
                self._wilor_smoothing_packet = packet
            analysis_hands = tuple(self._wilor_smoothed_hands.get(hand.handedness, hand)
                                   for hand in analysis_hands)
        hands = tuple(hand for hand in analysis_hands
                      if self._dashboard_modes.broadcast_hand_label(hand.handedness, len(analysis_hands)) is not None)
        if packet is not None and packet is not self._analysis_wilor_packet:
            self._analysis_wilor_packet = packet
            if error:
                self.landmark_panel.invalidate("WiLoR inference unavailable")
            else:
                self._landmarks.wilor(packet, session.camera_indices, analysis_hands)
        if hands and session.calibration_available:
            stamps = [packet.received_at[c] for hand in hands for c in hand.cameras
                      if packet.received_at[c] is not None]
            frame_age = now-min(stamps) if stamps else 0.
            self.tracked_hand_label.setText('3D: calibrated WiLoR | ' + ', '.join(hand.handedness for hand in hands)
                                           + f' | frame age {frame_age:.1f}s')
            self.tracked_hand_label.setToolTip(
                '\n'.join(f'{hand.handedness}: cameras {hand.cameras}; joint reprojection '
                          f'{hand.joint_reprojection_rms_px:.2f} px; mesh fit {hand.mesh_fit_rms_mm:.1f} mm'
                          for hand in hands))
            key = (id(packet), self.hand_preference, self.show_3d_top, self.show_3d_front,
                   self.show_3d_side, self.show_3d_iso, self.show_3d_palm, self.show_3d_view,
                   self.view_3d_panel.interactive, id(self.view_3d_panel.scene.workspace),
                   self.apply_kalman, id(self._wilor_smoother))
            if self.show_3d_view and self.analysis_tabs.currentIndex() == 0 and key != self._wilor_3d_key:
                self.update_3d_view([raw_hands[hand.handedness].joints for hand in hands],
                                    [hand.joints for hand in hands],
                                    meshes=[hand.vertices for hand in hands], faces=session.faces,
                                    camera_counts=[hand.joint_camera_counts for hand in hands])
                self._wilor_3d_key = key
        else:
            self._wilor_3d_key = None
            if self.show_3d_view:
                self.update_3d_view([], [])
            else:
                self.view_3d_panel.clear()
            self.tracked_hand_label.setText('3D: waiting for consistent multi-view hands'
                                           if session.calibration_available else '3D: local preview only')
            self.tracked_hand_label.setToolTip('Calibrated mesh placement requires matching hands in at least two cameras.')
        self.status_label.setText(f"Status: {error or state}")

    def calibrate_splay_bias(self):
        """Capture current splay angles as zero offsets (v2 method)."""
        if not self.calc_splay:
            self.splay_bias_label.setText("Splay disabled")
            return
        landmarks = getattr(self, "_last_splay_landmarks", None)
        if landmarks is None:
            self.splay_bias_label.setText("No data — start tracking first.")
            return
        offsets = set_splay_zero(landmarks)
        if offsets is None:
            self.splay_bias_label.setText("Zero failed — invalid palm frame.")
            return
        self.splay_bias_label.setText("Zero — captured")
        print(
            "\n[Splay Zero] Captured — "
            f"I:{offsets['index']:.1f}° "
            f"M:{offsets['middle']:.1f}° "
            f"R:{offsets['ring']:.1f}° "
            f"P:{offsets['pinky']:.1f}°"
        )

    def toggle_tracking(self):
        if self.is_running:
            self.stop_tracking()
        else:
            self.start_tracking()

    def _configure_camera_views(self):
        self.num_cameras = self.tracker.num_cameras
        self.illumination_panel.bind_manager(self.tracker.cam_mgr)
        self.camera_info_label.setText(
            f"Cameras: {self.num_cameras}\nIDs: {list(range(self.num_cameras))}"
        )

        # Rebuild the tightly packed camera grid for this capture session.
        self.video_layout = self.video_grid.reset(self.num_cameras)
        self.video_labels = []
        cols = self.video_grid.columns
        for idx in range(self.num_cameras):
            label = _ImageLabel()
            label.set_fill_mode(self.camera_view_combo.currentData() == "fill")
            label.setStyleSheet("background-color: #111; border: 1px solid #333;")
            self.video_labels.append(label)
            self.video_layout.addWidget(label, idx//cols, idx%cols)
        self.video_grid.refresh_geometry()

        # Dynamically populate exposure grid
        for i in reversed(range(self.exposure_grid.count())):
            widget = self.exposure_grid.itemAt(i).widget()
            if widget and widget not in [
                self.exposure_grid.itemAt(0).widget(),
                self.exposure_grid.itemAt(1).widget(),
                self.exposure_grid.itemAt(2).widget(),
            ]:
                widget.setParent(None)

        self.exposure_spinboxes = []
        self.cam_enabled_checkboxes = []
        self.enabled_cameras = set(range(self.num_cameras))

        for idx in range(self.num_cameras):
            cb = QCheckBox()
            cb.setChecked(True)
            cb.setToolTip(f"Include camera {idx} in triangulation")
            cb.toggled.connect(
                lambda checked, i=idx: self._on_cam_enabled_toggled(i, checked)
            )
            self.cam_enabled_checkboxes.append(cb)
            lbl = QLabel(f"Cam {idx}")
            lbl.setStyleSheet("color: #aaa; ")
            spin = QSpinBox()
            spin.setRange(1, 480)
            spin.setValue(self.default_exposure)
            spin.setToolTip(
                f"Exposure for camera {idx}.\n"
                "Flex13 units: microseconds (50 = 0.05 ms).\n"
                "Lower = darker, higher = brighter."
            )
            spin.valueChanged.connect(
                lambda val, i=idx: self._on_exposure_changed(i, val)
            )
            self.exposure_spinboxes.append(spin)
            row = idx + 1  # row 0 is header
            self.exposure_grid.addWidget(cb, row, 0, Qt.AlignCenter)
            self.exposure_grid.addWidget(lbl, row, 1)
            self.exposure_grid.addWidget(spin, row, 2)

        self._refresh_exposure_values()
        # Apply current triangulation camera selection
        self.tracker.set_enabled_cameras(set(self.enabled_cameras))
        self._apply_startup_sync()

    def start_tracking(self):
        """Start multi-camera tracking."""
        if self.inference_model == "wilor":
            return self._start_wilor()
        try:
            MultiCameraTracker = _get_multi_camera_tracker_class()
            self.tracker = MultiCameraTracker()
            self.tracker.max_reprojection_error = self.occlusion_spin.value()
            exposure_options = {} if self.auto_exposure_checkbox.isChecked() else {"auto_exposure": False}
            if not self.tracker.initialize_cameras(
                min_det_conf=self.min_det_spin.value(),
                min_track_conf=self.min_track_spin.value(),
                inference_enabled=False,
                **exposure_options,
            ):
                self.status_label.setText("Status: Camera init failed")
                return
            self._configure_camera_views()
            # Ensure LSL outlet exists even if UDP toggle is off
            if self.lsl_broadcaster is None:
                try:
                    self.lsl_broadcaster = LSLBroadcaster(
                        stream_name="StereoHandTracker", include_splay=self.calc_splay
                    )
                except Exception as e:
                    print(f"Error initializing LSL broadcaster: {e}")
            # Reset state
            self.frame_count = 0
            self.reset_kalman_filters()
            # Update UI
            self.is_running = True
            self.model_combo.setEnabled(False)
            self.start_btn.setText("Stop Cameras")
            self.start_btn.setStyleSheet("background-color: #d43333;")
            self._show_calibration_status()
            # Start background processing thread
            self._proc_thread = ProcessingThread(self.tracker)
            self._proc_thread.set_inference_enabled(
                self.inference_checkbox.isChecked() and not self._dashboard_modes.uses_regions)
            self.tracker.cam_mgr.inference_enabled = self.inference_checkbox.isChecked()
            self._proc_thread.start()
            self._dashboard_modes.start()
            # Start GUI refresh timer (~60 Hz display rate)
            self.timer.start(16)
        except Exception as e:
            self.illumination_panel.bind_manager(None)
            if self.tracker is not None:
                try:
                    self.tracker.cleanup()
                except Exception as cleanup_error:
                    print(f"Error cleaning up failed tracker start: {cleanup_error}")
                self.tracker = None
            self._set_reconstruction_available(False)
            self.status_label.setText(f"Status: Error - {str(e)}")
            print(f"Error starting tracker: {e}")

    def stop_tracking(self):
        """Stop tracking."""
        self._dashboard_modes.stop()
        manager = self._capture_manager()
        if self._record_stop_thread is not None:
            self._stop_after_recording = True
            return
        if manager is not None and getattr(manager, "recorder", None) is not None:
            self._stop_after_recording = True
            self._begin_recording_stop(manager)
            return
        self.record_btn.setEnabled(False)
        self.record_btn.setText("Start Recording")
        self.record_fps.setEnabled(True)
        for field in (self.trial_name_edit, self.record_directory_edit, self.record_directory_btn,
                      self.nexus_network_checkbox, self.nexus_address_edit, self.nexus_port_spin):
            field.setEnabled(True)
        self.sync_apply_btn.setEnabled(False)
        self.exposure_output_btn.setEnabled(False)
        if self._wilor_session is not None:
            self._wilor_session.request_stop()
            self.illumination_panel.bind_manager(None)
            self.start_btn.setEnabled(False)
            self.model_combo.setEnabled(False)
            for spin in self.exposure_spinboxes:
                spin.setEnabled(False)
            self.status_label.setText("Status: Stopping WiLoR...")
            return
        self.timer.stop()
        self.illumination_panel.bind_manager(None)
        # Stop the processing thread first
        if self._proc_thread is not None:
            self._proc_thread.stop()
            self._proc_thread = None
        if self.tracker:
            self.tracker.cleanup()
            self.tracker = None
        self.is_running = False
        self.model_combo.setEnabled(True)
        self._set_reconstruction_available(False)
        self.start_btn.setText("Start Cameras")
        self.start_btn.setStyleSheet("")
        self.status_label.setText("Status: Stopped")
        self.status_label.setStyleSheet("color: #ffffff;")

    # ------------------------------------------------------------------ #
    # Main frame loop
    # ------------------------------------------------------------------ #
    def update_frame(self):
        """Display the latest available result from the processing thread."""
        self._update_capture_controls()
        self._refresh_exposure_values()
        if self._wilor_session is not None:
            return self._update_wilor()
        if not self.tracker or self._proc_thread is None:
            self.stop_tracking()
            return
        if self._dashboard_modes.tick():
            return
        if self._proc_thread.error and self.inference_checkbox.isChecked():
            error = self._proc_thread.error
            self.inference_checkbox.setChecked(False)
            self._inference_error = error
        if not self.inference_checkbox.isChecked():
            manager = self._capture_manager()
            self._display_raw_cameras([worker.get_snapshot() for worker in manager.workers])
            return
        # Check if processing thread died unexpectedly
        if not self._proc_thread.is_alive():
            error = self._proc_thread.error or "Processing stopped"
            self.stop_tracking()
            self.status_label.setText(f"Status: {error}")
            return
        try:
            latest = self._proc_thread.get_latest()
            if latest is None:
                if self._proc_thread.warming_up:
                    self._dashboard_modes._render_raw(self._dashboard_modes.manager())
                    self.status_label.setText("Loading MediaPipe hands… · cameras running")
                return
            frames, triangulated_hands_data, all_results, valid_2d_landmarks = latest
            if not self.tracker.calibration_available:
                triangulated_hands_data = []
            num_hands = len(triangulated_hands_data)
            handedness_labels = self._handedness_labels(all_results)
            frame_landmarks = []
            hand_angle_packets = []
            selected_idx = 0
            raw_hands = []
            filtered_hands = []
            tracked_label = "None"

            for hand_idx, (
                landmarks_3d,
                best_cams,
                valid_lms,
                reproj_errs,
                n_cams_per_lm,
            ) in enumerate(triangulated_hands_data):
                if self.apply_kalman and hand_idx < len(self.kalman_filters):
                    filtered_landmarks = np.array(
                        [
                            self.kalman_filters[hand_idx][i].update(
                                landmarks_3d[i],
                                reprojection_error=reproj_errs[i],
                                num_cameras=n_cams_per_lm[i],
                            )
                            for i in range(len(landmarks_3d))
                        ]
                    )
                    landmarks_array = filtered_landmarks
                else:
                    landmarks_array = landmarks_3d
                raw_hands.append(landmarks_3d)
                filtered_hands.append(landmarks_array)
                hand_label = (
                    handedness_labels[hand_idx]
                    if hand_idx < len(handedness_labels)
                    else "Unknown"
                )
                hand_label = self._dashboard_modes.broadcast_hand_label(hand_label, num_hands)
                if hand_label is None:
                    continue
                frame_landmarks.append(landmarks_array)
                if tracked_label == "None":
                    tracked_label = hand_label
                joint_angles = finger_bend_angles(landmarks_array, log=False)
                if self.calc_splay:
                    splay_angles = finger_splay_angles_v2(landmarks_array, log=False)
                    joint_angles.update(splay_angles)
                    if hand_idx == 0:
                        self._last_splay_landmarks = np.array(
                            landmarks_array, copy=True
                        )

                if self.apply_kalman and hand_idx < len(self.angle_kalman_filters):
                    filtered_angles = {}
                    for angle_name, angle_value in joint_angles.items():
                        filtered_angles[angle_name] = self.angle_kalman_filters[
                            hand_idx
                        ][angle_name].update(angle_value)
                    joint_angles = filtered_angles
                joint_angles = {name: value if np.isfinite(value) else np.nan
                                for name, value in joint_angles.items()}
                out_index = 0 if self.remap_selected_hand else selected_idx
                hand_angle_packets.append(
                    {
                        "hand_index": out_index,
                        "angles": joint_angles,
                        "label": hand_label,
                    }
                )
                selected_idx += 1
                if hand_idx == 0:
                    self._last_joint_angles = joint_angles

            # Analysis uses the same estimates and matching source receipt times.
            masks = [(np.asarray(data[4]) >= 2) & np.isfinite(data[3])
                     for data in triangulated_hands_data]
            capture_stamp = getattr(self._proc_thread, "result_timestamp", None)
            reconstructed = self._landmarks.legacy(
                frames, all_results, filtered_hands, handedness_labels[:len(filtered_hands)], masks,
                getattr(self.tracker, "camera_ids", range(len(frames))),
                getattr(self._proc_thread, "result_received_at", ()),
                capture_stamp)
            # Broadcast
            if self.udp_enabled or self.lsl_broadcaster:
                self.broadcast_landmarks(frame_landmarks, num_hands)
                self.broadcast_joint_angles(hand_angle_packets)
                self._dashboard_modes.publish_calibrated_pose(reconstructed, capture_stamp)
            # Display frames
            for idx, (frame, results) in enumerate(zip(frames, all_results)):
                if self.analysis_tabs.currentIndex() != 0:
                    break
                if not self.camera_preview_checkbox.isChecked():
                    break
                if frame is None or idx >= len(self.video_labels):
                    continue
                display_frame = frame.copy()
                if not self.show_raw_video:
                    display_frame[:] = 0

                # Draw per-finger coloured skeleton on 2D camera view
                if results and results.multi_hand_landmarks:
                    # Finger colors (BGR) matching the 3D view
                    _FINGER_COLORS_2D = {
                        "thumb": (0, 200, 255),  # Orange
                        "index": (0, 255, 100),  # Green
                        "middle": (255, 200, 0),  # Cyan-blue
                        "ring": (255, 0, 150),  # Magenta
                        "pinky": (100, 100, 255),  # Red-ish
                        "palm": (180, 180, 180),  # Grey
                    }
                    _COLORED_CONNS_2D = [
                        (0, 1, "thumb"),
                        (1, 2, "thumb"),
                        (2, 3, "thumb"),
                        (3, 4, "thumb"),
                        (0, 5, "index"),
                        (5, 6, "index"),
                        (6, 7, "index"),
                        (7, 8, "index"),
                        (5, 9, "palm"),
                        (9, 13, "palm"),
                        (13, 17, "palm"),
                        (0, 17, "palm"),
                        (9, 10, "middle"),
                        (10, 11, "middle"),
                        (11, 12, "middle"),
                        (13, 14, "ring"),
                        (14, 15, "ring"),
                        (15, 16, "ring"),
                        (17, 18, "pinky"),
                        (18, 19, "pinky"),
                        (19, 20, "pinky"),
                    ]
                    for hand_landmarks in results.multi_hand_landmarks:
                        h_img, w_img = display_frame.shape[:2]
                        lm = hand_landmarks.landmark
                        pts = [
                            (int(lm_point.x * w_img), int(lm_point.y * h_img))
                            for lm_point in lm
                        ]
                        for si, ei, finger in _COLORED_CONNS_2D:
                            col = _FINGER_COLORS_2D[finger]
                            cv2.line(display_frame, pts[si], pts[ei], col, 2)
                        for finger, indices in [
                            ("thumb", [1, 2, 3, 4]),
                            ("index", [5, 6, 7, 8]),
                            ("middle", [9, 10, 11, 12]),
                            ("ring", [13, 14, 15, 16]),
                            ("pinky", [17, 18, 19, 20]),
                            ("palm", [0]),
                        ]:
                            col = _FINGER_COLORS_2D[finger]
                            for i in indices:
                                cv2.circle(display_frame, pts[i], 3, col, -1)
                                cv2.circle(display_frame, pts[i], 4, (255, 255, 255), 1)
                cv2.putText(
                    display_frame,
                    f"Camera {idx}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                if idx == 0:
                    self.video_grid.set_image_aspect(w/h)
                bytes_per_line = ch * w
                qt_image = QImage(
                    rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888
                )
                self.video_labels[idx].setPixmap(QPixmap.fromImage(qt_image))
            # Jitter meter
            if raw_hands:
                raw0 = raw_hands[0]
                filt0 = filtered_hands[0]
                if self.prev_raw_landmarks is not None:
                    raw_speed = np.linalg.norm(
                        raw0 - self.prev_raw_landmarks, axis=1
                    ).mean()
                    self.raw_jitter_window.append(raw_speed)
                    if len(self.raw_jitter_window) > self.jitter_window_size:
                        self.raw_jitter_window = self.raw_jitter_window[
                            -self.jitter_window_size :
                        ]
                if self.prev_filtered_landmarks is not None:
                    filt_speed = np.linalg.norm(
                        filt0 - self.prev_filtered_landmarks, axis=1
                    ).mean()
                    self.filtered_jitter_window.append(filt_speed)
                    if len(self.filtered_jitter_window) > self.jitter_window_size:
                        self.filtered_jitter_window = self.filtered_jitter_window[
                            -self.jitter_window_size :
                        ]
                self.prev_raw_landmarks = raw0
                self.prev_filtered_landmarks = filt0
                if self.raw_jitter_window and self.filtered_jitter_window:
                    raw_std = np.std(self.raw_jitter_window)
                    filt_std = np.std(self.filtered_jitter_window)
                    self.jitter_label.setText(
                        f"Jitter (raw/filtered): {raw_std:.4f} / {filt_std:.4f}"
                    )
            if self.show_3d_view and self.analysis_tabs.currentIndex() == 0:
                self.update_3d_view(raw_hands, filtered_hands, masks=masks,
                                    camera_counts=[data[4] for data in triangulated_hands_data])
            self.frame_count += 1
            self.frame_label.setText(f"Frames: {self.frame_count}")
            if self.tracker.calibration_available:
                self.hands_label.setText(f"Hands: {num_hands}")
                self.tracked_hand_label.setText(f"Tracked Hand: {tracked_label}")
            else:
                per_view = max((len(result.multi_hand_landmarks or [])
                                for result in all_results if result is not None), default=0)
                self.hands_label.setText(f"2D hands/view: {per_view}")
                self.tracked_hand_label.setText("3D: unavailable")
            # --- FPS metrics (processing vs display) ---
            now_d = time.perf_counter()
            dt_d = now_d - self._display_t_prev
            self._display_fps = 1.0 / dt_d if dt_d > 0 else 0.0
            self._display_t_prev = now_d

            if self.tracker:
                fps_stats = self.tracker.get_fps_stats()
                proc_fps = (
                    self._proc_thread.get_processing_fps() if self._proc_thread else 0.0
                )
                capture_ms = fps_stats.get("capture_ms", 0)
                detection_ms = fps_stats.get("detection_ms", 0)
                tri_ms = fps_stats.get("triangulation_ms", 0)
                if proc_fps > 25:
                    fps_color = "#00ff00"
                elif proc_fps > 15:
                    fps_color = "#ffff00"
                else:
                    fps_color = "#ff0000"
                self.fps_label.setText(
                    f"Proc: {proc_fps:.1f} | Draw: {self._display_fps:.1f} FPS"
                )
                self.fps_label.setStyleSheet(f"color: {fps_color}; font-weight: bold;")
                self.timing_label.setText(
                    f"Capture: {capture_ms:.1f}ms | Detect: {detection_ms:.1f}ms | Tri: {tri_ms:.1f}ms"
                )
        except Exception as e:
            print(f"Error in update_frame: {e}")
            self.stop_tracking()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.window().close()

    # ------------------------------------------------------------------ #
    # 3D Visualization
    # ------------------------------------------------------------------ #
    def update_3d_view(self, raw_hands, filtered_hands, meshes=None, faces=None, *, regions=None, masks=None, camera_counts=None):
        """Update the interactive workspace or the fixed 3D projections."""
        self.view_3d_panel.remember_frame(raw_hands, filtered_hands, meshes=meshes,
                                          faces=faces, regions=regions, masks=masks,
                                          camera_counts=camera_counts)
        self.view_3d_panel.scene.set_scene(
            filtered_hands, masks=masks, regions=regions, camera_counts=camera_counts,
            raw_hands=raw_hands if self.show_raw_filtered_overlay and meshes is None else None,
            meshes=meshes, faces=faces,
        )
        if self.view_3d_panel.interactive:
            return
        w, h = 600, 600
        canvas = np.full((h, w, 3), 40, dtype=np.uint8)

        # Draw grid lines
        grid_spacing = 50
        for i in range(0, w, grid_spacing):
            cv2.line(canvas, (i, 0), (i, h), (60, 60, 60), 1)
        for i in range(0, h, grid_spacing):
            cv2.line(canvas, (0, i), (w, i), (60, 60, 60), 1)

        half_w, half_h = w // 2, h // 2
        qw, qh = half_w, half_h  # quadrant size

        # Draw quadrant dividers
        cv2.line(canvas, (half_w, 0), (half_w, h), (100, 100, 100), 2)
        cv2.line(canvas, (0, half_h), (w, half_h), (100, 100, 100), 2)

        # Count how many views are enabled
        active_views = []
        if self.show_3d_top:
            active_views.append("top")
        if self.show_3d_front:
            active_views.append("front")
        if self.show_3d_side:
            active_views.append("side")
        if self.show_3d_iso:
            active_views.append("iso")
        if self.show_3d_palm:
            if regions is None:
                active_views.append("palm")
            elif not active_views:
                active_views.append("iso")

        if not active_views:
            # Nothing enabled — show placeholder
            cv2.putText(
                canvas,
                "Enable a 3D view",
                (w // 2 - 100, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 120, 120),
                1,
            )
            rgb_frame = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            h_c, w_c, ch = rgb_frame.shape
            qt_image = QImage(rgb_frame.data, w_c, h_c, ch * w_c, QImage.Format_RGB888)
            self.vis_3d_label.setPixmap(QPixmap.fromImage(qt_image))
            return

        # Compute layout: 1 view = full canvas, 2-4 views = 2x2 grid
        n_views = len(active_views)
        if n_views == 1:
            # Single view uses the full canvas
            view_rects = {active_views[0]: (0, 0, w, h)}
        else:
            # 2x2 grid
            row_height = h // ((n_views+1)//2)
            slots = [(column*half_w, row*row_height)
                     for row in range((n_views+1)//2) for column in range(2)]
            view_rects = {}
            for i, vname in enumerate(active_views):
                ox, oy = slots[i]
                view_rects[vname] = (ox, oy, qw, row_height)
            # Draw dividers only if multi-view
            if n_views > 1:
                if n_views > 2:
                    cv2.line(canvas, (0, half_h), (w, half_h), (100, 100, 100), 2)
                cv2.line(canvas, (half_w, 0), (half_w, h), (100, 100, 100), 2)

        view_labels = {
            "top": "Top (XZ)",
            "front": "Front (XY)",
            "side": "Side (ZY)",
            "iso": "Iso",
            "palm": "Palm Plane",
        }
        for vname, (ox, oy, vw, vh) in view_rects.items():
            cv2.putText(
                canvas,
                view_labels[vname],
                (ox + 10, oy + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )

        if regions is not None:
            from handtrack.applications._region_geometry import draw_calibrated_regions

            draw_calibrated_regions(canvas, view_rects, regions)
            if not regions:
                cv2.putText(canvas, "Waiting for matching camera views", (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (160, 160, 160), 1)
        elif not len(filtered_hands):
            cv2.putText(canvas, "Waiting for calibrated landmarks", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (160, 160, 160), 1)

        # Isometric projection angles (30° standard isometric)
        iso_angle = np.radians(30)
        cos_a, sin_a = np.cos(iso_angle), np.sin(iso_angle)

        scene = np.vstack([*filtered_hands, *meshes]) if meshes else None
        scene_center = scene.mean(axis=0) if scene is not None else None
        scene_extent = max(float(np.max(np.abs(scene-scene_center))), 1e-4) if scene is not None else None

        for idx, hand_landmarks in enumerate(filtered_hands):
            if hand_landmarks is None or len(hand_landmarks) == 0:
                continue

            # Calculate centroid of valid points
            valid_points = [p for p in hand_landmarks if np.linalg.norm(p) > 1e-3]
            if not valid_points:
                continue
            centroid = np.mean(valid_points, axis=0)
            if scene_center is not None:
                centroid = scene_center

            # Auto-scale: find max extent from centroid and fit into quadrant
            max_extent = 0.0
            for p in valid_points:
                ext = np.max(np.abs(p - centroid))
                if ext > max_extent:
                    max_extent = ext
            if max_extent < 1.0:
                max_extent = 1.0
            # Fit the hand into the view rect (zoom)
            # Use the actual view rect width for scaling (full canvas if single view)
            ref_size = list(view_rects.values())[0][2]
            scale = (ref_size * 1.755) / max_extent
            if scene_extent is not None:
                scale = min(min(rect[2:]) for rect in view_rects.values()) * .28 / scene_extent

            # Per-finger colored connections: (start, end, color_BGR)
            THUMB_COLOR = (0, 200, 255)  # Orange
            INDEX_COLOR = (0, 255, 100)  # Green
            MIDDLE_COLOR = (255, 200, 0)  # Cyan-blue
            RING_COLOR = (255, 0, 150)  # Magenta
            PINKY_COLOR = (100, 100, 255)  # Red-ish
            PALM_COLOR = (180, 180, 180)  # Grey

            colored_connections = [
                # Thumb
                (0, 1, THUMB_COLOR),
                (1, 2, THUMB_COLOR),
                (2, 3, THUMB_COLOR),
                (3, 4, THUMB_COLOR),
                # Index
                (0, 5, INDEX_COLOR),
                (5, 6, INDEX_COLOR),
                (6, 7, INDEX_COLOR),
                (7, 8, INDEX_COLOR),
                # Palm base
                (5, 9, PALM_COLOR),
                (9, 13, PALM_COLOR),
                (13, 17, PALM_COLOR),
                (0, 17, PALM_COLOR),
                # Middle
                (9, 10, MIDDLE_COLOR),
                (10, 11, MIDDLE_COLOR),
                (11, 12, MIDDLE_COLOR),
                # Ring
                (13, 14, RING_COLOR),
                (14, 15, RING_COLOR),
                (15, 16, RING_COLOR),
                # Pinky
                (17, 18, PINKY_COLOR),
                (18, 19, PINKY_COLOR),
                (19, 20, PINKY_COLOR),
            ]

            # Palm-plane basis vectors (captured in project_point closure)
            _hl = np.array(hand_landmarks, dtype=float)
            _pm_u = _hl[5] - _hl[17]
            _pm_u_norm = np.linalg.norm(_pm_u)
            _pm_e_right = (
                (_pm_u / _pm_u_norm) if _pm_u_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
            )
            _pm_v = _hl[9] - _hl[0]
            _pm_n = np.cross(_pm_e_right, _pm_v)
            _pm_n_norm = np.linalg.norm(_pm_n)
            _pm_n = (
                (_pm_n / _pm_n_norm) if _pm_n_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
            )
            _pm_e_up = np.cross(_pm_n, _pm_e_right)

            def project_point(p, view_type, cx, cy):
                """Project a centered 3D point to 2D pixel coords within a view rect."""
                x, y, z = -p[0], -p[1], p[2]  # Mirror X & Y so user sees their own hand
                if view_type == "top":
                    u = int(x * scale) + cx
                    v = int(z * scale) + cy
                elif view_type == "front":
                    u = int(x * scale) + cx
                    v = int(-y * scale) + cy
                elif view_type == "side":
                    u = int(z * scale) + cx
                    v = int(-y * scale) + cy
                elif view_type == "iso":
                    u = int((x * cos_a - z * cos_a) * scale) + cx
                    v = int((-y + x * sin_a + z * sin_a) * scale * 0.8) + cy
                elif view_type == "palm":
                    # Project onto palm coordinate frame (hand-relative, no world mirror)
                    u = int(np.dot(p, _pm_e_right) * scale) + cx
                    v = int(-np.dot(p, _pm_e_up) * scale) + cy
                return u, v

            def draw_skeleton(
                view_type, rect_ox, rect_oy, rect_w, rect_h, points, override_color=None
            ):
                cx = rect_ox + rect_w // 2
                cy = rect_oy + rect_h // 2
                for start_idx, end_idx, seg_color in colored_connections:
                    p1 = points[start_idx]
                    p2 = points[end_idx]
                    if np.linalg.norm(p1) < 1e-3 or np.linalg.norm(p2) < 1e-3:
                        continue
                    c_p1 = p1 - centroid
                    c_p2 = p2 - centroid
                    u1, v1 = project_point(c_p1, view_type, cx, cy)
                    u2, v2 = project_point(c_p2, view_type, cx, cy)
                    col = override_color if override_color else seg_color
                    cv2.line(canvas, (u1, v1), (u2, v2), col, 1)
                    cv2.circle(canvas, (u1, v1), 2, col, -1)

            for vname, (ox, oy, vw, vh) in view_rects.items():
                if meshes is not None and faces is not None and idx < len(meshes):
                    vertices = np.asarray(meshes[idx])
                    projected = np.array([project_point(p-centroid, vname, ox+vw//2, oy+vh//2)
                                          for p in vertices], dtype=np.int32)
                    cv2.polylines(canvas, list(projected[faces]), True, (130, 90, 40), 1, cv2.LINE_AA)
                draw_skeleton(vname, ox, oy, vw, vh, hand_landmarks)

            # --- Splay reference vectors (v2) ---
            # Reference: wrist (idx 0) → middle_tip (idx 12) — shared for all fingers.
            # Per-finger v_f: wrist → that finger's tip, matching finger_splay_angles_v2.
            lm = np.array(hand_landmarks, dtype=float)
            _u = lm[5] - lm[17]
            _v = lm[9] - lm[0]
            _n = np.cross(_u, _v)
            _n_norm = np.linalg.norm(_n)
            if _n_norm > 1e-6 and meshes is None:
                _n = _n / _n_norm
                _ex = _u - np.dot(_u, _n) * _n
                _ex_norm = np.linalg.norm(_ex)
                if _ex_norm > 1e-6:
                    _ex = _ex / _ex_norm
                    _ey = np.cross(_n, _ex)
                    _ey_norm = np.linalg.norm(_ey)
                else:
                    _ey_norm = 0.0

                if _ey_norm > 1e-6:
                    _ey = _ey / _ey_norm

                    def _to_palm_xy(_vec3):
                        _vec3_plane = _vec3 - np.dot(_vec3, _n) * _n
                        return np.array(
                            [
                                np.dot(_vec3_plane, _ex),
                                np.dot(_vec3_plane, _ey),
                            ]
                        )

                    def _from_palm_xy(_vec2):
                        return _vec2[0] * _ex + _vec2[1] * _ey

                    _wrist = lm[0]
                    _finger_tips_v2 = {
                        "index": 8,
                        "middle": 12,
                        "ring": 16,
                        "pinky": 20,
                    }
                    REF_COLOR = (255, 255, 255)  # white dotted = shared reference
                    VF_COLOR = (70, 70, 70)  # dark gray solid = per-finger v_f
                    DOT_SPACING = 4

                    # Shared reference: use frozen reference if set, else current wrist→middle_tip.
                    _stored_ref_2d = SPLAY_REF_STORE["unit_2d"]
                    if _stored_ref_2d is not None:
                        _v_ref_2d = np.array(_stored_ref_2d, dtype=float)
                        _v_ref_norm = np.linalg.norm(_v_ref_2d)
                        if _v_ref_norm > 1e-6:
                            _v_ref_2d = _v_ref_2d / _v_ref_norm
                        else:
                            _v_ref_2d = None
                    else:
                        _v_ref_2d = _to_palm_xy(lm[12] - _wrist)
                        _v_ref_norm = np.linalg.norm(_v_ref_2d)
                        if _v_ref_norm > 1e-6:
                            _v_ref_2d = _v_ref_2d / _v_ref_norm
                        else:
                            _v_ref_2d = None

                    if _v_ref_2d is not None:
                        # Scale the reference arrow to the middle_tip projection length.
                        _ref_proj_len = np.linalg.norm(_to_palm_xy(lm[12] - _wrist))
                        _ref_3d = _from_palm_xy(_v_ref_2d)
                        _ref_tip_pt = _wrist + _ref_3d * _ref_proj_len

                        # Draw the single white dotted reference arrow once per view.
                        for vname, (ox, oy, vw, vh) in view_rects.items():
                            cx = ox + vw // 2
                            cy = oy + vh // 2
                            u1, v1 = project_point(_wrist - centroid, vname, cx, cy)
                            u2, v2 = project_point(
                                _ref_tip_pt - centroid, vname, cx, cy
                            )
                            dx, dy = u2 - u1, v2 - v1
                            seg_len = max(1, int(np.hypot(dx, dy)))
                            n_dots = max(2, seg_len // DOT_SPACING)
                            for k in range(n_dots):
                                t = k / (n_dots - 1)
                                cv2.circle(
                                    canvas,
                                    (int(u1 + t * dx), int(v1 + t * dy)),
                                    1,
                                    REF_COLOR,
                                    -1,
                                )
                            cv2.circle(canvas, (u2, v2), 2, REF_COLOR, -1)

                        # Per-finger v_f arrows: wrist → each finger's tip (toggleable).
                        if self.show_splay_vf_vectors:
                            for _fname, _tip_idx in _finger_tips_v2.items():
                                _tip = lm[_tip_idx]
                                if np.linalg.norm(_tip) < 1e-3:
                                    continue
                                _v_f_2d = _to_palm_xy(_tip - _wrist)
                                _vf_norm = np.linalg.norm(_v_f_2d)
                                if _vf_norm < 1e-6:
                                    continue
                                _v_f_3d = _from_palm_xy(_v_f_2d / _vf_norm)
                                _vf_tip_pt = _wrist + _v_f_3d * _vf_norm

                                for vname, (ox, oy, vw, vh) in view_rects.items():
                                    cx = ox + vw // 2
                                    cy = oy + vh // 2
                                    u1, v1 = project_point(
                                        _wrist - centroid, vname, cx, cy
                                    )
                                    u3, v3 = project_point(
                                        _vf_tip_pt - centroid, vname, cx, cy
                                    )
                                    cv2.line(canvas, (u1, v1), (u3, v3), VF_COLOR, 1)
                                    cv2.circle(canvas, (u3, v3), 2, VF_COLOR, -1)
            # --- End splay reference vectors ---

            if meshes is None and self.show_raw_filtered_overlay and idx < len(raw_hands):
                raw_points = raw_hands[idx]
                for vname, (ox, oy, vw, vh) in view_rects.items():
                    draw_skeleton(
                        vname,
                        ox,
                        oy,
                        vw,
                        vh,
                        raw_points,
                        override_color=(120, 120, 120),
                    )

        rgb_frame = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.vis_3d_label.setPixmap(QPixmap.fromImage(qt_image))

    def closeEvent(self, event):
        """Handle window close."""
        if self._dashboard_modes.closing():
            self.stop_tracking()
            self.status_label.setText("Waiting for inference model cleanup…")
            event.ignore()
            QTimer.singleShot(100, self.window().close)
            return
        self._closing_capture = True
        if self._wilor_session is not None:
            self._closing_wilor = True
            self.stop_tracking()
            event.ignore()
            return
        self.stop_tracking()
        if self.is_running:
            event.ignore()
            return
        self.stop_udp_broadcast()
        self.local_udp.shutdown()
        self.local_udp.outgoing.shutdown()
        self.landmark_panel.timer.stop()
        if getattr(self, "_playback", None) is not None:
            self._playback.shutdown()
        event.accept()


# =============================================================================
# Main
# =============================================================================
def main(argv=None):
    # Lower process priority so we don't starve other applications
    try:
        import psutil

        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        print("[Priority] Set to BELOW_NORMAL")
    except Exception:
        try:
            import ctypes

            BELOW_NORMAL = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL
            )
            print("[Priority] Set to BELOW_NORMAL (ctypes)")
        except Exception:
            pass  # Non-critical — just means we run at normal priority

    parser = argparse.ArgumentParser(description="MaViS multi-camera tracking dashboard")
    parser.add_argument(
        "--calc_splay",
        type=lambda v: str(v).strip().lower() in ("1", "true", "t", "yes", "y", "on"),
        nargs="?",
        const=True,
        default=False,
        help="Enable splay-angle computation and streaming (default: False).",
    )
    parser.add_argument("--model", choices=("mediapipe", "wilor"), default="mediapipe")
    parser.add_argument("--mode", choices=("hands", "pose", "face", "holistic"), default="hands")
    parser.add_argument("--wilor-root")
    parser.add_argument("--wilor-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--wilor-fast", action="store_true")
    parser.add_argument("--wilor-batch-size", type=int, choices=range(1, 17), default=2)
    args = parser.parse_args(argv)
    if args.model == "wilor" and args.mode != "hands":
        parser.error("WiLoR supports hands only")
    configure_high_dpi()
    app = QApplication.instance() or QApplication(sys.argv)
    apply_dashboard_palette(app)
    from handtrack.applications._splash import startup_splash

    with startup_splash(app):
        window = StereoHandTrackerGUI(
            calc_splay=args.calc_splay, model=args.model, mode=args.mode, wilor_root=args.wilor_root,
            wilor_device=args.wilor_device, wilor_fast=args.wilor_fast,
            wilor_batch_size=args.wilor_batch_size)
        window.show()
    try:
        return app.exec_()
    finally:
        from mavis_track._optitrack_runtime import shutdown_capture_sdks
        shutdown_capture_sdks()


if __name__ == "__main__":
    raise SystemExit(main())
