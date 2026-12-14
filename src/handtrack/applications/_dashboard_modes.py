"""Shared dashboard controls for lazy hands/body/face/combined inference."""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QWidget,
)

from handtrack.processing._smoothing import finger_bend_angles

from ._landmark_sources import BODY_BACKEND_LABELS
from ._person_selection import person_numbers
from ._region_inference import RegionInferenceWorker
from ._rtmpose_files import (
    choose_rtmo_path,
    choose_rtmpose_paths,
    configured_rtmpose_paths,
)

REGION_LABELS = (("hands", "Hands"), ("pose", "Body"), ("face", "Face"))
SINGLE_HAND_AS_RIGHT = "Single hand as Right"
BOTH_HANDS = "Both hands"


class DashboardModes:
    """Route inference while the backend retains ownership of camera capture."""

    def __init__(self, owner, layout, diagnostics, *, webcam=False):
        self.owner, self.webcam = owner, webcam
        self.worker = None
        self._stopping = False
        self.error = None
        self._saved_3d = None
        self._last_packet = None
        self._cap_state = None
        self._scene_key = None
        self._applied_body_backend = "mediapipe"
        self._rtmpose_paths = configured_rtmpose_paths()
        self._rtmo_path = os.environ.get("MAVIS_RTMO_MODEL", "")
        self.person_combo = QComboBox()
        self.person_combo.setAccessibleName("Person")
        self.person_combo.setToolTip("Choose one person to isolate. Auto selects only a single visible person.")
        self.person_combo.addItem("Off (legacy)", "off")
        self.person_combo.addItem("Auto (single)", "auto")
        self.person_combo.currentIndexChanged.connect(self._person_changed)
        person_row = QHBoxLayout()
        person_row.addWidget(QLabel("Person"))
        person_row.addWidget(self.person_combo, 1)
        self.region_box = QWidget()
        self.region_box.setAccessibleName("Tracking regions")
        region_layout = QHBoxLayout(self.region_box)
        region_layout.setContentsMargins(0, 0, 0, 0)
        self.region_checks = {}
        initial_mode = getattr(owner, "tracking_mode", "hands")
        for region, title in REGION_LABELS:
            checkbox = QCheckBox(title)
            checkbox.setChecked(initial_mode in (region, "holistic"))
            checkbox.toggled.connect(self.changed)
            region_layout.addWidget(checkbox)
            self.region_checks[region] = checkbox
        self.body_combo = QComboBox()
        self.body_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.body_combo.setAccessibleName("Body backend")
        self.body_combo.addItem("MediaPipe", "mediapipe")
        self.body_combo.addItem("RTMPose", "rtmpose")
        self.body_combo.addItem("RTMO-s (CUDA)", "rtmo")
        self.body_combo.setToolTip("Choose the body detector. Hands and face continue to use MediaPipe.")
        self.body_combo.currentIndexChanged.connect(self._body_changed)
        self.rtmpose_files = QToolButton()
        self.rtmpose_files.setText("Model files…")
        self.rtmpose_files.setAccessibleName("RTMPose model files")
        self.rtmpose_files.clicked.connect(self._change_body_files)
        self.rtmpose_person_fallback = QCheckBox("Verified person-lock fallback")
        self.rtmpose_person_fallback.setToolTip(
            "Use current arm landmarks for up to 180 ms after a confirmed torso match. "
            "Two calibrated cameras must still agree on the selected person.")
        self.rtmpose_person_fallback.toggled.connect(self.changed)
        self.estimate_left_shoulder = QCheckBox("Estimate missing left shoulder")
        self.estimate_left_shoulder.setToolTip(
            "Send a labelled MyoArm estimate for brief left shoulder gaps when recent torso and current rig anchors agree.")
        self.estimate_left_shoulder.toggled.connect(self.changed)
        body_backend_row = QHBoxLayout()
        body_backend_row.addWidget(QLabel("Body backend"))
        body_backend_row.addWidget(self.body_combo, 1)
        body_backend_row.addWidget(self.rtmpose_files)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.PlainText)
        self.details.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        layout.addWidget(self.region_box)
        layout.addLayout(body_backend_row)
        layout.addLayout(person_row)
        layout.addWidget(self.rtmpose_person_fallback)
        layout.addWidget(self.estimate_left_shoulder)
        diagnostics.addWidget(self.hint)
        diagnostics.addWidget(self.details)
        owner.model_combo.setToolTip(
            "Choose MediaPipe or WiLoR; loading happens in the background." if webcam else
            "Choose MediaPipe or WiLoR. Stop cameras before changing the OptiTrack engine.")
        self._sync_choices()

    @property
    def model(self):
        return self.owner.model_combo.currentData()

    @property
    def regions(self):
        if self.model == "wilor":
            return ("hands",)
        return tuple(region for region, checkbox in self.region_checks.items() if checkbox.isChecked())

    @property
    def body_backend(self):
        return self.body_combo.currentData() if self.model == "mediapipe" and "pose" in self.regions else "mediapipe"

    @property
    def uses_regions(self):
        return (self.person_selection or self.regions != ("hands",) or self.both_hands
                or (self.webcam and self.model == "wilor"))

    @property
    def both_hands(self):
        return (self.owner.hand_preference == BOTH_HANDS and self.model == "mediapipe"
                and "hands" in self.regions)

    @property
    def person_selection(self):
        return self.model == "mediapipe" and self.person_combo.currentData() != "off"

    @property
    def supports_rig(self):
        return not (self.webcam and self.model == "wilor")

    @property
    def rig_available(self):
        return self.supports_rig and bool(getattr(self.owner.tracker, "calibration_available", False))

    @property
    def enabled(self):
        return self.owner.inference_checkbox.isChecked() and bool(self.regions or self.person_selection)

    def manager(self):
        if hasattr(self.owner, "_capture_manager"):
            return self.owner._capture_manager()
        return getattr(self.owner.tracker, "cam_mgr", None)

    def _sync_choices(self):
        wilor = self.model == "wilor"
        device_combo = getattr(self.owner, "inference_device_combo", None)
        if device_combo is not None:
            device = self.owner._wilor_options["device"] if wilor else (
                "cuda" if self.body_backend == "rtmo" else "cpu")
            previous = device_combo.blockSignals(True)
            device_combo.setCurrentIndex(device_combo.findData(device))
            device_combo.blockSignals(previous)
            device_combo.setEnabled(wilor)
            device_combo.setToolTip(
                ("Select the WiLoR compute device. Changes apply when cameras next start."
                 if not self.webcam else "Select the WiLoR compute device.")
                if wilor else "RTMO-s uses NVIDIA CUDA. MediaPipe regions use the CPU."
                if self.body_backend == "rtmo" else "This dashboard runs inference on the CPU.")
        self.region_box.setVisible(not wilor)
        self.body_combo.setEnabled(not wilor and "pose" in self.regions)
        backend = self.body_backend
        person_locked_body = backend in BODY_BACKEND_LABELS
        self.rtmpose_files.setVisible(person_locked_body)
        self.rtmpose_files.setAccessibleName(f"{self.body_combo.currentText()} model files")
        self.rtmpose_person_fallback.setVisible(person_locked_body)
        self.estimate_left_shoulder.setVisible(person_locked_body)
        self.person_combo.model().item(0).setEnabled(not person_locked_body)
        if person_locked_body and self.person_combo.currentData() == "off":
            self._set_person_auto()
        body_smoothing = getattr(self, "body_smoothing", None)
        if body_smoothing is not None:
            self.body_filter.setEnabled("pose" in self.regions)
            lowpass = self.body_filter.currentData() == "lowpass"
            body_smoothing.setVisible(lowpass)
            body_smoothing.setEnabled(lowpass and "pose" in self.regions)
        self.person_combo.setEnabled(not wilor)
        self.owner.model_combo.model().item(self.owner.model_combo.findData("wilor")).setEnabled(
            not self.person_selection)
        self.details.setVisible(self.uses_regions)
        self.hint.setText(
            "WiLoR: per-camera hand mesh preview; webcam calibrated 3D uses MediaPipe hands."
            if wilor and self.webcam else
            "WiLoR supports hands only; calibrated fusion requires valid rig calibration."
            if wilor else
            f"{BODY_BACKEND_LABELS[backend]} uses the person lock and needs two calibrated views for 3D streaming."
            if person_locked_body else
            "All selected regions can use calibrated 3D when visible in at least two cameras.")

    def add_device_control(self, layout):
        combo = QComboBox()
        combo.setAccessibleName("Inference device")
        for label, device in (("Automatic", "auto"), ("CPU", "cpu"), ("GPU (CUDA)", "cuda")):
            combo.addItem(label, device)
        combo.setCurrentIndex(max(0, combo.findData(self.owner._wilor_options["device"])))
        self.owner.inference_device_combo = combo
        row = QHBoxLayout()
        row.addWidget(QLabel("Inference device"))
        row.addWidget(combo, 1)
        layout.insertLayout(0, row)
        combo.currentIndexChanged.connect(self._device_changed)
        self.body_filter = QComboBox()
        self.body_filter.setAccessibleName("Body filter")
        self.body_filter.addItem("Low-pass", "lowpass")
        self.body_filter.addItem("Kalman", "kalman")
        self.body_filter.setToolTip(
            "Filter calibrated 3D body landmarks. Kalman tracks position and velocity per visible point.")
        self.body_smoothing = QSpinBox()
        self.body_smoothing.setAccessibleName("Body smoothing")
        self.body_smoothing.setRange(0, 600)
        self.body_smoothing.setSingleStep(20)
        self.body_smoothing.setSuffix(" ms")
        self.body_smoothing.setSpecialValueText("Off")
        self.body_smoothing.setValue(180)
        self.body_smoothing.setToolTip("Smoothing for calibrated body landmarks. Higher values reduce jitter and add lag.")
        body_row = QHBoxLayout()
        body_row.addWidget(QLabel("Body filter"))
        body_row.addWidget(self.body_filter, 1)
        body_row.addWidget(self.body_smoothing)
        layout.insertLayout(1, body_row)
        self.body_filter.currentIndexChanged.connect(self.apply)
        self.body_smoothing.valueChanged.connect(self.apply)
        self._sync_choices()

    def _device_changed(self, _index):
        self.owner._wilor_options["device"] = self.owner.inference_device_combo.currentData()
        if self.webcam:
            self.changed()

    def _set_person_auto(self):
        blocked = self.person_combo.blockSignals(True)
        self.person_combo.setCurrentIndex(self.person_combo.findData("auto"))
        self.person_combo.blockSignals(blocked)
        if self.worker is not None:
            self.worker.choose_person(None)

    def _choose_rtmpose_files(self):
        paths = choose_rtmpose_paths(self.owner, self._rtmpose_paths)
        if paths is None:
            return False
        self._rtmpose_paths = paths
        return True

    def _choose_rtmo_file(self):
        path = choose_rtmo_path(self.owner, self._rtmo_path)
        if not path:
            return False
        self._rtmo_path = path
        return True

    def _body_changed(self, *_):
        backend = self.body_combo.currentData()
        cancelled = ((backend == "rtmpose" and not all(self._rtmpose_paths) and not self._choose_rtmpose_files())
                     or (backend == "rtmo" and not self._rtmo_path and not self._choose_rtmo_file()))
        if cancelled:
            self.body_combo.setCurrentIndex(self.body_combo.findData(self._applied_body_backend))
            return
        self.changed()

    def _change_body_files(self, *_):
        choose_file = self._choose_rtmo_file if self.body_backend == "rtmo" else self._choose_rtmpose_files
        if choose_file():
            self._set_person_auto()
            self.changed()

    def _person_changed(self, *_):
        if self.worker is not None:
            selected = self.person_combo.currentData()
            self.worker.choose_person(selected if isinstance(selected, int) else None)
        self.changed()

    def _show_people(self, people):
        present = [(self.person_combo.itemData(index), self.person_combo.itemText(index))
                   for index in range(2, self.person_combo.count())]
        current = self.person_combo.currentData()
        choices = [(ident, f"Person {number}") for ident, number in person_numbers(people).items()]
        if isinstance(current, int) and current not in people:
            choices.append((current, "Selected person (lost)"))
        if present == choices:
            return
        blocked = self.person_combo.blockSignals(True)
        while self.person_combo.count() > 2:
            self.person_combo.removeItem(2)
        for ident, label in choices:
            self.person_combo.addItem(label, ident)
            self.person_combo.model().item(self.person_combo.count() - 1).setEnabled(ident in people)
        self.person_combo.setCurrentIndex(self.person_combo.findData(current))
        self.person_combo.blockSignals(blocked)

    def changed(self, *_):
        if hasattr(self.owner, "_landmarks"):
            self.owner._landmarks.reset("Tracking selection changed; waiting for observations")
        backend = self.body_backend
        if backend != self._applied_body_backend:
            if self.person_combo.currentData() != "off":
                self._set_person_auto()
            self._applied_body_backend = backend
        self._sync_choices()
        self.error = None
        self._last_packet = None
        self.details.clear()
        self.owner.reset_kalman_filters()
        self.owner.update_3d_view([], [])
        if getattr(self.owner, "is_running", False):
            self.owner.broadcast_landmarks([], 0)
            self.owner.broadcast_joint_angles([])
            self.apply()
        self.capabilities()

    def capabilities(self):
        state = (self.model, self.body_backend, self.uses_regions, self.rig_available)
        if state == self._cap_state:
            return
        self._cap_state = state
        if self.webcam and hasattr(self.owner, "_show_calibration_notice"):
            self.owner._show_calibration_notice()
        checkbox = getattr(self.owner, "show_3d_checkbox", None)
        if checkbox is None:
            return
        if self.webcam:
            checkbox.setToolTip(
                "Choose MediaPipe to use the webcam rig calibration."
                if not self.supports_rig else
                ("Show calibrated rig 3D for the selected tracking regions."
                 if self.body_backend in BODY_BACKEND_LABELS else
                 "Show calibrated rig 3D for the selected MediaPipe regions.")
                if self.rig_available else
                "Rig 3D is disabled because calibration did not load; see the calibration notice above.")
        if not self.supports_rig:
            if self._saved_3d is None:
                self._saved_3d = checkbox.isChecked()
            if hasattr(self.owner, "_set_reconstruction_available"):
                self.owner._set_reconstruction_available(False)
            else:
                checkbox.setChecked(False)
                checkbox.setEnabled(False)
            for control in getattr(self.owner, "cam_enabled_checkboxes", []):
                control.setEnabled(False)
            self.owner.update_3d_view([], [])
        else:
            available = self.rig_available
            if hasattr(self.owner, "_set_reconstruction_available"):
                self.owner._set_reconstruction_available(available)
            else:
                checkbox.setEnabled(available)
            for control in getattr(self.owner, "cam_enabled_checkboxes", []):
                control.setEnabled(available)
            if self._saved_3d is not None:
                checkbox.setChecked(available and self._saved_3d)
                self._saved_3d = None

    def apply(self):
        if self._stopping:
            return
        self._sync_choices()
        enabled = self.enabled
        thread = getattr(self.owner, "_proc_thread", None)
        if thread is not None:
            thread.set_inference_enabled(enabled and not self.uses_regions)
        manager = self.manager()
        if manager is not None:
            manager.inference_enabled = bool(enabled)
        if not self.uses_regions or not enabled:
            self._last_packet = None
            if self.worker is not None:
                self.worker.configure(enabled=False)
            self.capabilities()
            return
        if manager is None:
            return
        if self.worker is not None and self.worker.manager is not manager:
            self.worker.request_stop()
            if self.worker.is_alive():
                self.owner.status_label.setText("Waiting for previous inference model to close…")
                return
            self.worker = None
        if self.worker is None or not self.worker.is_alive():
            self.worker = RegionInferenceWorker(manager, tracker=self.owner.tracker)
            self.worker.start()
        options = dict(getattr(self.owner, "_wilor_options", {}))
        options.setdefault("confidence", self.owner.min_det_spin.value())
        rtmpose = self.body_backend == "rtmpose"
        self.worker.configure(enabled=True, model=self.model, regions=self.regions,
                              detection=self.owner.min_det_spin.value(),
                              tracking=self.owner.min_track_spin.value(), wilor_options=options,
                              body_filter_method=self.body_filter.currentData(),
                              body_smoothing_seconds=self.body_smoothing.value() / 1000,
                              select_person=self.person_selection, body_backend=self.body_backend,
                              rtmpose_paths=self._rtmpose_paths if rtmpose else (),
                              rtmo_path=self._rtmo_path if self.body_backend == "rtmo" else None,
                              rtmpose_person_fallback=(self.body_backend in BODY_BACKEND_LABELS
                                                       and self.rtmpose_person_fallback.isChecked()),
                              estimate_left_shoulder=(self.body_backend in BODY_BACKEND_LABELS
                                                      and self.estimate_left_shoulder.isChecked()))
        self.capabilities()

    def start(self):
        self.owner._landmarks.reset("Waiting for fresh inference observations")
        self._stopping = False
        self._cap_state = None
        if isinstance(self.person_combo.currentData(), int):
            self.person_combo.setCurrentIndex(1)
        self.apply()
        if hasattr(self.owner, "_queue_display_refresh"):
            self.owner._queue_display_refresh()

    def stop(self):
        self.owner.view_3d_panel.clear()
        self.owner.landmark_panel.invalidate("Cameras stopped; history retained", clear_observations=True)
        self._stopping = True
        self._cap_state = None
        if self.worker is not None:
            self.worker.request_stop()
        self._last_packet = None

    def closing(self):
        self.stop()
        return self.worker is not None and self.worker.is_alive()

    def _render_raw(self, manager):
        if hasattr(self.owner, "analysis_tabs") and self.owner.analysis_tabs.currentIndex() != 0:
            return
        if manager is None:
            return
        for label, worker in zip(self.owner.video_labels, list(manager.workers)):
            frame, _ = worker.get_snapshot()
            if frame is None:
                label.clear()
                label.setText("Waiting for fresh camera frame")
            else:
                self._image(label, frame if self.owner.show_raw_video else np.zeros_like(frame))

    def _broadcast_rig_pose(self, packet):
        if packet.model != "mediapipe":
            return
        if self.person_selection and packet.person is None:
            return
        # Inference completion time includes variable model latency. Keep the
        # rig stream on the source receipt clock used by reconstructed points.
        timestamp = max((observation.timestamp for observation in packet.reconstructed
                         if observation.timestamp is not None), default=None)
        metadata = {}
        if getattr(packet, "left_shoulder_estimate_m", None) is not None:
            metadata["left_shoulder_estimate_m"] = packet.left_shoulder_estimate_m
        self.publish_calibrated_pose(packet.reconstructed, timestamp, subject_id=packet.subject_id,
                                     publish_hand_channels=self.person_selection or self.both_hands, **metadata)

    def broadcast_hand_label(self, label, hand_count):
        if self.owner.hand_preference == SINGLE_HAND_AS_RIGHT:
            return "Right" if hand_count == 1 else None
        return label if self.owner._hand_matches_preference(label) else None

    def publish_calibrated_pose(self, observations, timestamp, *, subject_id=None, publish_hand_channels=False,
                                left_shoulder_estimate_m=None):
        broadcaster = self.owner.broadcaster
        if not self.rig_available or (broadcaster is None and
                                      not (publish_hand_channels and self.owner.lsl_broadcaster is not None)):
            return
        body = None
        body_backend = None
        hands = {}
        hand_count = sum(observation.region == "hand" and observation.valid.any() for observation in observations)
        for observation in observations:
            if not observation.valid.any():
                continue
            points = np.where(observation.valid[:, None], observation.points, np.nan)
            if observation.region == "body":
                body = points
                body_backend = observation.key[0]
            elif observation.region == "hand":
                side = self.broadcast_hand_label(observation.key[-1], hand_count)
                if side in ("Left", "Right"):
                    hands[side.lower()] = points
        if publish_hand_channels:
            self.owner.broadcast_landmarks(list(hands.values()), len(hands))
            self.owner.broadcast_joint_angles([
                {"hand_index": index, "angles": finger_bend_angles(points, log=False), "label": side.title()}
                for index, (side, points) in enumerate(hands.items())])
        if broadcaster is not None and (body is not None or hands):
            stamp = timestamp if timestamp is not None else time.perf_counter()
            metadata = {"subject_id": subject_id} if subject_id is not None else {}
            if body_backend in BODY_BACKEND_LABELS:
                metadata["body_backend"] = body_backend
            if left_shoulder_estimate_m is not None:
                metadata["left_shoulder_estimate_m"] = left_shoulder_estimate_m
            broadcaster.send_rig_pose(self.owner.frame_count, stamp, body, hands, **metadata)

    @staticmethod
    def _image(label, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        label.setPixmap(QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)))

    def tick(self):
        """Return true when this controller has displayed the current frame."""
        if not self.owner.is_running:
            return False
        if self._stopping:
            self._render_raw(self.manager())
            return True
        enabled = self.enabled
        if not self.uses_regions:
            if not self.webcam:
                return False
            if enabled:
                return False
            self._render_raw(self.manager())
            self.details.clear()
            self.owner.hands_label.setText("Inference off")
            self.owner.fps_label.setText("Inference: off")
            if self.error:
                self.owner.status_label.setText(self.error)
            else:
                self.owner.status_label.setText("Cameras running · inference off")
            return True
        previous_error = self.worker.snapshot()[2] if self.worker is not None else None
        if previous_error and enabled:
            self.error = f"{self.model} inference unavailable: {previous_error}"
            self.owner.inference_checkbox.setChecked(False)
            self._render_raw(self.manager())
            self.owner.status_label.setText(self.error)
            return True
        self.apply()
        manager = self.manager()
        if not enabled:
            self.details.clear()
            self.owner.hands_label.setText("Inference off")
            self.owner.fps_label.setText("Inference: off")
            self._render_raw(manager)
            status = ("Cameras running · select Hands, Body, or Face"
                      if self.owner.inference_checkbox.isChecked() else "Cameras running · inference off")
            self.owner.status_label.setText(self.error or status)
            return True
        packet, state, error = self.worker.snapshot() if self.worker is not None else (None, "Waiting for model", None)
        if error:
            self.error = f"{self.model} inference unavailable: {error}"
            self.owner.inference_checkbox.setChecked(False)
            self._render_raw(manager)
            self.owner.status_label.setText(self.error)
            return True
        if packet is None or time.perf_counter() - packet.finished_at > 1.:
            self._show_people(())
            self.owner.status_label.setText(state + " · per-camera overlays")
            if self._last_packet is not None:
                self._last_packet = None
                self.owner.update_3d_view([], [])
                self.owner.landmark_panel.invalidate("Waiting for fresh observations", clear_observations=True)
            self.owner.hands_label.setText("Waiting for results")
            self.owner.fps_label.setText("Inference: waiting")
            self._render_raw(manager)
            return True
        images = packet.annotated if self.owner.show_raw_video else packet.overlays
        self._show_people(packet.people)
        by_source = dict(zip(packet.sources, images))
        sources = getattr(manager, "camera_indices", range(len(self.owner.video_labels)))
        for source, label in zip(sources, self.owner.video_labels):
            if self.owner.analysis_tabs.currentIndex() != 0:
                break
            frame = by_source.get(source)
            if frame is None:
                label.clear()
                label.setText("No inference frame")
            else:
                self._image(label, frame)
        counts = []
        for source, view in zip(packet.sources, packet.results):
            if not view:
                continue
            hands = sum(len(result.hands) for result in view.values())
            body = sum(len(getattr(result, "poses", ())) for result in view.values())
            face = sum(len(getattr(result, "faces", ())) for result in view.values())
            counts.append(f"Camera {source}: {hands} hands, {body} body, {face} face")
        if self.rig_available and packet.model == "mediapipe" and "hands" in packet.regions:
            right = next((item for item in packet.reconstructed
                          if item.region == "hand" and item.key[-1] == "Right"), None)
            visible = int(right.valid.sum()) if right is not None else 0
            counts.append(f"Right hand · calibrated: {visible}/21 points")
        self.details.setText("\n".join(counts))
        rig_status = ("Calibrated 3D active" if packet.reconstructed else "Rig 3D waiting for matching views"
                      if self.rig_available else "2D per camera")
        self.owner.hands_label.setText(rig_status)
        status = packet.person_status or (state + " · per-camera overlays · " + rig_status)
        if getattr(packet, "left_shoulder_estimate_m", None) is not None:
            status += " · torso estimated"
        self.owner.status_label.setText(status)
        self.owner.tracked_hand_label.setText("Per-camera counts")
        if self.rig_available and self.owner.show_3d_view and self.owner.analysis_tabs.currentIndex() == 0:
            panel = self.owner.view_3d_panel
            scene_key = (panel.interactive, id(panel.scene.workspace), self.owner.show_3d_top,
                         self.owner.show_3d_front, self.owner.show_3d_side, self.owner.show_3d_iso,
                         getattr(self.owner, "show_3d_palm", False))
            if packet is not self._last_packet or scene_key != self._scene_key:
                self.owner.update_3d_view([], [], regions=packet.reconstructed)
                self._scene_key = scene_key
        else:
            self._scene_key = None
        if packet is not self._last_packet:
            self.owner._landmarks.regions(packet)
            if self._last_packet is not None:
                dt = packet.finished_at - self._last_packet.finished_at
                if dt > 0:
                    self.owner.fps_label.setText(f"Inference: {1/dt:.1f} batches/s")
            else:
                self.owner.fps_label.setText("Inference: ready")
            self.owner.frame_count += 1
            self._broadcast_rig_pose(packet)
            self._last_packet = packet
        self.owner.frame_label.setText(f"Batches: {self.owner.frame_count}")
        stamps = [stamp for stamp in packet.received_at if stamp is not None]
        age = time.perf_counter() - min(stamps) if stamps else 0.
        self.owner.timing_label.setText(f"Inference frame age: {age*1000:.0f} ms")
        return True
