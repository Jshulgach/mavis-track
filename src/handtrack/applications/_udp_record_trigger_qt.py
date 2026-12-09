"""Outgoing recording triggers for the camera dashboards."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QFormLayout, QGroupBox, QLabel, QLineEdit

from handtrack.applications._dashboard_qt import DashboardStatus
from mavis_track._udp_record_trigger import (
    DEFAULT_RECORDING_PORT,
    LOCALHOST,
    parse_destinations,
    send_recording_event,
)


class UdpRecordingTrigger(QGroupBox):
    result = pyqtSignal(str, str, str)

    def __init__(self, parent=None):
        super().__init__("Outgoing recording triggers", parent)
        self.active = None
        self.latest_trial = None
        self.pending_start = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="udp-record-trigger")
        self.enabled = QCheckBox("Send start and stop over UDP")
        self.destinations = QLineEdit(str(DEFAULT_RECORDING_PORT))
        self.destinations.setPlaceholderText("5016, 5017, 192.168.1.10:5016")
        self.destinations.setEnabled(False)
        self.enabled.toggled.connect(self.destinations.setEnabled)
        self.status = QLabel("Separate destinations with commas. A bare port uses localhost.")
        self.status.setWordWrap(True)
        self.live_status = DashboardStatus("UDP recording triggers enabled")
        self.live_status.hide()
        self.enabled.toggled.connect(self.live_status.setVisible)
        layout = QFormLayout(self)
        layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
        layout.addRow(self.enabled)
        layout.addRow("Destination ports or addresses", self.destinations)
        layout.addRow(self.status)
        self.result.connect(self.show_result)

    def start(self, recorder, listener_port=None):
        self.latest_trial = None
        if not self.enabled.isChecked():
            return
        try:
            destinations = parse_destinations(self.destinations.text())
            if (LOCALHOST, listener_port) in destinations:
                raise ValueError("The outgoing destination must differ from this dashboard's listen port.")
        except ValueError as error:
            self.set_status("UDP trigger settings invalid", str(error))
            return
        trial_id = uuid4().hex
        self.latest_trial = trial_id
        directory = recorder.directory
        name = directory.parent.name if directory.name == "video" else directory.name
        self.active = (destinations, trial_id, name)
        self.pending_start = Event()
        self.submit("start", self.active)

    def stop(self):
        if self.active is not None:
            self.pending_start.set()
            self.submit("stop", self.active)
            self.active = None
            self.pending_start = None

    def submit(self, action, target):
        destinations, trial_id, name = target
        cancel = self.pending_start if action == "start" else None
        self.set_status(f"Sending UDP {action} to {len(destinations)} destination(s)...")

        def send():
            try:
                replies = send_recording_event(destinations, action, trial_id, name, cancel=cancel)
            except OSError as error:
                self.result.emit(trial_id, f"UDP {action} failed", str(error))
                return
            if cancel is not None and cancel.is_set():
                return
            count = sum(bool(reply.get("ok")) for reply in replies.values())
            details = []
            for (host, port), reply in replies.items():
                info = reply.get("directory", "Acknowledged") if reply.get("ok") else reply.get("error", "Rejected")
                details.append(f"{host}:{port} - {info}")
            self.result.emit(trial_id, f"UDP {action}: {count}/{len(destinations)} acknowledged", chr(10).join(details))

        self.executor.submit(send)

    def show_result(self, trial_id, text, detail):
        if trial_id == self.latest_trial:
            self.set_status(text, detail)

    def set_status(self, text, detail=""):
        self.status.setText(text + (chr(10) + detail if detail else ""))
        self.live_status.setText(text)
        self.live_status.setToolTip(detail or text)

    def set_busy(self, busy):
        self.enabled.setEnabled(not busy)
        self.destinations.setEnabled(not busy and self.enabled.isChecked())

    def shutdown(self):
        self.stop()
        self.executor.shutdown(wait=False)
