"""Offline reprojection inspection for MAVIS Studio, with no live camera or UDP side effects."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ._constrained_hand import estimate_hand
from ._hand_recovery import short_bridges
from ._offline_hands import reprocess
from ._playback_emg_qt import EmgStrip
from ._recent_recordings import RECORDING_ERRORS
from ._reprojection import Review, read_manifest
from ._studio_qt import PlaybackPage, StudioWindow

MINT, GOLD, PINK, WHITE = "#42e1c3", "#ffbd64", "#ff809a", "#eef4ff"
CAM = ["#74bcff", "#bb99ff", "#55dbc9", "#f1ac69"]
FINGERS = ("#ffb36b", "#55e3cc", "#74baff", "#bb9cff", "#ff82ab")
ESTIMATE = "#ffcf67"
MODELED = "#d7a0ff"


def bone_color(d, j):
    if d.mode == "combined" and j >= 33:
        j -= 33
    elif d.mode != "hand":
        return MINT
    return FINGERS[(j - 1) // 4] if j else WHITE


PANEL, LINE, MUTED = "#121e30", "#2b4058", "#a7bcd4"


def pen(p, color, width=1.0, dashed=False):
    p.setPen(QPen(QColor(color), width, Qt.DashLine if dashed else Qt.SolidLine, Qt.RoundCap))
    p.setBrush(Qt.NoBrush)


def dot(p, pt, color, r, filled=True):
    pen(p, color, 2)
    if filled:
        p.setBrush(QColor(color))
    p.drawEllipse(pt, float(r), float(r))


def text(p, x, y, label, color=WHITE):
    p.setPen(QColor(color))
    p.drawText(QPointF(x, y), label)


class Rig(QWidget):
    def __init__(self, viewer):
        super().__init__()
        self.v = viewer
        self.setMinimumSize(280, 205)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self.reset()

    def reset(self):
        self.az, self.el, self.zoom = -0.46, 0.55, 1.0
        self.pan = QPointF()
        self.update()

    def mousePressEvent(self, e):
        self.start = e.pos()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, e):
        self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        d = e.pos() - self.start
        self.start = e.pos()
        if e.buttons() & Qt.RightButton:
            self.pan += QPointF(d)
        else:
            self.az += d.x() / 140
            self.el = np.clip(self.el - d.y() / 140, -1.56, 1.56)
        self.update()

    def wheelEvent(self, e):
        self.zoom = np.clip(self.zoom * 1.18 ** (e.angleDelta().y() / 120), 0.35, 20.0)
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.reset()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(PANEL))
        v, d = self.v, self.v.data
        if d is None:
            return
        i, j = v.i, v.j
        diagnostic = v.diagnostics.isChecked()
        w, h = self.width(), self.height()
        ca, sa, ce, se = np.cos(self.az), np.sin(self.az), np.cos(self.el), np.sin(self.el)
        rot = np.array([[ca, 0, -sa], [-se * sa, ce, -se * ca]]) @ d.R[min(2, len(d.R) - 1)]
        projected = v.bounds @ rot.T
        center = (projected.min(0) + projected.max(0)) * 0.5
        span = np.maximum(0.1, np.ptp(projected, axis=0))
        scale = min((w - 80) / span[0], (h - 85) / span[1]) * self.zoom
        follow = v.focus.isChecked()
        if follow:
            center = rot @ v.target
            if d.mode == "hand":
                anchor = v.display_pose()[[0, 5, 9, 13, 17]]
                valid = np.isfinite(anchor).all(1)
                if valid.any():
                    center = rot @ np.mean(anchor[valid], axis=0)
                scale = min(w, h) * 4.25 * self.zoom
            else:
                scale = min(w, h) * (3.0 if d.mode == "face" else 1.35) * self.zoom

        def at(x):
            a, b = (rot @ x - center) * scale
            return QPointF(w / 2 + a, h / 2 + b) + self.pan

        def line(a, b, color, width=1.0, dashed=False):
            if np.isfinite([a, b]).all():
                pen(p, color, width, dashed)
                p.drawLine(at(a), at(b))

        # Metric reference grid oriented with camera 2.
        def grid(x, z):
            if follow and d.mode == "hand":
                return rot.T @ (center + np.array([x, z]) * 0.25)
            return v.center + np.array([x, 0.32, z]) @ d.R[min(2, len(d.R) - 1)]

        for n in range(-8, 9):
            line(grid(n * 0.1, -0.8), grid(n * 0.1, 0.8), "#21354a")
            line(grid(-0.8, n * 0.1), grid(0.8, n * 0.1), "#21354a")
        point = d.xyz[i, j]
        for c, eye in enumerate(d.centers):
            if not diagnostic:
                break
            color = CAM[c % len(CAM)]
            corners = v.frusta[c]
            for a, b in zip(corners, np.roll(corners, 1, axis=0)):
                line(eye, a, color)
                line(a, b, color)
            dot(p, at(eye), color, 3)
            z = at(eye)
            text(p, z.x() + 7, z.y() - 6, f"C{d.cameras[c]}", color)
            xy = d.pixels[i, c, j]
            if v.rays.isChecked() and np.isfinite(xy).all():
                ray = d.rays(c, [xy])[0]
                dist = np.linalg.norm((point if np.isfinite(point).all() else v.target) - eye)
                active = d.used[i, c, j]
                line(eye, eye + ray * (dist + 0.08), color, 2.1 if active else 1, not active)
        estimated = v.estimated()
        for pose, col, width in [(d.baseline[i], PINK, 2.0), (v.display_pose(), MINT, 3.0)]:
            if col == PINK and not (diagnostic and v.ghost.isChecked()):
                continue
            for a, b in d.edges:
                bridge = col == MINT and (estimated[a] or estimated[b])
                line(
                    pose[a],
                    pose[b],
                    v.estimate_color() if bridge else bone_color(d, b) if col == MINT else col,
                    width + (0.7 if follow else 0),
                    col == PINK or bridge,
                )
            for k in d.nodes:
                if np.isfinite(pose[k]).all():
                    if col == MINT and estimated[k]:
                        dot(p, at(pose[k]), v.estimate_color(), 4, False)
                        continue
                    dot(
                        p,
                        at(pose[k]),
                        bone_color(d, k) if col == MINT else col,
                        5 if k == j else 3,
                        col == MINT,
                    )
        if diagnostic and np.isfinite(point).all():
            if v.alternative is not None and v.ghost.isChecked():
                prior = v.alternative
                dot(p, at(prior), "#b49bff", 8, False)
                line(prior, point, "#b49bff", 2.0, True)
            dot(p, at(point), GOLD, 8, False)
            line(point, v.display_pose()[j], GOLD, 1.5, True)
            if v.spread.isChecked():
                axes = d.sensitivity(i, j)
                if axes is not None:
                    t = np.linspace(0, 2 * np.pi, 40)
                    pen(p, "#9dd8ff", 1.1)
                    for a, b in [(0, 1), (1, 2), (0, 2)]:
                        p.drawPolyline(
                            QPolygonF(
                                [at(point + axes[:, a] * np.cos(u) + axes[:, b] * np.sin(u)) for u in t]
                            )
                        )
        title = "CALIBRATED RIG" if diagnostic else d.side.upper() if d.mode == "hand" else d.mode.upper()
        text(p, 13, 22, f"3D   /   {title}", MUTED)
        if estimated.any():
            text(
                p,
                13,
                42,
                f"{d.visible[i].sum()} measured  ·  {estimated.sum()} "
                + ("modeled" if v.model.isChecked() else "interpolated")
                + " (dashed)",
                v.estimate_color(),
            )
        elif not d.visible[i].any():
            text(p, max(12, w / 2 - 85), h / 2, "No 3D measurements", MUTED)
        else:
            text(p, w - 108, 22, f"{d.visible[i].sum()} / {len(d.visible[i])} points", MINT)
        text(p, 13, h - 13, "Orbit  ·  Right-drag to pan  ·  Wheel to zoom", MUTED)


class Camera(QWidget):
    def __init__(self, viewer, c):
        super().__init__()
        self.v, self.c = viewer, c
        self.setMinimumSize(125, 90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setToolTip("Double-click to expand or restore camera views")

    def mouseDoubleClickEvent(self, e):
        self.v.enlarge(self.c)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#070e18"))
        v, c = self.v, self.c
        d, i, j = v.data, v.i, v.j
        if d is None:
            return
        w, h = self.width(), self.height()
        detailed = v.diagnostics.isChecked()
        img = v.images[c]
        if img is None:
            text(p, 10, 48, "Video unavailable", MUTED)
        else:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            raw, filtered, base = d.project(c, [d.xyz[i, j], d.filtered[i, j], d.baseline[i, j]])
            if d.mode == "hand" and v.model.isChecked():
                filtered = raw
            obs = d.pixels[i, c, j]
            iw, ih = d.sizes[c]
            scale = min(w / iw, (h - 27) / ih)
            off = np.array([(w - iw * scale) / 2, 27 + (h - 27 - ih * scale) / 2])
            target = obs if np.isfinite(obs).all() else raw
            if d.mode == "hand" and v.crop.isChecked():
                target = v.crop_centers[c][i]
            if (
                v.crop.isChecked()
                and np.isfinite(target).all()
                and (target >= 0).all()
                and (target < d.sizes[c]).all()
            ):
                scale *= 2.9 if d.mode == "hand" else 2.5
                off = np.clip(
                    [w / 2, (h + 27) / 2] - target * scale, [w - iw * scale, h - ih * scale], [0, 27]
                )
            rect = QRectF(*off, iw * scale, ih * scale)
            p.save()
            p.setClipRect(rect.intersected(QRectF(0, 27, w, h - 27)))
            p.drawImage(rect, img)
            if v.light.isChecked():
                p.setCompositionMode(QPainter.CompositionMode_Plus)
                p.drawImage(rect, img)
                p.setCompositionMode(QPainter.CompositionMode_SourceOver)

            def pt(x):
                return QPointF(*(x * scale + off))

            if v.overlay.isChecked():
                pose = d.project(c, v.display_pose())
                estimated = v.estimated()
                pen(p, MINT, 1.8)
                for a, b in d.edges:
                    if np.isfinite(pose[[a, b]]).all():
                        bridge = estimated[a] or estimated[b]
                        pen(p, v.estimate_color() if bridge else bone_color(d, b), 2.1, bridge)
                        p.drawLine(pt(pose[a]), pt(pose[b]))
                if d.mode == "hand":
                    for k in d.nodes:
                        if np.isfinite(pose[k]).all():
                            dot(
                                p,
                                pt(pose[k]),
                                v.estimate_color() if estimated[k] else bone_color(d, k),
                                2.0,
                                not estimated[k],
                            )
            if v.overlay.isChecked() and detailed:
                if np.isfinite(obs).all():
                    if np.isfinite(raw).all():
                        pen(p, WHITE, 1.5)
                        p.drawLine(pt(obs), pt(raw))
                    dot(p, pt(obs), WHITE, 3)
                if np.isfinite(raw).all():
                    dot(p, pt(raw), GOLD, 8, False)
                if np.isfinite(base).all() and v.ghost.isChecked():
                    dot(p, pt(base), PINK, 6, False)
                if v.alternative is not None and v.ghost.isChecked():
                    previous = d.project(c, [v.alternative])[0]
                    if np.isfinite(previous).all():
                        dot(p, pt(previous), "#b49bff", 10, False)
                if np.isfinite(filtered).all():
                    dot(p, pt(filtered), MINT, 4)
            p.restore()
        p.fillRect(0, 0, w, 27, QColor(PANEL))
        text(p, 10, 18, f"CAM {d.cameras[c]}", CAM[c % len(CAM)])
        text(p, 74, 18, v.cam_status[c] if detailed else "", WHITE if d.used[i, c, j] else MUTED)


def stamp(i, hz):
    seconds = i / hz
    return f"{int(seconds // 60):02}:{seconds % 60:05.2f}"


class Timeline(QWidget):
    def __init__(self, viewer):
        super().__init__()
        self.v = viewer
        self.setFixedHeight(54)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(
            "Click to seek or drag to scrub. Enable Diagnostics to see and select gap or discrepancy markers."
        )

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(PANEL))
        d = self.v.data
        if d is None:
            return
        w = self.width() - 20
        scale = w / max(1, len(d.sdk) - 1)
        for a, b in self.v.runs:
            p.fillRect(int(10 + a * scale), 28, max(1, int((b - a) * scale)), 5, QColor("#347672"))
        if d.mode == "hand":
            if self.v.diagnostics.isChecked():
                for a, b in self.v.retry_runs:
                    p.fillRect(int(10 + a * scale), 28, max(1, int((b - a) * scale)), 5, QColor("#76beff"))
            if self.v.bridge.isChecked():
                for a, b in self.v.bridge_runs:
                    p.fillRect(int(10 + a * scale), 34, max(1, int((b - a) * scale)), 3, QColor(ESTIMATE))
            if self.v.model.isChecked():
                for a, b in self.v.model_runs:
                    p.fillRect(int(10 + a * scale), 34, max(1, int((b - a) * scale)), 4, QColor(MODELED))
        for k, j in d.events if self.v.diagnostics.isChecked() else ():
            x = int(10 + k * scale)
            p.fillRect(x, 5, 2, 24, QColor(PINK))
        p.fillRect(int(10 + self.v.i * scale) - 1, 2, 3, 34, QColor(WHITE))
        for n in range(7):
            text(p, 10 + n * (w - 58) / 6, 49, stamp(d.times[round((len(d.sdk) - 1) * n / 6)], 1), MUTED)

    def mousePressEvent(self, e):
        self.seek(e, True)

    def mouseMoveEvent(self, e):
        self.seek(e, False)

    def seek(self, e, snap):
        d = self.v.data
        if d is None:
            return
        f = (e.x() - 10) / max(1, self.width() - 20)
        i = round(f * (len(d.sdk) - 1))
        if snap and d.events and self.v.diagnostics.isChecked():
            k, j = min(d.events, key=lambda pair: abs(i - pair[0]))
            if abs(i - k) * self.width() / len(d.sdk) < 5:
                self.v.joint.setCurrentIndex(d.joints.index(j))
                i = k
        self.v.seek(i)


class Decoder:
    """One owner thread for capture handles. Seek by recorded per-camera index."""

    def __init__(self, data):
        self.data = data
        self.readers = [None] * len(data.videos)
        self.position = [0] * len(data.videos)

    def read(self, i):
        images = []
        for c, path in enumerate(self.data.videos):
            index = int(self.data.index[i, c])
            if index < 0:
                images.append(None)
                continue
            cap = self.readers[c]
            if cap is None:
                cap = self.readers[c] = cv2.VideoCapture(
                    str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
                )
            ok = cap.isOpened()
            if self.position[c] != index:
                ok = ok and cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read() if ok else (False, None)
            if (
                not ok
                or frame.shape[1::-1] != tuple(self.data.sizes[c])
                or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index - 1) > 0.5
            ):
                self.position[c] = -1
                images.append(None)
                continue
            self.position[c] = index + 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(
                QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
            )
        return images

    def close(self):
        for cap in self.readers:
            if cap is not None:
                cap.release()


class ReprojectionPage(PlaybackPage):
    def __init__(self, path):
        takes = read_manifest(path)
        initial = Review(*takes[0])
        super().__init__()
        self.recording = (
            path,
            initial.name,
            f"{len(initial.videos)} cameras · {len(initial.sdk) / initial.hz:.1f} s",
        )
        self.job = None
        self.stop_job = threading.Event()
        self.progress = [0]
        self.compare = None
        self.data = self.decoder = self.pending = None
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="review-video")
        self.alternative = None
        self.i = self.want = 0
        self.j = 11
        self.images = [None] * 4
        self.cam_status = [""] * 4
        self.playing = False
        self.large = None
        self.timer.timeout.connect(self.tick)
        layout = self.content

        def bar(parent):
            row = QHBoxLayout()
            row.setSpacing(8)
            parent.addLayout(row)
            return row

        def button(row, label, slot):
            b = QPushButton(label)
            b.clicked.connect(lambda: slot())
            row.addWidget(b)
            return b

        def check(row, label, on=True):
            b = QCheckBox(label)
            b.setChecked(on)
            b.toggled.connect(self.redraw)
            row.addWidget(b)
            return b

        header = self.header
        self.model = check(header, "Hand model", False)
        self.model.setToolTip(
            "Adapt to gap duration and motion between raw 3D anchors. Require camera support, "
            "segment lengths and bend limits. M jumps to the next estimate."
        )
        self.model_next = button(header, "Next estimate", self.next_estimate)
        self.model_next.setToolTip("Next modeled interval for the selected landmark (M)")
        header.addStretch()
        self.take = QComboBox()
        self.take.setMinimumWidth(128)
        header.addWidget(self.take)
        self.take.setMaximumWidth(300)
        self.diagnostics = button(header, "Diagnostics", lambda: None)
        self.diagnostics.setCheckable(True)
        self.diagnostics.toggled.connect(self.show_diagnostics)
        self.analysis_bar = QWidget()
        layout.addWidget(self.analysis_bar)
        analysis = QHBoxLayout(self.analysis_bar)
        analysis.setContentsMargins(0, 0, 0, 0)
        analysis.addWidget(QLabel("Landmark"))
        self.joint = QComboBox()
        self.joint.setMaximumWidth(190)
        self.joint.currentIndexChanged.connect(self.select_joint)
        analysis.addWidget(self.joint)
        self.event = QComboBox()
        self.event.setEditable(True)
        self.event.lineEdit().setReadOnly(True)
        self.event.lineEdit().setPlaceholderText("Jump to event…")
        self.event.lineEdit().setStyleSheet("color:#e9f1ff;background:transparent")
        self.event.setMinimumWidth(220)
        self.event.activated.connect(self.jump)
        analysis.addWidget(self.event)
        analysis.addStretch()
        self.bridge = check(analysis, "Bridge ≤100 ms", False)
        self.bridge.setToolTip(
            "Show short interpolated gaps as dashed gold segments. Excluded from measurements."
        )
        self.bridge.toggled.connect(lambda enabled: self.change_estimates(self.bridge, enabled))
        self.model.toggled.connect(lambda enabled: self.change_estimates(self.model, enabled))
        self.variant = QComboBox()
        self.variant.addItems(["Original", "Reprocessed"])
        self.variant.activated.connect(self.switch_result)
        analysis.addWidget(self.variant)
        self.reprocess = button(analysis, "Reprocess…", self.process)
        self.analysis_bar.hide()
        split = QSplitter()
        layout.addWidget(split, 1)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        row = bar(ll)
        self.overlay = check(row, "Overlay")
        self.crop = check(row, "Shoulder zoom", False)
        self.light = check(row, "Brighten")
        row.addStretch()
        self.hint = QLabel("Double-click to expand")
        self.hint.setStyleSheet("color:#a7bcd4")
        row.addWidget(self.hint)
        self.grid = QGridLayout()
        self.grid.setSpacing(6)
        ll.addLayout(self.grid, 1)
        self.cams = []
        self.cols = 2
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        row = bar(rl)
        self.rays = check(row, "Rays")
        self.ghost = check(row, "Baseline")
        self.spread = check(row, "3 px sensitivity", False)
        self.spread.setToolTip("Linearized 3D sensitivity to 3 px image error, not statistical confidence")
        self.focus = check(row, "Focus", False)
        self.reset_btn = None
        row.addStretch()
        self.rig = Rig(self)
        self.reset_btn = button(row, "Reset", self.rig.reset)
        rl.addWidget(self.rig, 1)
        self.metrics = QLabel()
        self.metrics.setStyleSheet("background:#142439;padding:10px;border-radius:5px;")
        self.metrics.setWordWrap(True)
        self.metrics.setMinimumHeight(110)
        rl.addWidget(self.metrics)
        self.right = right
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setSizes([815, 585])
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        layout.addWidget(self.legend)
        self.emg = EmgStrip()
        layout.addWidget(self.emg)
        self.timeline = Timeline(self)
        layout.addWidget(self.timeline)
        row = bar(layout)
        self.play = button(row, "Play", self.toggle)
        self.play.setObjectName("play")
        button(row, "−1", lambda: self.seek(self.i - 1))
        button(row, "+1", lambda: self.seek(self.i + 1))
        self.speed = QComboBox()
        self.speed.addItems(["0.1×", "0.25×", "0.5×", "1×"])
        self.speed.setCurrentIndex(3)
        self.speed.currentIndexChanged.connect(self.restart)
        row.addWidget(self.speed)
        self.clock = QLabel()
        row.addWidget(self.clock)
        row.addStretch()
        self.prev_btn = button(row, "Previous event", lambda: self.event_step(-1))
        self.next_btn = button(row, "Next event", lambda: self.event_step(1))
        self.recovered_btn = button(row, "Next recovery", self.next_recovery)
        self.recovered_btn.setToolTip("Jump to the next stretch recovered from multiple cameras (R)")
        button(row, "Replay ±1 s", self.loop)
        self.diagnostic_controls = (
            self.analysis_bar,
            self.metrics,
            self.ghost,
            self.rays,
            self.spread,
            self.prev_btn,
            self.next_btn,
        )
        for key, fn in [
            ("Space", self.toggle),
            ("Left", lambda: self.seek(self.i - 1)),
            ("Right", lambda: self.seek(self.i + 1)),
            ("N", lambda: self.event_step(1)),
            ("P", lambda: self.event_step(-1)),
            ("R", self.next_recovery),
            ("M", self.next_estimate),
        ]:
            self.playback_shortcut(key, fn)
        self.take.currentIndexChanged.connect(self.choose)
        self.load_bundle(takes, initial)

    def playback_shown(self):
        self.timer.start(10)

    def choose(self, n):
        try:
            d = Review(*self.takes[n])
        except RECORDING_ERRORS as exc:
            QMessageBox.warning(self, "Could not load take", str(exc))
            self.take.blockSignals(True)
            self.take.setCurrentIndex(getattr(self, "current", -1))
            self.take.blockSignals(False)
            return
        self.current = n
        self.original = d
        self.compare = None
        previous = self.data
        matched = (
            previous is not None
            and d.mode == previous.mode == "hand"
            and d.videos == previous.videos
            and np.array_equal(d.sdk, previous.sdk)
            and np.array_equal(d.index, previous.index)
        )
        self.activate(d, self.i if matched else None)

    def load_bundle(self, takes, d):
        self.takes = takes
        self.take.blockSignals(True)
        self.take.clear()
        self.take.addItems([str(t["name"]) for _, t in takes])
        self.take.blockSignals(False)
        self.current = 0
        self.original = d
        self.compare = None
        self.activate(d)

    def show_diagnostics(self, enabled):
        if self.data is None:
            return
        d = self.data
        for widget in self.diagnostic_controls:
            widget.setVisible(enabled)
        self.event.setVisible(enabled and bool(d.events))
        self.bridge.setVisible(enabled and d.mode == "hand")
        self.prev_btn.setVisible(enabled and bool(d.events))
        self.next_btn.setVisible(enabled and bool(d.events))
        self.variant.setVisible(enabled and self.compare is not None)
        self.reprocess.setVisible(enabled and d.mode in ("hand", "video"))
        self.reprocess.setEnabled(d.calibrated and len(d.videos) >= 2)
        self.reprocess.setToolTip(
            "Needs two calibrated views"
            if not self.reprocess.isEnabled()
            else "Compare an offline hand reconstruction"
        )
        self.joint.setVisible(d.mode != "video")
        self.analysis_bar.layout().itemAt(0).widget().setVisible(d.mode != "video")
        self.update_info()

    def activate(self, d, at=None):
        self.pause()
        preserve = at is not None and self.data is not None and d.mode == self.data.mode == "hand"
        self.data = d
        self.emg.bind(d.emg)
        self.model.setVisible(d.mode == "hand")
        self.model_points = self.model_cameras = None
        self.model_runs = ()
        self.bridges = short_bridges(d) if d.mode == "hand" else None
        if self.decoder is not None:
            self.pool.submit(self.decoder.close)
        self.decoder = Decoder(d)
        self.loaded = -1
        self.i = self.want = 0 if at is None else at
        count = len(d.videos)
        self.images = [None] * count
        self.cam_status = [""] * count
        self.large = None
        self.hint.setText("Double-click to expand")
        for cam in self.cams:
            self.grid.removeWidget(cam)
            cam.hide()
            cam.deleteLater()
        self.cams = [Camera(self, c) for c in range(count)]
        self.cols = int(np.ceil(np.sqrt(count)))
        for c, cam in enumerate(self.cams):
            self.grid.addWidget(cam, c // self.cols, c % self.cols)
        self.right.setVisible(d.mode != "video")
        self.crop.setVisible(d.mode != "video")
        self.crop.setText("Hand zoom" if d.mode == "hand" else "Zoom to point")
        if not preserve:
            self.crop.setChecked(d.mode == "hand")
        if d.mode == "hand":
            self.crop_centers = self.hand_framing(d)
        self.overlay.setVisible(d.mode != "video")
        if not preserve:
            self.focus.setChecked(d.mode in ("hand", "face"))
        same_hand = d is self.compare and self.original.mode == "hand" and self.original.side == d.side
        self.ghost.setText(
            "Original"
            if same_hand or d.reacquired.any()
            else "Baseline"
            if d.mode == "shoulders"
            else "Raw pose"
        )
        self.ghost.setChecked(d.mode == "shoulders" or same_hand)
        self.rays.setChecked(d.mode != "hand")
        self.variant.setCurrentIndex(int(d is self.compare))
        self.center = d.centers.mean(0)
        self.frusta = [
            eye + 0.15 * d.rays(c, [[0, 0], [w, 0], [w, h], [0, h]])
            for c, (eye, (w, h)) in enumerate(zip(d.centers, d.sizes))
        ]
        markers = []
        for j in d.nodes:
            p = d.xyz[:, j]
            mask = np.isfinite(p).all(1)
            if mask.any():
                markers.append(np.median(p[mask], axis=0))
        self.target = np.median(markers, axis=0) if markers else self.center
        self.bounds = np.vstack([d.centers, *self.frusta, self.target, *markers])
        self.center = (self.bounds.max(0) + self.bounds.min(0)) / 2
        self.event.clear()
        for num, (i, j) in enumerate(d.events):
            value = f"{d.delta[i, j - 11] * 1000:.0f} mm" if d.mode == "shoulders" else "gap"
            self.event.addItem(
                f"{num + 1}/{len(d.events)}  {stamp(d.times[i], 1)}  {d.labels[d.joints.index(j)]}  {value}"
            )
        self.joint.blockSignals(True)
        self.joint.clear()
        self.joint.addItems(d.labels)
        self.joint.blockSignals(False)
        if not preserve:
            self.rig.reset()
        self.timeline.setToolTip(
            "Drag to scrub. Green shows selected joint coverage. Pink marks differences over 100 mm."
            if d.mode == "shoulders"
            else "Drag to scrub. Green shows selected joint coverage. Pink marks a measurement gap of at least 100 ms."
        )
        if d.mode == "shoulders" and d.events and at is None:
            self.jump(0)
        else:
            idx = 8 if d.mode == "hand" else 1 if d.mode == "face" else 0
            if preserve:
                idx = self.j
            self.joint.setCurrentIndex(idx)
            self.select_joint(idx)
            if at is None and d.mode == "hand":
                self.seek(int(np.argmax(d.visible.sum(1))))
        self.show_diagnostics(self.diagnostics.isChecked())

    @staticmethod
    def hand_framing(d):
        """Follow the palm in every camera. Hold only the crop during dropouts."""
        palm = d.filtered[:, [0, 5, 9, 13, 17]]
        anchor = np.nansum(palm, axis=1) / np.maximum(1, np.isfinite(palm).sum(axis=1))
        anchor[~np.isfinite(palm).all(2).any(1)] = np.nan
        centers = []
        for c in range(len(d.videos)):
            xy = d.project(c, anchor)
            seen = np.isfinite(d.pixels[:, c]).all(2)
            fallback = ~np.isfinite(xy).all(1) & seen.any(1)
            if fallback.any():
                xy[fallback] = np.nanmedian(d.pixels[fallback, c], axis=1)
            valid = np.flatnonzero(np.isfinite(xy).all(1))
            if valid.size:
                indices = np.maximum.accumulate(
                    np.where(np.isfinite(xy).all(1), np.arange(len(xy)), valid[0])
                )
                xy = xy[indices]
                xy[np.abs(d.times - d.times[indices]) > 0.25] = np.nan
            centers.append(xy)
        return centers

    def change_estimates(self, control, enabled):
        if self.data is None or self.data.mode != "hand":
            return
        if enabled:
            other = self.model if control is self.bridge else self.bridge
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self.select_joint(self.joint.currentIndex())

    def next_estimate(self):
        if self.data.mode != "hand":
            return
        self.model.setChecked(True)
        if len(self.model_runs):
            pos = np.searchsorted(self.model_runs[:, 0], self.want, side="right")
            a, b = self.model_runs[pos % len(self.model_runs)]
            self.seek((a + b - 1) // 2)

    def estimate_color(self):
        return MODELED if self.model.isChecked() else ESTIMATE

    def estimated(self):
        if self.model_points is not None and self.model.isChecked():
            return self.model_cameras[self.i] >= 0
        if self.bridges is not None and self.bridge.isChecked():
            return np.isfinite(self.bridges[self.i]).all(1)
        return np.zeros(len(self.data.visible[self.i]), bool)

    def display_pose(self):
        pose = self.data.filtered[self.i]
        if self.model_points is not None and self.model.isChecked():
            # The constrained fit is tied to the current frame's raw anchors. Mixing
            # it with a delayed display filter would stretch moving fingers.
            return np.where(self.estimated()[:, None], self.model_points[self.i], self.data.xyz[self.i])
        if self.bridges is None or not self.bridge.isChecked():
            return pose
        return np.where(self.estimated()[:, None], self.bridges[self.i], pose)

    def select_joint(self, n):
        if self.data is None or n < 0:
            return
        self.j = self.data.joints[n]
        present = self.data.visible[:, self.j]
        self.runs = np.flatnonzero(np.diff(np.r_[False, present, False])).reshape(-1, 2)
        if self.data.mode == "hand":
            recovered = self.data.reacquired[:, self.j]
            interpolated = np.isfinite(self.bridges[:, self.j, 0])
            self.retry_runs = np.flatnonzero(np.diff(np.r_[False, recovered, False])).reshape(-1, 2)
            self.bridge_runs = np.flatnonzero(np.diff(np.r_[False, interpolated, False])).reshape(-1, 2)
            if self.model.isChecked():
                if self.model_points is None:
                    self.model_points, self.model_cameras = estimate_hand(self.data)
                modeled = self.model_cameras[:, self.j] >= 0
                self.model_runs = np.flatnonzero(np.diff(np.r_[False, modeled, False])).reshape(-1, 2)
                self.modeled_count = int(modeled.sum())
        self.update_info()

    def next_recovery(self):
        if self.data.mode == "hand" and len(self.retry_runs):
            pos = np.searchsorted(self.retry_runs[:, 0], self.want, side="right")
            a, b = self.retry_runs[pos % len(self.retry_runs)]
            self.seek((a + b - 1) // 2)

    def jump(self, n):
        if self.data.events:
            i, j = self.data.events[n]
            idx = self.data.joints.index(j)
            self.joint.setCurrentIndex(idx)
            self.select_joint(idx)
            self.event.setCurrentIndex(n)
            self.seek(i)

    def event_step(self, step):
        events = self.data.events
        if events:
            from bisect import bisect_left, bisect_right

            current = (self.want, self.j)
            pos = bisect_right(events, current) if step > 0 else bisect_left(events, current) - 1
            self.jump(int(pos) % len(events))

    def enlarge(self, c):
        self.large = None if self.large == c else c
        for k, cam in enumerate(self.cams):
            self.grid.removeWidget(cam)
            cam.setVisible(self.large in (k, None))
            if self.large is None:
                self.grid.addWidget(cam, k // self.cols, k % self.cols)
            elif k == c:
                self.grid.addWidget(cam, 0, 0, self.cols, self.cols)
        self.hint.setText("Double-click to restore" if self.large is not None else "Double-click to expand")

    def pause(self):
        self.playing = False
        self.play.setText("Play")

    def seek(self, i):
        self.pause()
        self.want = int(np.clip(i, 0, len(self.data.sdk) - 1))

    def restart(self):
        self.start = time.monotonic()
        self.first = self.i

    def toggle(self):
        if self.job is not None:
            return
        if self.playing:
            self.pause()
        else:
            self.restart()
            if self.first == len(self.data.sdk) - 1:
                self.first = 0
            self.stop = len(self.data.sdk) - 1
            self.playing = True
            self.play.setText("Pause")

    def loop(self):
        if self.job is not None:
            return
        self.pause()
        self.toggle()
        now = self.data.times[self.i]
        self.first = int(np.searchsorted(self.data.times, now - 1))
        self.stop = int(np.searchsorted(self.data.times, now + 1, side="right")) - 1

    def tick(self):
        if self.job is not None:
            self.check_job()
        if self.data is None:
            return
        if self.playing:
            speed = (0.1, 0.25, 0.5, 1.0)[self.speed.currentIndex()]
            self.want = min(
                self.stop,
                int(
                    np.searchsorted(
                        self.data.times,
                        self.data.times[self.first] + (time.monotonic() - self.start) * speed,
                        side="right",
                    )
                )
                - 1,
            )
            if self.want >= self.stop:
                self.pause()
        if self.pending is not None:
            if not self.pending.done():
                return
            if self.owner is self.decoder and (self.playing or self.asked == self.want):
                try:
                    self.images = self.pending.result()
                    bar = self.window().mode_bar
                    key = str(self.recording[0])
                    if key not in bar.previews:
                        image = next((img for img in self.images if img is not None), None)
                        if image is not None:
                            bar.cache_preview(key, image)
                except (cv2.error, OSError, ValueError):
                    self.images = [None] * len(self.cams)
                self.loaded = self.i = self.asked
                self.update_info()
            self.pending = None
        if self.want != self.loaded:
            self.asked, self.owner = self.want, self.decoder
            self.pending = self.pool.submit(self.decoder.read, self.want)

    def redraw(self):
        if hasattr(self, "rig"):
            self.rig.update()
            for cam in self.cams:
                cam.update()

    def switch_result(self, n):
        if self.compare is not None:
            self.activate(self.compare if n else self.original, self.i)

    def process(self):
        if self.job is not None:
            self.stop_job.set()
            self.reprocess.setText("Stopping…")
            return
        self.pause()
        d = self.original
        dialog = QDialog(self)
        dialog.setWindowTitle("Reprocess hand tracking")
        form = QFormLayout(dialog)
        model = QComboBox()
        if d.mode == "hand":
            model.addItem("Saved detections")
            if d.side.lower().startswith(("left", "right")):
                model.addItem("Recover occlusions")
        if d.ir_regions is not None:
            model.addItem("MediaPipe · IR crop")
        model.addItems(["MediaPipe", "WiLoR"])
        form.addRow("Input", model)
        side = QComboBox()
        side.addItems(["Right", "Left"])
        side.setCurrentIndex(int(d.side.lower().startswith("left")))
        form.addRow("Hand", side)
        conf = QDoubleSpinBox()
        conf.setRange(0.05, 1.0)
        conf.setSingleStep(0.05)
        conf.setValue(0.5)
        form.addRow("Detection confidence", conf)

        fit = QDoubleSpinBox()
        fit.setRange(0.25, 100.0)
        fit.setValue(d.threshold)
        fit.setSuffix(" px")
        form.addRow("Reprojection limit", fit)
        tau = QSpinBox()
        tau.setRange(0, 500)
        tau.setSuffix(" ms")
        tau.setValue(round(d.smooth_ms))
        form.addRow("Low-pass time constant", tau)
        hint = QLabel(
            "Saved detections reuse the original points. Model runs track one hand. "
            + (
                "IR crop applies contrast enhancement inside the saved camera regions. "
                if d.ir_regions
                else ""
            )
            + "WiLoR requires a local installation. Results are temporary."
        )
        hint.setWordWrap(True)
        hint.setMinimumWidth(345)
        form.addRow(hint)
        standard_hint = hint.text()

        def settings():
            recovery = model.currentText() == "Recover occlusions"
            saved = model.currentText() == "Saved detections"
            side.setEnabled(not (saved or recovery))
            conf.setEnabled(not saved)
            fit.setEnabled(not recovery)
            tau.setEnabled(not recovery)
            if recovery:
                side.setCurrentIndex(int(d.side.lower().startswith("left")))
                fit.setValue(d.threshold)
                tau.setValue(round(d.smooth_ms))
                conf.setValue(0.35)
            hint.setText(
                "Retry missing views with moving crops. Only add points supported by two or more cameras. Keeps the original raw measurements and fit settings. This may take several minutes."
                if recovery
                else standard_hint
            )

        model.currentIndexChanged.connect(settings)
        settings()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec_() != QDialog.Accepted:
            return
        self.start_job(model.currentText(), side.currentText(), conf.value(), fit.value(), tau.value())

    def start_job(self, engine, side, confidence, threshold, seconds_ms):
        self.pause()
        self.stop_job.clear()
        self.progress[0] = 0
        for w in (self.take, self.window().mode_bar.open_button, self.variant, self.diagnostics, self.play):
            w.setEnabled(False)
        self.job = self.pool.submit(
            reprocess,
            self.original,
            engine,
            side,
            confidence,
            threshold,
            seconds_ms,
            self.stop_job,
            self.progress,
        )

    def check_job(self):
        if not self.job.done():
            if not self.stop_job.is_set():
                self.reprocess.setText(f"Cancel  {self.progress[0]}%")
            return
        future, self.job = self.job, None
        for w in (self.take, self.window().mode_bar.open_button, self.variant, self.diagnostics, self.play):
            w.setEnabled(True)
        self.reprocess.setText("Reprocess…")
        if self.stop_job.is_set():
            return
        try:
            revised = future.result()
        except Exception as exc:  # noqa: BLE001 - optional model failures must not escape the Qt timer.
            QMessageBox.warning(self, "Reprocessing stopped", str(exc))
            return
        self.compare = revised
        self.activate(revised, self.i)

    def tracking_info(self):
        i, j, d = self.i, self.j, self.data
        if d.mode == "video":
            self.legend.setText(
                f"Video only    ·    {len(d.videos)} cameras    ·    {d.clock} timing    ·    "
                + (
                    "Open Diagnostics to reconstruct a hand offline"
                    if d.calibrated and len(d.videos) > 1
                    else "No calibrated 3D track"
                )
            )
            return
        for c, cam in enumerate(self.cams):
            if not self.diagnostics.isChecked():
                break
            pt = d.pixels[i, c, j]
            err = np.linalg.norm(d.project(c, d.xyz[i, j])[0] - pt)
            if np.isfinite(err):
                self.cam_status[c] = ("Used" if d.used[i, c, j] else "Excluded") + f"   {err:.1f} px"
            elif np.isfinite(pt).all():
                self.cam_status[c] = "2D only"
                if (
                    self.model.isChecked()
                    and self.model_cameras is not None
                    and self.model_cameras[i, j] == c
                ):
                    err = np.linalg.norm(d.project(c, self.model_points[i, j])[0] - pt)
                    self.cam_status[c] = f"Model input   {err:.1f} px"
            else:
                self.cam_status[c] = "No detection"
        if not self.diagnostics.isChecked():
            if d.mode == "hand":
                from ._playback import DIGITS

                colors = " &nbsp; ".join(
                    f"<span style='color:{col}'>● {name}</span>" for name, col in zip(DIGITS, FINGERS)
                )
                label = f"{colors} &nbsp; &nbsp; {escape(d.side)} &nbsp; · &nbsp; {escape(d.detector)}"
            else:
                label = f"{d.mode.title()}  ·  {escape(d.detector)}"
            key = escape(d.labels[d.joints.index(j)])
            if d.mode == "hand" and self.model.isChecked():
                key += f" · {d.coverage[j]:.1f}% measured (raw)</span> <span style='color:{MODELED}'>+ {100 * self.modeled_count / len(d.sdk):.1f}% modeled"
            self.legend.setText(label + " &nbsp; | &nbsp; <span style='color:#61c8b4'>" + key + "</span>")
            return
        point = escape(d.labels[d.joints.index(j)])
        msg = "No 3D measurement" if not d.visible[i, j] else f"Contributing views &nbsp; {d.pair(i, j)}"
        detail = []
        if d.mode == "hand":
            if d.reacquired[i, j]:
                msg += " · Recovered"
            if self.estimated()[j]:
                msg = (
                    f"Modeled · camera {d.cameras[self.model_cameras[i, j]]}"
                    if self.model.isChecked()
                    else "Interpolated · no 3D measurement"
                )
            scores = d.scores[i]
            if np.isfinite(scores).any():
                detail.append(f"Median hand label score {np.nanmedian(scores):.2f}")
            if d.visible[i, [0, 5, 17]].all():
                width = np.linalg.norm(d.xyz[i, 5] - d.xyz[i, 17]) * 1000
                detail.append(f"Palm width {width:.0f} mm")
            if d.visible[i, [4, 8]].all():
                pinch = np.linalg.norm(d.xyz[i, 4] - d.xyz[i, 8]) * 1000
                detail.append(f"Pinch {pinch:.0f} mm")
        if d.mode == "combined" and d.visible[i, 33]:
            wrist = 15 if d.side.lower().startswith("left") else 16
            if d.visible[i, wrist]:
                detail.append(
                    f"Wrist disagreement {np.linalg.norm(d.xyz[i, wrist] - d.xyz[i, 33]) * 1000:.1f} mm"
                )
        if d.mode == "face" and d.visible[i, [13, 14]].all():
            detail.append(f"Lip opening {np.linalg.norm(d.xyz[i, 13] - d.xyz[i, 14]) * 1000:.1f} mm")
        if np.isfinite(d.deviations[i]).any():
            detail.append(f"Largest segment change vs median {np.nanmax(abs(d.deviations[i])):.1f} mm")
        if d is self.compare and self.original.mode == "hand" and d.side == self.original.side:
            detail.append(f"Original coverage {self.original.coverage[j]:.1f}%")
        filtering = (
            "Raw anchors" if d.mode == "hand" and self.model.isChecked() else f"{d.smooth_ms:g} ms smoothing"
        )
        self.metrics.setText(
            f"<b>{point}</b> &nbsp; {d.coverage[j]:.1f}% measured &nbsp; · &nbsp; {msg}<br>"
            + " &nbsp; · &nbsp; ".join(detail)
            + f"<br>{escape(d.detector)} &nbsp; · &nbsp; {d.threshold:g} px limit &nbsp; · &nbsp; {filtering}"
        )
        key = "coverage in green"
        if d.mode == "hand":
            key = "measured"
            if len(self.retry_runs):
                key += f" · <span style='color:#76beff'>{d.reacquired[:, j].sum()} recovered</span>"
            if self.bridge.isChecked():
                key += f" · <span style='color:{ESTIMATE}'>dashed = interpolated</span>"
            if self.model.isChecked():
                key += f" · <span style='color:{MODELED}'>{self.modeled_count} modeled</span>"
        self.legend.setText(
            f"<span style='color:{MINT}'>● Pose</span> &nbsp; ● Detection &nbsp; <span style='color:{GOLD}'>◯ Raw 3D</span> &nbsp; <span style='color:{PINK}'>◯ {self.ghost.text()}</span> &nbsp; | &nbsp; {len(d.events)} gaps ≥100 ms · {point} {key}"
        )

    def update_info(self):
        i, j, d = self.i, self.j, self.data
        self.emg.show_frame(d.times[i])
        self.model_next.setVisible(d.mode == "hand" and self.model.isChecked() and bool(len(self.model_runs)))
        self.recovered_btn.setVisible(
            self.diagnostics.isChecked() and d.mode == "hand" and bool(len(self.retry_runs))
        )
        self.clock.setText(f"{stamp(d.times[i], 1)}  /  {stamp(d.times[-1], 1)}     {d.clock}  {d.sdk[i]}")
        self.alternative = None
        if d.mode != "shoulders" or not self.diagnostics.isChecked():
            self.tracking_info()
        else:
            self.shoulder_info()
        from bisect import bisect_left

        pos = bisect_left(d.events, (i, j))
        self.event.setCurrentIndex(pos if pos < len(d.events) and d.events[pos] == (i, j) else -1)
        self.timeline.update()
        self.redraw()

    def shoulder_info(self):
        i, j, d = self.i, self.j, self.data
        delta = d.delta[i, j - 11]
        label = f"{delta * 1000:.1f} mm" if np.isfinite(delta) else "—"
        for c in range(len(d.videos)):
            obs = d.pixels[i, c, j]
            raw = d.project(c, [d.xyz[i, j]])[0]
            tag = "Used" if d.used[i, c, j] else "Excluded"
            err = np.linalg.norm(raw - obs)
            edge = min(*obs, *(np.asarray(d.size) - obs))
            note = f"  ·  Edge {edge:.0f} px" if edge < 32 else ""
            self.cam_status[c] = (
                f"{tag}   {err:.1f} px{note}"
                if np.isfinite(err)
                else ("2D only" if np.isfinite(obs).all() else "No selected point")
            )
        k = d.previous_recovery(i, j)
        self.prior = k if k is not None and i - k <= max(1, round(0.12 * d.hz)) else None
        self.alternative = None
        compare = ""
        desc = "No measured shoulder" if not np.isfinite(d.xyz[i, j]).all() else "Locked views"
        if d.recovered[i, j]:
            desc = "Recovered from a verified extra view"
        elif self.prior is not None:
            shift = np.linalg.norm(d.xyz[k + 1, j] - d.xyz[k, j]) * 1000
            desc = f"Recovery {d.pair(k, j)} → first return {d.pair(k + 1, j)}   ·   {shift:.0f} mm raw step"
            self.alternative, fit = d.retry_pair(k, k + 1, j)
            if i != k + 1:
                self.alternative = None
            compare = (
                f"<span style='color:#b49bff'>Retry {d.pair(k, j)} at first return &nbsp; {fit}</span><br>"
            )
        self.metrics.setText(
            f"<b>Filter difference &nbsp; <span style='color:{PINK}'>{label}</span></b>"
            f" &nbsp; &nbsp; Current cameras &nbsp; <b>{d.pair(i, j)}</b><br>{desc}<br>{compare}"
            f"<span style='color:{MUTED}'>Camera labels show raw reprojection error. Dashed rays are excluded.</span>"
        )
        self.legend.setText(
            f"<b>●</b> Detection &nbsp; &nbsp; <span style='color:{GOLD}'>◯ Raw 3D</span>"
            f" &nbsp; &nbsp; <span style='color:{MINT}'>● Recovery enabled</span> &nbsp; &nbsp; "
            f"<span style='color:{PINK}'>◯ Baseline</span> &nbsp; &nbsp; <span style='color:#b49bff'>◯ Pair retry</span> &nbsp; | &nbsp; &nbsp; "
            f"Timeline &nbsp; <span style='color:{MINT}'>Measured</span> &nbsp; / &nbsp; "
            f"<span style='color:{PINK}'>{len(d.events)} differences over 100 mm</span>"
        )

    def release_playback(self):
        self.stop_job.set()
        if self.decoder is not None:
            self.pool.submit(self.decoder.close)
        self.pool.shutdown(wait=False)


def pick_file(parent):
    return QFileDialog.getOpenFileName(
        parent,
        "Open recording",
        "",
        "Recordings (manifest.json *.mavis.json session.json *.npz *.c3d *.C3D);;"
        "Camera recordings (manifest.json *.mavis.json);;"
        "Landmarks (session.json *.npz);;Vicon (*.c3d *.C3D)",
    )[0]


def recording_page(path, vicon=""):
    path = Path(path).expanduser().absolute()
    if vicon:
        from ._sync_replay import ReplayData, sync_page

        data = ReplayData(path.parent if path.is_file() else path, vicon)
        try:
            page = sync_page(data)
        except RECORDING_ERRORS:
            data.close()
            raise
        page.recording = (path, data.manifest.get("trial_name") or data.directory.name, "Vicon", vicon)
    elif (
        path.suffix.lower() == ".npz"
        or path.name == "session.json"
        or (
            path.is_dir()
            and not (path / "manifest.json").is_file()
            and any((path / name).is_file() for name in ("session.json", "landmarks.npz"))
        )
    ):
        from argparse import Namespace

        from ._landmark_replay_qt import LandmarkPage

        page = LandmarkPage(Namespace(session=path, width=960, height=720, fps=None, loop=False))
    else:
        page = ReprojectionPage(path)
    return page


def open_review(parent, path=None, vicon=""):
    existing = parent if isinstance(parent, StudioWindow) else getattr(parent, "_playback", None)
    if existing is not None and getattr(existing.review, "job", None) is not None:
        QMessageBox.information(
            parent, "Playback", "Finish or cancel reprocessing before changing recordings."
        )
        return
    if path is None:
        path = pick_file(parent)
    if not path:
        return
    if Path(path).suffix.lower() == ".c3d":
        vicon = path
        path = QFileDialog.getOpenFileName(
            parent,
            "Choose the camera manifest aligned to this C3D",
            str(Path(vicon).parent),
            "Camera recording (manifest.json)",
        )[0]
        if not path:
            return
    try:
        page = recording_page(path, vicon)
    except RECORDING_ERRORS as exc:
        QMessageBox.warning(
            parent,
            "Playback",
            f"Could not open {Path(path).name}. Check the recording and its associated files.\n{exc}",
        )
        return
    if existing is None:
        StudioWindow(page, parent)
    else:
        existing.replace_review(page)


class ReprojectionWindow(StudioWindow):
    def __init__(self, path, parent=None, *, live_options=None):
        super().__init__(recording_page(path), parent, live_options=live_options)

    # Existing local launchers can still select a hand model and starting frame.
    @property
    def model(self):
        return self.review.model

    def seek(self, frame):
        self.review.seek(frame)


def launch(path, *, live_options=None):
    app = QApplication.instance() or QApplication([])
    from ._dashboard_qt import apply_dashboard_palette

    apply_dashboard_palette(app)
    window = ReprojectionWindow(path, live_options=live_options)
    window.show()
    return app.exec_()
