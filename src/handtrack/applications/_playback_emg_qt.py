"""Optional EMG strip. Its only playhead is the currently displayed camera frame."""

import numpy as np
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QWidget


class Trace(QWidget):
    radius_s = 2.0

    def __init__(self):
        super().__init__()
        self.data = None
        self.fixed_limit = None
        self.seconds = 0.0
        self.setFixedHeight(54)
        self.setMinimumWidth(130)

    def paintEvent(self, event):
        data = self.data
        if data is None:
            return
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101b29"))
        margin = 72
        width, height = self.width() - margin, self.height()
        left = self.seconds - self.radius_s
        step = width / (2 * self.radius_s)
        start, stop = np.searchsorted(data.times, [left, left + 2 * self.radius_s])
        window = self.signal[start:stop]
        peak = float(np.max(window[np.isfinite(window)], initial=1.0))
        unit = 10.0 ** np.floor(np.log10(peak))
        limit = self.fixed_limit or next(n * unit for n in (1, 2, 5, 10, 20) if n * unit >= peak)
        p.setPen(QColor("#a4b8d1"))
        p.drawText(4, 15, f"{limit:g} µV")
        p.drawText(4, height - 4, "0")
        p.translate(margin, 0)
        p.setClipRect(0, 0, width, height)
        p.setPen(QColor("#31455a"))
        for tick in range(1, 4):
            x = tick * width // 4
            p.drawLine(x, 0, x, height)
        path = QPainterPath()
        previous = None
        for i in range(max(0, start - 1), min(stop + 1, len(data.times))):
            t, value = data.times[i], self.signal[i]
            if not np.isfinite(value):
                previous = None
                continue
            point = QPointF((t - left) * step, height - 4 - (height - 8) * min(value / limit, 1))
            if previous is None or t - previous > 1.5 * data.step:
                path.moveTo(point)
            else:
                path.lineTo(point)
            previous = t
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#55e3cc"), 1.6))
        p.drawPath(path)
        p.setPen(QColor("#ffbd64"))
        p.drawLine(width // 2, 0, width // 2, height)
        p.end()


class EmgStrip(QWidget):
    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.toggle = QCheckBox("EMG")
        self.toggle.setChecked(True)
        self.channel = QComboBox()
        self.channel.setFixedWidth(145)
        self.trace = Trace()
        self.scale = QComboBox()
        self.scale.addItem("Auto", None)
        for limit in (100, 250, 500, 1000, 2500, 5000):
            self.scale.addItem(f"{limit} µV", limit)
        self.scale.setToolTip(
            "Vertical scale. Auto fits the visible four seconds. Fixed scales clip the trace only."
        )
        self.scale.currentIndexChanged.connect(self.rescale)
        self.value = QLabel()
        self.value.setTextFormat(Qt.PlainText)
        self.value.setMinimumWidth(178)
        for w in (self.toggle, self.channel, self.scale, self.trace, self.value):
            row.addWidget(w, int(w is self.trace))
        self.channel.currentIndexChanged.connect(self.select)
        self.toggle.toggled.connect(self.expand)

    def expand(self, enabled):
        for widget in (self.channel, self.scale, self.trace, self.value):
            widget.setVisible(enabled)

    def rescale(self):
        self.trace.fixed_limit = self.scale.currentData()
        self.trace.update()

    def bind(self, data):
        tr = self.trace
        if tr.data is data:
            self.setVisible(data is not None)
            return
        preferred = self.channel.currentText()
        tr.data = data
        tr.signal = None
        self.setVisible(data is not None)
        self.channel.blockSignals(True)
        self.channel.clear()
        if data is not None:
            self.channel.addItem("All · median", None)
            for port, cols in data.groups().items():
                self.channel.addItem(f"Port {port} · median", cols)
            for j, label in enumerate(data.channels):
                self.channel.addItem(label, j)
            self.channel.setCurrentIndex(max(0, self.channel.findText(preferred)))
        self.channel.blockSignals(False)
        if data is not None:
            self.select()

    def select(self):
        tr = self.trace
        data = tr.data
        columns = self.channel.currentData()
        if isinstance(columns, int):
            tr.signal = data.values[:, columns]
        else:
            values = data.values if columns is None else data.values[:, columns]
            tr.signal = np.full(len(values), np.nan)
            valid = np.isfinite(values).any(axis=1)
            tr.signal[valid] = np.nanmedian(values[valid], axis=1)
        self.setToolTip(
            f"Trailing {data.window_ms:g} ms RMS · ±2 s · center line follows the camera\n"
            f"{len(data.anchors)} sync events · offset {data.offset:+.5f} s · "
            f"drift {(data.scale - 1) * 1e6:+.1f} ppm · fit RMS {data.residual_ms:.2f} ms\n"
            "Outside anchors = clock fit extrapolated. Gaps have no envelope data."
        )
        self.show_frame(tr.seconds)

    def show_frame(self, seconds):
        tr = self.trace
        data = tr.data
        if data is None:
            return
        tr.seconds = float(seconds)
        i = data.sample(seconds)
        value = tr.signal[i] if i is not None else np.nan
        label = f"{value:.1f} µV RMS" if np.isfinite(value) else "No EMG sample"
        anchored = data.anchors[0, 1] <= seconds <= data.anchors[-1, 1]
        status = f"Fit RMS {data.residual_ms:.1f} ms" if anchored else "Outside anchors"
        self.value.setText(f"{label}\n{status}")
        tr.update()
