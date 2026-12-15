"""Timed playback of bounded-memory landmark sessions in MaViS Studio."""

import time
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton

from ._dashboard_qt import apply_dashboard_palette
from ._display import ImagePreview
from ._recent_recordings import RECORDING_ERRORS
from ._replay import _canvas, _frames
from ._studio_qt import PlaybackPage, StudioWindow


class LandmarkPage(PlaybackPage):
    def __init__(self, args):
        self.args = args
        self.reset_stream()
        super().__init__()
        path = Path(args.session).absolute()
        title = path.parent.name if path.name in ("session.json", "landmarks.npz") else path.name
        self.recording = (path, title, "Landmarks")
        self.header.addWidget(QLabel("Recorded landmarks"))
        self.header.addStretch()
        self.position = QLabel()
        self.header.addWidget(self.position)
        self.preview = ImagePreview()
        self.content.addWidget(self.preview, 1)
        self.play = QPushButton("Play")
        self.play.clicked.connect(self.toggle)
        self.content.addWidget(self.play)
        self.playback_shortcut("Space", self.toggle)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.advance)
        self.first_show = True

    def playback_shown(self):
        if self.first_show:
            self.first_show = False
            self.toggle()

    def reset_stream(self):
        self.frames = _frames(self.args.session)
        self.frame = next(self.frames, None)
        if self.frame is None:
            raise ValueError("Session has no frames")
        self.origin = self.frame[2]
        self.index = 0
        self.due = 0.0
        self.elapsed = 0.0

    def pause(self):
        if self.timer.isActive():
            self.elapsed = time.perf_counter() - self.started
        self.timer.stop()
        self.play.setText("Play")

    def toggle(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.frame is None:
            try:
                self.reset_stream()
            except RECORDING_ERRORS as exc:
                self.fail(exc)
                return
        self.started = time.perf_counter() - self.elapsed
        self.play.setText("Pause")
        self.schedule()

    def schedule(self):
        delay = self.due - (time.perf_counter() - self.started)
        self.timer.start(max(1, int(min(delay, 60) * 1000)))

    def advance(self):
        if time.perf_counter() - self.started < self.due:
            self.schedule()
            return
        if self.frame is None:
            self.pause()
            if self.args.loop:
                self.toggle()
            return
        try:
            image = _canvas(self.args, self.frame)
            rgb = QImage(
                image.data, self.args.width, self.args.height, image.strides[0], QImage.Format_RGB888
            ).rgbSwapped()
            self.preview.setPixmap(QPixmap.fromImage(rgb))
            stamp = self.frame[2] - self.origin
            rate = self.frame[-1]
            self.index += 1
            self.position.setText(f"Frame {self.index}   ·   {stamp:.3f} s")
            self.frame = next(self.frames, None)
            if self.args.fps:
                self.due = self.index / self.args.fps
            elif self.frame is not None:
                self.due = self.frame[2] - self.origin
            else:
                self.due = stamp + 1 / rate
            self.schedule()
        except RECORDING_ERRORS as exc:
            self.fail(exc)

    def fail(self, exc):
        self.pause()
        self.position.setTextFormat(Qt.PlainText)
        self.position.setText(f"Cannot replay session: {exc}")
        self.play.setEnabled(False)
        self.error = True

    def release_playback(self):
        self.frames.close()


class LandmarkWindow(StudioWindow):
    def __init__(self, args):
        super().__init__(LandmarkPage(args))


def launch(args):
    app = QApplication.instance() or QApplication([])
    apply_dashboard_palette(app)
    window = LandmarkWindow(args)
    window.show()
    result = app.exec_()
    return 1 if getattr(window.review, "error", False) else result
