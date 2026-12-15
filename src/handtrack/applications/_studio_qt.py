"""Shared Live and Playback lifecycle for all MaViS Studio viewers."""

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QShortcut,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ._branding import brand_window, window_title
from ._display import fit_window_to_screen

STYLE = """
QWidget { background:#0a1321; color:#dfedff; font:10pt 'Segoe UI'; }
QLabel { background:transparent; }
QPushButton, QComboBox { background:#182941; border:1px solid #324862;
    border-radius:5px; padding:5px 10px; min-height:18px; }
QPushButton:hover, QComboBox:hover { border-color:#67b6e8; }
QPushButton:checked, QPushButton#play { background:#46d7bc; color:#071d25; font-weight:600; }
QPushButton:disabled { color:#6a7b91; }
QComboBox QAbstractItemView { selection-background-color:#285779; }
QSplitter::handle { background:#17253a; }
QCheckBox { spacing:5px; }
QCheckBox::indicator { width:13px; height:13px; }
QToolTip { background:#20344b; color:white; }
"""


class StudioModeBar(QWidget):
    """Keep the same mode controls above the live dashboard and recording."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(
            STYLE
            + """
            QPushButton[mode="true"] {
                font-weight:600; min-width:68px; padding:5px 9px;
            }
            QPushButton[mode="true"]:checked {
                background:#46d7bc; border-color:#46d7bc; color:#071d25;
            }
            QPushButton[mode="true"]:focus { border-color:#ffffff; }
        """
        )
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(15, 9, 15, 9)
        self.row.setSpacing(8)
        title = QLabel("MaViS")
        title.setStyleSheet("color:#f2f7ff;font:bold 15pt 'Segoe UI'")
        self.row.addWidget(title)
        self.live = QPushButton("Live")
        self.playback = QPushButton("Playback")
        self.buttons = QButtonGroup(self)
        for button in (self.live, self.playback):
            button.setProperty("mode", True)
            button.setCheckable(True)
            self.buttons.addButton(button)
            self.row.addWidget(button, 0, Qt.AlignTop)
        self.live.setChecked(True)
        self.live.setToolTip("Return to live controls and pause playback")
        self.playback.setToolTip("Open a recording or return to the current playback position")
        self.live.clicked.connect(self.request_live)
        self.playback.clicked.connect(self.request_playback)
        self.row.addStretch()
        self.player = None

    @classmethod
    def install(cls, host):
        host.mode_bar = cls(host)
        host.setMenuWidget(host.mode_bar)

    def request_live(self):
        if self.player is not None and self.player.pages.currentWidget() is self.player.page:
            self.playback.setChecked(True)
            self.player.show_live()

    def request_playback(self):
        if self.player is None:
            from ._reprojection_qt import open_review

            # Keep Live selected until a recording has actually loaded.
            self.live.setChecked(True)
            open_review(self.window())
        elif self.player.pages.currentWidget() is not self.player.page:
            self.player.show_playback()

    def bind(self, player):
        self.player = player
        self.row.insertWidget(self.row.count() - 1, player.tools, 1)


class StudioWindow(QWidget):
    """Host playback inside a dashboard or load Live on demand for a recording."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.standalone = parent is None
        self.live_page = None
        self.live_title = ""
        self.closed = False
        if self.standalone:
            self.setAttribute(Qt.WA_DeleteOnClose)
            brand_window(self, "Studio · Playback")
        self.live_window = parent
        self.timer = QTimer(self)
        if self.standalone:
            fit_window_to_screen(self, (1460, 905))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        if self.standalone:
            self.mode_bar = StudioModeBar(self)
            outer.addWidget(self.mode_bar)
        else:
            self.mode_bar = parent.mode_bar
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        self.page = root = QWidget()
        root.setFocusPolicy(Qt.StrongFocus)
        root.setStyleSheet(STYLE)
        self.pages.addWidget(root)
        self.content = layout = QVBoxLayout(root)
        layout.setContentsMargins(15, 0, 15, 13)
        layout.setSpacing(8)

        self.tools = QWidget(self)
        self.header = QHBoxLayout(self.tools)
        self.header.setContentsMargins(0, 0, 0, 0)
        self.header.setSpacing(8)
        self.capture_status = QLabel()
        self.capture_status.hide()
        self.header.addWidget(self.capture_status)
        self.playback_shortcut(
            "Esc", lambda: self.show_live() if self.live_page is not None else self.pause()
        )

    def playback_shortcut(self, key, action):
        # The visible playback page owns these shortcuts even when the header
        # has focus. Qt disables them when the stack hides the page for Live.
        QShortcut(key, self.page, activated=action, context=Qt.WindowShortcut)

    def attach(self):
        """Replace the central widget only after the first recording loaded successfully."""
        parent = self.live_window
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.refresh_capture_status)
        if parent is not None:
            self.live_title = parent.windowTitle()
            self.live_page = parent.takeCentralWidget()
            self.pages.addWidget(self.live_page)
            parent.setCentralWidget(self)
            parent._playback = self
        self.mode_bar.bind(self)
        self.show_playback()

    def refresh_capture_status(self):
        live = self.live_window
        recording = getattr(live, "recording", None)
        busy = (
            getattr(recording, "busy", False)
            or getattr(live, "_active_recording", None) is not None
            or getattr(live, "_record_stop_thread", None) is not None
        )
        running = getattr(live, "is_running", False) or getattr(live, "worker", None) is not None
        self.capture_status.setText("● Recording" if busy else "● Cameras on" if running else "")
        self.capture_status.setStyleSheet("color: #ff8294" if busy else "color: #5ee1cd")
        self.capture_status.setVisible(bool(busy or running))

    def show_playback(self):
        if self.closed:
            return
        self.pages.setCurrentWidget(self.page)
        self.tools.show()
        self.mode_bar.playback.setChecked(True)
        self.window().setWindowTitle(window_title("Studio · Playback"))
        self.page.setFocus()
        self.refresh_capture_status()
        self.status_timer.start(250)
        self.playback_shown()

    def show_live(self):
        self.pause()
        if self.live_page is None:
            # A playback-only launch must not initialize camera or broadcast services.
            try:
                from unity_hand_tracking.webcam.mocap_handracker_gui import (
                    StereoHandTrackerGUI,
                )

                live = StereoHandTrackerGUI(studio_parent=self)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                QMessageBox.warning(self, "Live unavailable", str(exc))
                return
            self.live_window = self.live_page = live
            self.live_title = live.windowTitle()
            self.pages.addWidget(live)
        self.timer.stop()
        self.status_timer.stop()
        self.tools.hide()
        self.pages.setCurrentWidget(self.live_page)
        self.mode_bar.live.setChecked(True)
        self.window().setWindowTitle(self.live_title)
        self.live_page.setFocus()

    def playback_shown(self):
        """Override for views that need periodic updates even while paused."""

    def pause(self):
        self.timer.stop()

    def release_playback(self):
        """Release resources owned by a particular player."""

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        self.status_timer.stop()
        self.timer.stop()
        self.release_playback()

    def closeEvent(self, event):
        if self.standalone and self.live_window is not None:
            self.live_window.closeEvent(event)
            if not event.isAccepted():
                return
        self.shutdown()
        super().closeEvent(event)
