"""Shared Live and Playback lifecycle for all MaViS Studio viewers."""

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QShortcut,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ._branding import brand_window, window_title
from ._display import fit_window_to_screen
from ._recent_recordings import completed_capture, recent, remember, settings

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
        self.open_button = QToolButton()
        self.open_button.setText("Open…")
        self.open_button.setToolTip("Open a recording · arrow for recent sessions")
        self.open_button.setPopupMode(QToolButton.MenuButtonPopup)
        self.open_button.setStyleSheet("""
            QToolButton {background:#182941;border:1px solid #324862;border-radius:5px;
                         padding:5px 24px 5px 10px;min-height:18px;}
            QToolButton:hover {border-color:#67b6e8;}
            QToolButton::menu-button {width:18px;border-left:1px solid #324862;}
        """)
        self.open_button.clicked.connect(self.browse)
        self.menu = QMenu(self.open_button)
        self.menu.aboutToShow.connect(self.populate_menu)
        self.open_button.setMenu(self.menu)
        self.row.addWidget(self.open_button)
        self.capture_status = QLabel()
        self.capture_status.hide()
        self.row.addWidget(self.capture_status)
        slot = QWidget(self)
        self.tool_slot = QHBoxLayout(slot)
        self.tool_slot.setContentsMargins(0, 0, 0, 0)
        self.row.addWidget(slot, 1)
        self.last = None
        self.review_last = QPushButton("Review last")
        self.review_last.clicked.connect(lambda: self.open_entry(self.last))
        self.review_last.hide()
        self.row.addWidget(self.review_last)
        self.previews = {}
        self.player = None

    @classmethod
    def install(cls, host):
        host.mode_bar = cls(host)
        host.setMenuWidget(host.mode_bar)

    @staticmethod
    def recording_finished(dashboard, directory):
        bar = getattr(dashboard.window(), "mode_bar", None)
        if bar is None:
            return
        entry = completed_capture(directory)
        if entry:
            bar.last = entry
            bar.review_last.setToolTip(entry["title"] + "\n" + entry["path"])
            bar.review_last.setVisible(bar.live.isChecked())

    def request_live(self):
        if self.player is not None and self.player.pages.currentWidget() is self.player.review:
            self.playback.setChecked(True)
            self.player.show_live()

    def request_playback(self):
        if self.player is None:
            self.live.setChecked(True)
            self.browse()
        elif self.player.pages.currentWidget() is not self.player.review:
            self.player.show_playback()

    def browse(self):
        from ._reprojection_qt import open_review

        open_review(self.window())

    def open_entry(self, entry):
        from ._reprojection_qt import open_review

        if entry:
            open_review(self.window(), entry["path"], entry["vicon"])

    def cache_preview(self, path, image):
        if len(self.previews) >= 8:
            self.previews.pop(next(iter(self.previews)))
        self.previews[path] = QIcon(QPixmap.fromImage(image.scaledToHeight(40, Qt.SmoothTransformation)))

    def populate_menu(self):
        self.menu.clear()
        self.menu.addAction("Open recording…", self.browse)
        if self.last:
            self.menu.addAction("Review last capture", lambda: self.open_entry(self.last))
        entries = recent()
        if not entries:
            return
        self.menu.addSection("Recent recordings")
        for item in entries:
            label = f"{item['title']}   ·   {item['detail']}".replace("&", "&&")
            action = self.menu.addAction(label, lambda checked=False, r=item: self.open_entry(r))
            action.setToolTip(item["path"])
            icon = self.previews.get(item["path"])
            if icon:
                action.setIcon(icon)
        self.menu.setToolTipsVisible(True)
        self.menu.addSeparator()
        self.menu.addAction("Clear recent recordings", self.clear_history)

    def clear_history(self):
        settings().remove("recordings/recent")
        self.previews.clear()
        self.last = None
        self.review_last.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "player", None) is not None:
            self.player.place_tools()


class PlaybackPage(QWidget):
    """A replaceable recording, with all of its timers and controls."""

    def __init__(self):
        super().__init__()
        self.recording = None
        self.setAttribute(Qt.WA_StyledBackground)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet(STYLE)
        self.timer = QTimer(self)
        self.content = QVBoxLayout(self)
        self.content.setContentsMargins(15, 0, 15, 13)
        self.content.setSpacing(8)
        self.tools = QWidget(self)
        self.tools.setStyleSheet(STYLE)
        self.header = QHBoxLayout(self.tools)
        self.header.setContentsMargins(0, 0, 0, 0)
        self.header.setSpacing(8)
        self.playback_shortcut("Esc", self.escape)

    def escape(self):
        player = self.window().mode_bar.player
        if player.live_page is None:
            self.pause()
        else:
            player.show_live()

    def playback_shortcut(self, key, action):
        QShortcut(key, self, activated=action, context=Qt.WindowShortcut)

    def playback_shown(self):
        """Override if the view needs periodic updates while paused."""

    def pause(self):
        self.timer.stop()

    def release_playback(self):
        """Release resources specific to the recording format."""


class StudioWindow(QWidget):
    """Keep the live dashboard mounted while swapping validated recordings."""

    def __init__(self, review, parent=None, *, live_options=None):
        super().__init__(parent)
        self.standalone = parent is None
        self.live_options = live_options or {}
        self.live_page = None
        self.live_title = ""
        self.live_window = parent
        self.closed = False
        self.review = None
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.refresh_capture_status)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        if self.standalone:
            self.setAttribute(Qt.WA_DeleteOnClose)
            brand_window(self, "Studio · Playback")
            fit_window_to_screen(self, (1460, 905))
            self.mode_bar = StudioModeBar(self)
            outer.addWidget(self.mode_bar)
        else:
            self.mode_bar = parent.mode_bar
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        if parent is not None:
            self.live_title = parent.windowTitle()
            self.live_page = parent.takeCentralWidget()
            self.pages.addWidget(self.live_page)
            parent.setCentralWidget(self)
            parent._playback = self
        self.mode_bar.player = self
        self.capture_status = self.mode_bar.capture_status
        self.replace_review(review)

    def replace_review(self, review):
        old = self.review
        if old is not None:
            old.pause()
            old.timer.stop()
            old.release_playback()
            old.tools.hide()
            old.tools.setParent(old)
            self.pages.removeWidget(old)
            old.deleteLater()
        self.review = review
        self.pages.addWidget(review)
        self.show_playback()
        if review.recording:
            remember(*review.recording)

    def place_tools(self):
        if self.review is None or self.pages.currentWidget() is not self.review:
            return
        tools = self.review.tools
        # Reserve the top line for navigation on small displays and at high DPI.
        narrow = self.mode_bar.width() < max(1080, self.mode_bar.fontMetrics().height() * 64)
        if narrow and self.review.content.indexOf(tools) < 0:
            self.review.content.insertWidget(0, tools)
        elif not narrow and self.mode_bar.tool_slot.indexOf(tools) < 0:
            self.mode_bar.tool_slot.addWidget(tools)
        tools.show()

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
        self.pages.setCurrentWidget(self.review)
        self.mode_bar.review_last.hide()
        self.place_tools()
        self.mode_bar.playback.setChecked(True)
        self.window().setWindowTitle(window_title("Studio · Playback"))
        self.review.setFocus()
        self.refresh_capture_status()
        self.status_timer.start(250)
        self.review.playback_shown()

    def show_live(self):
        self.review.pause()
        if self.live_page is None:
            # A playback-only launch must not initialize camera or broadcast services.
            try:
                from ._cli import _resolve_backend

                options = self.live_options.copy()
                backend = _resolve_backend(options.pop("backend", "webcam"))
                if backend == "optitrack":
                    from PyQt5.QtWidgets import QApplication

                    from mavis_track._optitrack_runtime import shutdown_capture_sdks
                    from unity_hand_tracking.optitrack_cam_py.mocap_handtrack_gui import (
                        StereoHandTrackerGUI,
                    )

                    QApplication.instance().aboutToQuit.connect(shutdown_capture_sdks)
                else:
                    from unity_hand_tracking.webcam.mocap_handracker_gui import (
                        StereoHandTrackerGUI,
                    )
                live = StereoHandTrackerGUI(studio_parent=self, **options)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                QMessageBox.warning(self, "Live unavailable", str(exc))
                return
            self.live_window = self.live_page = live
            self.live_title = live.windowTitle()
            self.pages.addWidget(live)
        self.review.timer.stop()
        self.status_timer.stop()
        self.review.tools.hide()
        self.capture_status.hide()
        self.mode_bar.review_last.setVisible(self.mode_bar.last is not None)
        self.pages.setCurrentWidget(self.live_page)
        self.mode_bar.live.setChecked(True)
        self.window().setWindowTitle(self.live_title)
        self.live_page.setFocus()

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        self.status_timer.stop()
        self.review.timer.stop()
        self.review.release_playback()

    def closeEvent(self, event):
        if self.standalone and self.live_window is not None:
            self.live_window.closeEvent(event)
            if not event.isAccepted():
                return
        self.shutdown()
        super().closeEvent(event)
