"""Shared appearance from the OptiTrack dashboard."""
from PyQt5.QtCore import QEvent, QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

DASHBOARD_PANEL_STYLE = """
            QFrame { background-color: #2d2d2d; border-radius: 6px; }
            QLabel { color: #ffffff; }
            QGroupBox {
                color: #ffffff;
                font-weight: bold;
                border: 1px solid #444;
                border-radius: 4px;
                margin-top: 6px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 3px;
            }
            QPushButton {
                background-color: #0078d4;
                color: white;
                border: none;
                padding: 5px 10px;
                border-radius: 3px;
                font-weight: bold;
                }
            QPushButton:hover { background-color: #1084d8; }
            QPushButton:pressed { background-color: #006abc; }
            QPushButton:disabled { background-color: #555; color: #888; }
            QCheckBox { color: #ffffff; }
            QSpinBox, QDoubleSpinBox {
                background-color: #3d3d3d;
                color: #ffffff;
                border: 1px solid #555;
                padding: 2px;
                }
"""


class DashboardStatus(QLabel):
    """Keep the full status text for accessibility and the Details action."""

    def __init__(self, text):
        super().__init__(text)
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def sizeHint(self):
        size = super().sizeHint()
        size.setHeight(self.fontMetrics().height() + 4)
        return size

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(" ".join(self.text().split()), Qt.ElideRight, rect.width())
        self.style().drawItemText(painter, rect, Qt.AlignVCenter | Qt.AlignLeft,
                                  self.palette(), self.isEnabled(), text, self.foregroundRole())


def _view_icon(camera):
    icon = QIcon()
    for state, color in ((QIcon.Off, "#a4acb6"), (QIcon.On, "#84beff")):
        pixmap = QPixmap(40, 40)
        pixmap.setDevicePixelRatio(2.)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(color), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if camera:
            painter.drawRoundedRect(QRectF(2., 5., 11., 10.), 2., 2.)
            painter.drawPolyline(QPolygonF([QPointF(13., 8.), QPointF(18., 5.),
                                           QPointF(18., 15.), QPointF(13., 12.)]))
        else:
            top, left, right = QPointF(10., 2.), QPointF(3., 6.), QPointF(17., 6.)
            front, bottom = QPointF(10., 10.), QPointF(10., 18.)
            painter.drawPolygon(QPolygonF([top, right, QPointF(17., 14.), bottom, QPointF(3., 14.), left]))
            painter.drawPolyline(QPolygonF([left, front, right]))
            painter.drawLine(front, bottom)
        painter.end()
        icon.addPixmap(pixmap, QIcon.Normal, state)
    return icon


class ViewVisibilityButton(QToolButton):
    """Mirror a dashboard visibility checkbox, including its availability."""

    def __init__(self, checkbox, name, *, camera=False):
        super().__init__()
        self.checkbox = checkbox
        self.view_name = name
        self.setAccessibleName(name)
        self.setIcon(_view_icon(camera))
        self.setIconSize(QSize(20, 20))
        self.setCheckable(True)
        self.setEnabled(checkbox.isEnabled())
        self.clicked.connect(checkbox.setChecked)
        checkbox.toggled.connect(self._sync_checked)
        checkbox.installEventFilter(self)
        self._sync_checked(checkbox.isChecked())

    def _sync_checked(self, checked):
        self.setChecked(checked)
        self.setToolTip(f"{'Hide' if checked else 'Show'} {self.view_name}")

    def eventFilter(self, watched, event):
        if event.type() == QEvent.EnabledChange:
            self.setEnabled(watched.isEnabled())
        return super().eventFilter(watched, event)


def add_view_visibility_buttons(layout, owner):
    row = QHBoxLayout()
    row.setSpacing(4)
    owner.camera_view_button = ViewVisibilityButton(owner.camera_preview_checkbox, "live camera views", camera=True)
    owner.reconstruction_view_button = ViewVisibilityButton(owner.show_3d_checkbox, "3D view")
    owner.camera_view_button.clicked.connect(
        lambda checked: owner.analysis_tabs.setCurrentIndex(0) if checked else None)
    row.addWidget(owner.camera_view_button)
    row.addWidget(owner.reconstruction_view_button)
    row.addStretch()
    layout.addLayout(row)


class DashboardControls(QFrame):
    """Persistent session actions and two independently scrollable control pages."""

    def __init__(self):
        super().__init__()
        self.setStyleSheet(DASHBOARD_PANEL_STYLE + """
            QPushButton { background: #3d4349; padding: 4px 7px; }
            QPushButton:hover { background: #49545e; }
            QPushButton[primary="true"] { background: #0078d4; }
            QPushButton[primary="true"]:hover { background: #1084d8; }
            QPushButton:disabled { background: #555; color: #aaa; }
        """)
        self.setMinimumWidth(260)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        self.session, self.status_layout = self.group("Session")
        self.actions = QHBoxLayout()
        self.actions.setSpacing(5)
        self.status_layout.addLayout(self.actions)
        layout.addWidget(self.session)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName("Dashboard controls")
        playback = QToolButton()
        playback.setText("Playback…")
        playback.setToolTip("Open a MAVIS recording without changing live camera settings")
        playback.clicked.connect(self._open_playback)
        self.tabs.setCornerWidget(playback)
        self.tabs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.live_scroll, self.live_layout = self._page("Live")
        self.settings_scroll, self.settings_layout = self._page("Settings")
        self.live_layout.setAlignment(Qt.AlignTop)
        self.settings_layout.addStretch(1)
        self.sections = {}
        layout.addWidget(self.tabs, 1)

    @staticmethod
    def group(title):
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(7, 15, 7, 6)
        layout.setSpacing(4)
        return group, layout

    def _open_playback(self):
        from ._reprojection_qt import open_review

        open_review(self.window())

    def _page(self, name):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        contents = QWidget()
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(3, 4, 3, 3)
        layout.setSpacing(5)
        scroll.setWidget(contents)
        self.tabs.addTab(scroll, name)
        return scroll, layout

    def add_section(self, title, *widgets):
        button = QToolButton()
        button.setText(title)
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        button.setCheckable(True)
        button.setArrowType(Qt.RightArrow)
        button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button.setStyleSheet("QToolButton { text-align: left; padding: 4px; }")
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 0, 4, 0)
        for widget in widgets:
            layout.addWidget(widget)
        body.hide()

        def toggle(checked):
            body.setVisible(checked)
            button.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
            if checked:
                for other in self.sections.values():
                    if other is not button:
                        other.setChecked(False)

        button.toggled.connect(toggle)
        self.sections[title] = button
        position = self.settings_layout.count() - 1
        self.settings_layout.insertWidget(position, button)
        self.settings_layout.insertWidget(position + 1, body)

    def show_settings(self, title):
        self.tabs.setCurrentWidget(self.settings_scroll)
        button = self.sections[title]
        button.setChecked(True)
        button.setFocus()
        self.settings_scroll.ensureWidgetVisible(button)

    def add_status(self, status, fps, calibration, recording):
        row = QHBoxLayout()
        row.addWidget(status, 1)
        row.addWidget(fps)
        self.status_layout.addLayout(row)
        self.status_layout.addWidget(calibration)
        row = QHBoxLayout()
        row.addWidget(recording, 1)
        details = QToolButton()
        details.setText("Details")
        details.setToolTip("Read the complete camera, calibration and recording status.")
        details.clicked.connect(lambda: QMessageBox.information(
            self, "Session details", "\n\n".join(
                "\n".join(filter(None, (label.text(), label.toolTip())))
                for label in (status, calibration, recording))))
        row.addWidget(details)
        self.status_layout.addLayout(row)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # The body selector adds a row to Live. Recover space from margins on
        # short displays without reducing the operator's chosen text size.
        compact = event.size().height() < 650
        if compact == getattr(self, "_compact", None):
            return
        self._compact = compact
        self.live_layout.setSpacing(2 if compact else 5)
        groups = [self.session]
        for index in range(self.live_layout.count()):
            widget = self.live_layout.itemAt(index).widget()
            if isinstance(widget, QGroupBox):
                groups.append(widget)
        for group in groups:
            layout = group.layout()
            layout.setContentsMargins(7, 12 if compact else 15, 7, 3 if compact else 6)
            layout.setSpacing(2 if compact else 4)

    def display_width(self, window_width):
        self.live_layout.activate()
        preferred = max(self.live_layout.minimumSize().width(), self.session.minimumSizeHint().width()) + 40
        return min(max(360, preferred), max(270, int(window_width * .48)))


def apply_dashboard_palette(app):
    """Use the same Fusion palette as the OptiTrack tracking dashboard."""
    # Replacing an active native style can invalidate existing Qt widgets.
    if app.style().objectName().casefold() != "fusion":
        app.setStyle("Fusion")
    palette = app.palette()
    for role, color in (
        (QPalette.Window, QColor(30, 30, 30)), (QPalette.WindowText, Qt.white),
        (QPalette.Base, QColor(45, 45, 45)), (QPalette.AlternateBase, QColor(30, 30, 30)),
        (QPalette.ToolTipBase, Qt.white), (QPalette.ToolTipText, Qt.white),
        (QPalette.Text, Qt.white), (QPalette.Button, QColor(45, 45, 45)),
        (QPalette.ButtonText, Qt.white), (QPalette.BrightText, Qt.red),
        (QPalette.Highlight, QColor(0, 120, 212)), (QPalette.HighlightedText, Qt.black),
    ):
        palette.setColor(role, color)
    app.setPalette(palette)


def apply_dashboard_theme(root):
    """Share dashboard controls without importing any camera/SDK code."""
    apply_dashboard_palette(QApplication.instance())
    root.setStyleSheet(DASHBOARD_PANEL_STYLE)
