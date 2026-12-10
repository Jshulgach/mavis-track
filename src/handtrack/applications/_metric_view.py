"""Interactive metric view of calibrated landmarks."""

import math
from functools import lru_cache

import numpy as np
from PyQt5.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

AXIS_COLORS = ("#ef817f", "#98d58c", "#83b8ff")
LANDMARK_COLORS = {"hand": "#8bddba", "body": "#79b9eb", "face": "#cbb1fa"}
SUPPORT_COLORS = ("#9098a5", "#efb45d", "#87caef", "#91df9e")


@lru_cache(maxsize=3)
def _connections(region):
    from mavis_track._mediapipe import solutions

    links = {
        "hand": solutions.hands.HAND_CONNECTIONS,
        "body": solutions.pose.POSE_CONNECTIONS,
        "face": solutions.face_mesh.FACEMESH_CONTOURS,
    }
    return np.array(sorted(links[region]), dtype=int)


def _grid_spacing(span):
    requested = span / 3.
    unit = 10. ** math.floor(math.log10(requested))
    return next(step * unit for step in (1, 2, 5, 10) if step * unit >= requested)


class MetricScene(QWidget):
    """Orbit and inspect an orthographic view without changing the measured coordinates."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(1, 1)
        self.setMouseTracking(True)
        self.setToolTip("Left drag to orbit. Right or middle drag to pan. Scroll to zoom. "
                        "Hover a landmark to read its calibrated coordinates.")
        self._objects = []
        self._bounds = None
        self._faces = None
        self._mesh_links = None
        self._drag_position = None
        self._cursor_position = None
        self._drag_button = Qt.NoButton
        self.workspace = None
        self.show_camera_support = False
        self._fit_on_first_data = True
        self._restore_camera()

    def _restore_camera(self):
        self.center = np.zeros(3) if self.workspace is not None else np.array([0., 0., .6])
        self.span = .9
        self.yaw = -.55
        self.pitch = .38

    def set_workspace(self, workspace):
        if workspace is self.workspace:
            return
        self.workspace = workspace
        self.clear_scene()
        self.reset_view()
        self._fit_on_first_data = workspace is None

    def reset_view(self):
        self._restore_camera()
        self._fit_on_first_data = False
        self.update()

    def fit_data(self):
        if self._bounds is not None:
            low, high = self._bounds
            self.center = (low + high) / 2.
            self.span = float(np.clip(np.linalg.norm(high - low) * .72, .035, 100.))
            self._fit_on_first_data = False
            self.update()

    def set_camera_support_visible(self, visible):
        self.show_camera_support = visible
        self.update()

    def _add_landmarks(self, points, valid, region, color=None, *, pick=True, counts=None):
        data = np.asarray(points, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3:
            return
        visible = np.isfinite(data).all(axis=1)
        if valid is not None:
            visible &= np.asarray(valid, dtype=bool)
        else:
            # The legacy hands tracker uses zero vectors for missing joints.
            visible &= np.any(data != 0., axis=1)
        if visible.any():
            if self.workspace is not None:
                data = self.workspace.transform(data)
            self._objects.append((data, visible, _connections(region),
                                  color or LANDMARK_COLORS[region], pick,
                                  None if counts is None else np.asarray(counts, dtype=int)))

    def set_scene(self, hands, *, masks=None, regions=None, raw_hands=None, meshes=None, faces=None,
                  camera_counts=None):
        self._objects.clear()
        if meshes is not None and faces is not None:
            if faces is not self._faces:
                triangles = np.asarray(faces, dtype=int)
                pairs = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
                self._mesh_links = np.unique(np.sort(pairs, axis=1), axis=0)
                self._faces = faces
            for mesh in meshes:
                points = np.asarray(mesh, dtype=float)
                if self.workspace is not None:
                    points = self.workspace.transform(points)
                self._objects.append((points, np.isfinite(points).all(axis=1),
                                      self._mesh_links, "#4f7f77", False, None))
        if regions is not None:
            for item in regions:
                self._add_landmarks(item.points, item.valid, item.region, counts=getattr(item, "camera_counts", None))
        else:
            for index, points in enumerate(hands):
                self._add_landmarks(points, None if masks is None else masks[index], "hand",
                                    counts=None if camera_counts is None else camera_counts[index])
            for points in raw_hands or ():
                self._add_landmarks(points, None, "hand", "#858b94", pick=False)
        landmarks = [points[valid] for points, valid, _, _, pick, _ in self._objects if pick]
        if landmarks:
            data = np.concatenate(landmarks)
            self._bounds = data.min(axis=0), data.max(axis=0)
        else:
            self._bounds = None
        if self._fit_on_first_data:
            self.fit_data()
        self.update()

    def clear_scene(self):
        if self._objects:
            self._objects.clear()
            self._bounds = None
            self.update()

    def _basis(self):
        sine, cosine = math.sin(self.yaw), math.cos(self.yaw)
        tilt = math.sin(self.pitch)
        basis = np.array([[cosine, 0., -sine], [sine * tilt, -math.cos(self.pitch), cosine * tilt]])
        if self.workspace is not None:
            basis = basis[:, [0, 2, 1]] * [1., 1., -1.]
        return basis

    def _scale(self):
        return max(1, min(self.width(), self.height())) / (2. * self.span)

    def project(self, points):
        """Convert active-frame coordinates in metres to viewport pixels."""
        xy = (np.asarray(points) - self.center) @ self._basis().T
        return xy * [self._scale(), -self._scale()] + [self.width() / 2., self.height() / 2.]

    def _draw_segments(self, painter, points, color, width=1.):
        painter.setPen(QPen(QColor(color), width))
        painter.drawLines([QLineF(*start, *end) for start, end in points])

    def _draw_axis_ticks(self, painter, step, low, high):
        metrics = painter.fontMetrics()
        viewport = QRectF(self.rect()).adjusted(5., 2 * metrics.height() + 8., -5., -5.)
        occupied = [QRectF(6., self.height() - 74., 60., 68.)]
        for axis, (name, color) in enumerate(zip("XYZ", AXIS_COLORS)):
            direction = self._basis()[:, axis] * [1., -1.]
            length = np.linalg.norm(direction)
            if length * self._scale() * step < 10.:
                continue
            normal = np.array([-direction[1], direction[0]]) / length
            if normal[1] < 0:
                normal *= -1
            first, last = round(low[axis] / step), round(high[axis] / step)
            for tick in range(first, last + 1):
                if tick == 0:
                    continue
                point = np.zeros(3)
                point[axis] = tick * step
                pixel = self.project(point)
                if not viewport.contains(QPointF(*pixel)):
                    continue
                start, end = pixel - normal * 3., pixel + normal * 3.
                painter.setPen(QPen(QColor(color), 1.))
                painter.drawLine(QPointF(*start), QPointF(*end))
                text = f"{name} {point[axis]:g}"
                width = metrics.horizontalAdvance(text) + 6.
                height = metrics.height() + 2.
                gap = 5. + abs(normal[0]) * width / 2. + abs(normal[1]) * height / 2.
                center = pixel + normal * gap
                label = QRectF(center[0] - width / 2., center[1] - height / 2., width, height)
                if viewport.contains(label) and all(not label.intersects(other) for other in occupied):
                    painter.fillRect(label, QColor(28, 32, 39, 220))
                    painter.drawText(label, Qt.AlignCenter, text)
                    occupied.append(label)

    def _draw_grid(self, painter):
        step = _grid_spacing(self.span)
        reach = 3 * self.span
        low = np.floor((self.center - reach) / step) * step
        high = np.ceil((self.center + reach) / step) * step
        horizontal = 1 if self.workspace is not None else 2
        segments = []
        for axis, along in ((0, horizontal), (horizontal, 0)):
            ticks = np.arange(low[axis], high[axis] + step / 2, step)
            lines = np.zeros((len(ticks), 2, 3))
            lines[:, :, axis] = ticks[:, None]
            lines[:, :, along] = [low[along], high[along]]
            segments.append(lines)
        grid = np.concatenate(segments)
        self._draw_segments(painter, self.project(grid), "#353c45")
        axis_end = np.diag(np.maximum(high, step))
        axis_start = np.diag(np.minimum(low, 0.))
        for axis, color in enumerate(AXIS_COLORS):
            self._draw_segments(painter, self.project([[axis_start[axis], axis_end[axis]]]), color, 1.2)
        self._draw_axis_ticks(painter, step, low, high)
        origin = QPointF(*self.project([0., 0., 0.]))
        painter.setPen(QColor("#c4cbd5"))
        painter.drawText(origin + QPointF(5., 13.), "0")

        # Keep axis directions visible even when the rig origin is off screen.
        anchor = QPointF(35., self.height() - 44.)
        for direction, color, name in zip(self._basis().T, AXIS_COLORS, "XYZ"):
            tip = anchor + QPointF(22. * direction[0], -22. * direction[1])
            painter.setPen(QPen(QColor(color), 1.6))
            painter.drawLine(anchor, tip)
            painter.drawText(tip + QPointF(3., -2.), name)
        return step

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1c2027"))
        painter.setRenderHint(QPainter.Antialiasing, True)
        step = self._draw_grid(painter)
        nearest = None
        nearest_count = None
        nearest_distance = 12. ** 2
        for points, valid, links, color, pick, counts in self._objects:
            xy = self.project(points)
            links = links[np.max(links, axis=1) < len(xy)]
            visible = links[valid[links].all(axis=1)]
            if len(visible):
                self._draw_segments(painter, xy[visible], color, 1.4 if pick else .7)
            if pick:
                if self.show_camera_support and counts is not None:
                    groups = np.clip(counts - 1, 0, 3)
                    for group, support_color in enumerate(SUPPORT_COLORS):
                        dots = xy[valid & (groups == group)]
                        if len(dots):
                            painter.setPen(QPen(QColor(support_color), 4., Qt.SolidLine, Qt.RoundCap))
                            painter.drawPoints([QPointF(*point) for point in dots])
                else:
                    painter.setPen(QPen(QColor(color), 3., Qt.SolidLine, Qt.RoundCap))
                    painter.drawPoints([QPointF(*point) for point in xy[valid]])
                if self._cursor_position is not None:
                    cursor = np.array([self._cursor_position.x(), self._cursor_position.y()])
                    distances = np.sum((xy[valid] - cursor) ** 2, axis=1)
                    index = int(np.argmin(distances))
                    if distances[index] < nearest_distance:
                        nearest_distance = float(distances[index])
                        nearest = points[valid][index]
                        nearest_count = None if counts is None else counts[valid][index]
        frame = "Workspace" if self.workspace is not None else "Camera 0"
        caption = f"{frame} · metres    Grid {step:g} m"
        if nearest is not None:
            caption += "\n" + "   ".join(f"{axis} {value:+.3f} m" for axis, value in zip("XYZ", nearest))
            if nearest_count is not None:
                caption += f" · {nearest_count} cameras" if nearest_count else " · No triangulated views"
        elif self._bounds is not None:
            spans = self._bounds[1] - self._bounds[0]
            dimensions = " × ".join(f"{value:.2f}" for value in spans)
            caption += f"\nXYZ span {dimensions} m"
        elif not self._objects:
            caption += "\nWaiting for calibrated landmarks"
        if self.show_camera_support:
            caption += "\nCameras per joint: 2 amber · 3 blue · 4+ green"
        rect = QRectF(9., 6., max(1., self.width() - 18.), self.height())
        flags = Qt.AlignTop | Qt.AlignLeft | Qt.TextWordWrap
        bounds = painter.boundingRect(rect, flags, caption)
        painter.fillRect(bounds.adjusted(-4., -2., 4., 2.), QColor(28, 32, 39, 228))
        painter.setPen(QColor("#e3e9f1"))
        painter.drawText(rect, flags, caption)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            self._drag_button = event.button()
            self._drag_position = event.localPos()
            self._fit_on_first_data = False
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event):
        position = event.localPos()
        self._cursor_position = position
        if self._drag_position is not None:
            delta = position - self._drag_position
            if self._drag_button == Qt.LeftButton:
                self.yaw += delta.x() * .009
                self.pitch = float(np.clip(self.pitch - delta.y() * .009, -1.55, 1.55))
            else:
                self.center += np.array([-delta.x(), delta.y()]) @ self._basis() / self._scale()
            self._drag_position = position
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == self._drag_button:
            self._drag_position = None
            self._drag_button = Qt.NoButton
            self.unsetCursor()

    def leaveEvent(self, event):
        self._cursor_position = None
        self.update()

    def wheelEvent(self, event):
        wheel = event.angleDelta().y()
        if not wheel:
            return
        self._fit_on_first_data = False
        self.span = float(np.clip(self.span * math.exp(float(np.clip(-wheel / 720., -2., 2.))), .01, 100.))
        self.update()
        event.accept()


class ReconstructionPanel(QStackedWidget):
    """Switch between the existing fixed projections and the metric workspace."""

    def __init__(self, fixed_view):
        super().__init__()
        self.setMinimumSize(160, 120)
        self.fixed_view = fixed_view
        self._last_frame = ((), (), {})
        self.addWidget(fixed_view)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.scene = MetricScene()
        layout.addWidget(self.scene, 1)

        controls = QHBoxLayout()
        fit = QPushButton("Fit data")
        fit.setToolTip("Frame the current reconstruction without changing its world coordinates.")
        fit.clicked.connect(self.scene.fit_data)
        reset = QPushButton("Reset view")
        reset.setToolTip("Return to the default view for the active coordinate frame.")
        reset.clicked.connect(self.scene.reset_view)
        controls.addWidget(fit)
        controls.addWidget(reset)
        layout.addLayout(controls)
        self.camera_support_checkbox = QCheckBox("Camera support")
        self.camera_support_checkbox.setToolTip("Color joints by contributing cameras. Hover for the exact count.")
        self.camera_support_checkbox.toggled.connect(self.scene.set_camera_support_visible)
        layout.addWidget(self.camera_support_checkbox)
        self.addWidget(page)

    @property
    def interactive(self):
        return self.currentIndex() == 1

    def set_interactive(self, enabled):
        self.setCurrentIndex(1 if enabled else 0)

    def remember_frame(self, raw_hands, filtered_hands, **options):
        self._last_frame = (raw_hands, filtered_hands, options)

    def redraw(self, render):
        raw_hands, filtered_hands, options = self._last_frame
        render(raw_hands, filtered_hands, **options)

    def clear(self):
        self._last_frame = ((), (), {})
        self.fixed_view.clear()
        self.scene.clear_scene()


def select_fixed_view(owner, attribute, enabled):
    setattr(owner, attribute, enabled)
    owner.interactive_3d_checkbox.setChecked(False)
    if not owner.show_3d_checkbox.isChecked():
        owner.show_3d_checkbox.setChecked(True)
    elif owner.analysis_tabs.currentIndex() != 0:
        owner.analysis_tabs.setCurrentIndex(0)
    owner.view_3d_panel.redraw(owner.update_3d_view)


def select_interactive_view(owner, enabled):
    owner.view_3d_panel.set_interactive(enabled)
    if enabled:
        owner.show_3d_checkbox.setChecked(True)
        owner.analysis_tabs.setCurrentIndex(0)
    owner.view_3d_panel.redraw(owner.update_3d_view)
