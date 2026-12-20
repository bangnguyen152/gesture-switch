"""Live mirrored webcam preview widget with 2-hand skeleton and interactive draggable ROI grid."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from gesture_switch.gestures.features import palm_center
from gesture_switch.models import HandFrame

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

MIN_ROI_SIZE = 0.15


class CameraPreviewWidget(QWidget):
    roi_changed = Signal(object)  # emits list[float] [x1, y1, x2, y2]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 220)
        self.setMouseTracking(True)
        self._image: QImage | None = None
        self._hand_frame: HandFrame | None = None
        self._status_text: str = "Đang chờ camera..."
        self._trail: list[tuple[float, float]] = []

        self._roi_enabled: bool = False
        self._roi_editable: bool = True
        self._roi: list[float] = [0.15, 0.10, 0.85, 0.85]
        self._draw_rect: QRectF = QRectF()
        self._drag_mode: str | None = None
        self._drag_start_norm: tuple[float, float] = (0.0, 0.0)
        self._drag_start_roi: list[float] = [0.15, 0.10, 0.85, 0.85]

    @staticmethod
    def _clamp_roi(roi: Sequence[float]) -> list[float]:
        if len(roi) != 4:
            return [0.15, 0.10, 0.85, 0.85]
        x1 = max(0.0, min(1.0 - MIN_ROI_SIZE, float(roi[0])))
        y1 = max(0.0, min(1.0 - MIN_ROI_SIZE, float(roi[1])))
        x2 = max(x1 + MIN_ROI_SIZE, min(1.0, float(roi[2])))
        y2 = max(y1 + MIN_ROI_SIZE, min(1.0, float(roi[3])))
        return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]

    def set_roi(
        self,
        enabled: bool,
        roi: Sequence[float],
        editable: bool = True,
    ) -> None:
        self._roi_enabled = bool(enabled)
        self._roi = self._clamp_roi(roi)
        self._roi_editable = bool(editable)
        if not self._roi_enabled or not self._roi_editable:
            self._drag_mode = None
            self.unsetCursor()
        self.update()

    def roi(self) -> list[float]:
        return list(self._roi)

    def set_status_text(self, text: str) -> None:
        self._status_text = text
        self.update()

    def update_frame(
        self,
        rgb_image: np.ndarray,
        hand_frame: HandFrame,
        status_text: str = "",
        trail_points: list[tuple[float, float]] | None = None,
    ) -> None:
        h, w, ch = rgb_image.shape
        buf = np.ascontiguousarray(rgb_image)
        self._image = QImage(buf.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._hand_frame = hand_frame
        if status_text:
            self._status_text = status_text
        self._trail = list(trail_points) if trail_points else []
        self.update()

    def clear_preview(self, status_text: str) -> None:
        self._image = None
        self._hand_frame = None
        self._trail = []
        self._status_text = status_text
        self.update()

    def _compute_draw_rect(self) -> QRectF:
        rect = self.rect()
        if self._image is None or self._image.isNull():
            return QRectF(rect)
        scaled = self._image.size().scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x0 = (rect.width() - scaled.width()) / 2.0
        y0 = (rect.height() - scaled.height()) / 2.0
        return QRectF(x0, y0, float(scaled.width()), float(scaled.height()))

    def _roi_pixel_rect(self, draw_rect: QRectF) -> QRectF:
        x1, y1, x2, y2 = self._roi
        return QRectF(
            draw_rect.left() + x1 * draw_rect.width(),
            draw_rect.top() + y1 * draw_rect.height(),
            (x2 - x1) * draw_rect.width(),
            (y2 - y1) * draw_rect.height(),
        )

    def _hit_test_roi(self, pos: QPointF) -> str | None:
        if not self._roi_enabled or not self._roi_editable:
            return None
        draw_rect = self._draw_rect if not self._draw_rect.isEmpty() else self._compute_draw_rect()
        if draw_rect.width() <= 1.0 or draw_rect.height() <= 1.0:
            return None
        r = self._roi_pixel_rect(draw_rect)
        tol = 13.0

        corners = (
            ("tl", r.topLeft()),
            ("tr", r.topRight()),
            ("bl", r.bottomLeft()),
            ("br", r.bottomRight()),
        )
        for name, pt in corners:
            if abs(pos.x() - pt.x()) <= tol and abs(pos.y() - pt.y()) <= tol:
                return name

        if abs(pos.x() - r.left()) <= tol and r.top() - tol <= pos.y() <= r.bottom() + tol:
            return "l"
        if abs(pos.x() - r.right()) <= tol and r.top() - tol <= pos.y() <= r.bottom() + tol:
            return "r"
        if abs(pos.y() - r.top()) <= tol and r.left() - tol <= pos.x() <= r.right() + tol:
            return "t"
        if abs(pos.y() - r.bottom()) <= tol and r.left() - tol <= pos.x() <= r.right() + tol:
            return "b"
        if r.contains(pos):
            return "move"
        return None

    def _cursor_for_mode(self, mode: str | None) -> Qt.CursorShape:
        return {
            "tl": Qt.CursorShape.SizeFDiagCursor,
            "br": Qt.CursorShape.SizeFDiagCursor,
            "tr": Qt.CursorShape.SizeBDiagCursor,
            "bl": Qt.CursorShape.SizeBDiagCursor,
            "l": Qt.CursorShape.SizeHorCursor,
            "r": Qt.CursorShape.SizeHorCursor,
            "t": Qt.CursorShape.SizeVerCursor,
            "b": Qt.CursorShape.SizeVerCursor,
            "move": Qt.CursorShape.SizeAllCursor,
        }.get(mode or "", Qt.CursorShape.ArrowCursor)

    def _pos_to_norm(self, pos: QPointF) -> tuple[float, float]:
        draw_rect = self._draw_rect if not self._draw_rect.isEmpty() else self._compute_draw_rect()
        nx = (pos.x() - draw_rect.left()) / max(draw_rect.width(), 1.0)
        ny = (pos.y() - draw_rect.top()) / max(draw_rect.height(), 1.0)
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._roi_enabled and self._roi_editable:
            pos = event.position()
            mode = self._hit_test_roi(pos)
            if mode is not None:
                self._drag_mode = mode
                self._drag_start_norm = self._pos_to_norm(pos)
                self._drag_start_roi = list(self._roi)
                self.setCursor(self._cursor_for_mode(mode))
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag_mode is not None:
            nx, ny = self._pos_to_norm(pos)
            sx, sy = self._drag_start_norm
            dx, dy = nx - sx, ny - sy
            x1, y1, x2, y2 = self._drag_start_roi
            m = self._drag_mode

            if m == "move":
                w = x2 - x1
                h = y2 - y1
                nx1 = max(0.0, min(1.0 - w, x1 + dx))
                ny1 = max(0.0, min(1.0 - h, y1 + dy))
                self._roi = [round(nx1, 4), round(ny1, 4), round(nx1 + w, 4), round(ny1 + h, 4)]
            else:
                if "l" in m:
                    x1 = max(0.0, min(x2 - MIN_ROI_SIZE, x1 + dx))
                if "r" in m:
                    x2 = min(1.0, max(x1 + MIN_ROI_SIZE, x2 + dx))
                if "t" in m:
                    y1 = max(0.0, min(y2 - MIN_ROI_SIZE, y1 + dy))
                if "b" in m:
                    y2 = min(1.0, max(y1 + MIN_ROI_SIZE, y2 + dy))
                self._roi = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
            self.update()
            event.accept()
            return

        if self._roi_enabled and self._roi_editable:
            hit = self._hit_test_roi(pos)
            self.setCursor(self._cursor_for_mode(hit))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_mode is not None:
            self._drag_mode = None
            self.setCursor(self._cursor_for_mode(self._hit_test_roi(event.position())))
            self.roi_changed.emit(list(self._roi))
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _draw_roi_overlay(self, painter: QPainter, draw_rect: QRectF) -> None:
        roi_rect = self._roi_pixel_rect(draw_rect)

        # Dim outside area cleanly
        mask_path = QPainterPath()
        mask_path.setFillRule(Qt.FillRule.OddEvenFill)
        mask_path.addRect(draw_rect)
        mask_path.addRoundedRect(roi_rect, 8.0, 8.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(5, 8, 16, 150))
        painter.drawPath(mask_path)

        # 3x3 Rule-of-Thirds dashed grid lines inside active zone
        grid_pen = QPen(QColor(56, 189, 248, 105), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(grid_pen)
        for frac in (1.0 / 3.0, 2.0 / 3.0):
            gx = roi_rect.left() + roi_rect.width() * frac
            gy = roi_rect.top() + roi_rect.height() * frac
            painter.drawLine(QPointF(gx, roi_rect.top()), QPointF(gx, roi_rect.bottom()))
            painter.drawLine(QPointF(roi_rect.left(), gy), QPointF(roi_rect.right(), gy))

        # Outer cyan glow + crisp border
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(56, 189, 248, 65), 5.0))
        painter.drawRoundedRect(roi_rect, 8.0, 8.0)
        painter.setPen(QPen(QColor("#38bdf8"), 2.0))
        painter.drawRoundedRect(roi_rect, 8.0, 8.0)

        # Bold L-shaped corner handles when editable
        if self._roi_editable:
            handle_len = min(16.0, roi_rect.width() * 0.24, roi_rect.height() * 0.24)
            handle_pen = QPen(QColor("#f8fafc"), 3.2)
            handle_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(handle_pen)
            l, t, r, b = roi_rect.left(), roi_rect.top(), roi_rect.right(), roi_rect.bottom()
            painter.drawLine(QPointF(l, t + handle_len), QPointF(l, t))
            painter.drawLine(QPointF(l, t), QPointF(l + handle_len, t))
            painter.drawLine(QPointF(r - handle_len, t), QPointF(r, t))
            painter.drawLine(QPointF(r, t), QPointF(r, t + handle_len))
            painter.drawLine(QPointF(l, b - handle_len), QPointF(l, b))
            painter.drawLine(QPointF(l, b), QPointF(l + handle_len, b))
            painter.drawLine(QPointF(r - handle_len, b), QPointF(r, b))
            painter.drawLine(QPointF(r, b), QPointF(r, b - handle_len))

        # Compact zone label pill
        label = "Vùng nhận diện • Kéo lưới" if self._roi_editable else "Vùng nhận diện"
        font = QFont("Segoe UI", 8, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        pill_w = min(roi_rect.width() - 8.0, fm.horizontalAdvance(label) + 16.0)
        if pill_w >= 64.0:
            pill_rect = QRectF(roi_rect.left() + 6.0, roi_rect.top() + 6.0, pill_w, 20.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(8, 22, 42, 205))
            painter.drawRoundedRect(pill_rect, 6.0, 6.0)
            painter.setPen(QColor("#7dd3fc"))
            painter.drawText(
                pill_rect.adjusted(6, 0, -6, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                fm.elidedText(label, Qt.TextElideMode.ElideRight, int(pill_w - 12)),
            )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(QRectF(rect).adjusted(1, 1, -1, -1), 14.0, 14.0)
        painter.save()
        painter.setClipPath(clip_path)
        painter.fillRect(rect, QColor("#090d16"))

        draw_rect = self._compute_draw_rect()
        self._draw_rect = draw_rect

        if self._image is not None:
            scaled = self._image.scaled(
                rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            painter.drawImage(draw_rect.toRect(), scaled)
        else:
            painter.setPen(QColor("#94a3b8"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._status_text)
            if self._roi_enabled:
                self._draw_roi_overlay(painter, draw_rect)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 26), 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(clip_path)
            return

        # Draw ROI vignette & interactive grid before skeletons so active hands pop above mask
        if self._roi_enabled:
            self._draw_roi_overlay(painter, draw_rect)

        # Draw motion trail if recording
        if len(self._trail) >= 2:
            pen = QPen(QColor("#f59e0b"), 3.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            for i in range(1, len(self._trail)):
                p1 = QPointF(
                    draw_rect.left() + self._trail[i - 1][0] * draw_rect.width(),
                    draw_rect.top() + self._trail[i - 1][1] * draw_rect.height(),
                )
                p2 = QPointF(
                    draw_rect.left() + self._trail[i][0] * draw_rect.width(),
                    draw_rect.top() + self._trail[i][1] * draw_rect.height(),
                )
                painter.drawLine(p1, p2)

        # Draw 2-hand color-coded skeletons (dimmed when outside active ROI)
        if self._hand_frame and self._hand_frame.hands:
            rx1, ry1, rx2, ry2 = self._roi
            for hand in self._hand_frame.hands:
                inside = True
                if self._roi_enabled and hand.landmarks:
                    cx, cy = palm_center(hand.landmarks)
                    inside = rx1 <= cx <= rx2 and ry1 <= cy <= ry2
                if inside:
                    color = QColor("#38bdf8") if hand.handedness == "Left" else QColor("#34d399")
                else:
                    color = QColor(100, 116, 139, 145)
                pen = QPen(color, 2.2 if inside else 1.5)
                painter.setPen(pen)
                pts = [
                    QPointF(
                        draw_rect.left() + lm.x * draw_rect.width(),
                        draw_rect.top() + lm.y * draw_rect.height(),
                    )
                    for lm in hand.landmarks
                ]
                for a, b in HAND_CONNECTIONS:
                    if a < len(pts) and b < len(pts):
                        painter.drawLine(pts[a], pts[b])

                painter.setBrush(color)
                for p in pts:
                    painter.drawEllipse(p, 3.0 if inside else 2.2, 3.0 if inside else 2.2)

                if pts:
                    tag = "Trái" if hand.handedness == "Left" else "Phải"
                    if not inside:
                        tag = f"{tag} (ngoài vùng)"
                    wrist = pts[0]
                    painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                    painter.setPen(QColor("#ffffff") if inside else QColor("#94a3b8"))
                    painter.drawText(
                        int(wrist.x() - 18), int(wrist.y() + 18), tag
                    )

        # Status badge at bottom
        if self._status_text:
            badge_h = 28
            badge_rect = draw_rect.toRect().adjusted(
                10, int(draw_rect.height()) - badge_h - 10, -10, -10
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(10, 14, 24, 205))
            painter.drawRoundedRect(badge_rect, 9, 9)
            painter.setPen(QColor("#e5e7eb"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(
                badge_rect.adjusted(10, 0, -10, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._status_text,
            )

        painter.restore()
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(clip_path)
