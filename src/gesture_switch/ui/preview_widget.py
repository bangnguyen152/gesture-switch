"""Live mirrored webcam preview widget with 2-hand 21-landmark skeleton and trail overlay."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from gesture_switch.models import HandFrame

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class CameraPreviewWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 220)
        self._image: QImage | None = None
        self._hand_frame: HandFrame | None = None
        self._status_text: str = "Đang chờ camera..."
        self._trail: list[tuple[float, float]] = []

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

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(QRectF(rect).adjusted(1, 1, -1, -1), 14.0, 14.0)
        painter.save()
        painter.setClipPath(clip_path)
        painter.fillRect(rect, QColor("#090d16"))

        draw_rect = rect
        if self._image is not None:
            scaled = self._image.scaled(
                rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            x0 = (rect.width() - scaled.width()) // 2
            y0 = (rect.height() - scaled.height()) // 2
            draw_rect = scaled.rect().translated(x0, y0)
            painter.drawImage(draw_rect, scaled)
        else:
            painter.setPen(QColor("#94a3b8"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._status_text)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 26), 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(clip_path)
            return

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

        # Draw 2-hand color-coded skeletons
        if self._hand_frame and self._hand_frame.hands:
            for hand in self._hand_frame.hands:
                color = QColor("#38bdf8") if hand.handedness == "Left" else QColor("#34d399")
                pen = QPen(color, 2.2)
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
                    painter.drawEllipse(p, 3.0, 3.0)

                if pts:
                    tag = "Trái" if hand.handedness == "Left" else "Phải"
                    wrist = pts[0]
                    painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                    painter.setPen(QColor("#ffffff"))
                    painter.drawText(
                        int(wrist.x() - 18), int(wrist.y() + 18), tag
                    )

        # Status badge at bottom
        if self._status_text:
            badge_h = 28
            badge_rect = draw_rect.adjusted(10, draw_rect.height() - badge_h - 10, -10, -10)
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
