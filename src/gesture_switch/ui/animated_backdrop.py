"""Animated ambient aurora mesh-gradient backdrop for Gesture Studio (auto-pauses when hidden)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QRadialGradient
from PySide6.QtWidgets import QWidget


class AnimatedBackdropWidget(QWidget):
    """Paints drifting ambient aurora orbs behind frosted glass UI cards (0% CPU when hidden)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)  # smooth ~30 FPS only while Studio window is open
        self._timer.timeout.connect(self._tick)

    def _tick(self) -> None:
        self._phase = (self._phase + 0.016) % (2.0 * math.pi)
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        if w <= 0 or h <= 0:
            return

        # Deep midnight gradient base
        base = QLinearGradient(0.0, 0.0, w, h)
        base.setColorAt(0.0, QColor("#070b14"))
        base.setColorAt(0.5, QColor("#0b1120"))
        base.setColorAt(1.0, QColor("#090d1a"))
        painter.fillRect(self.rect(), base)

        t = self._phase
        orbs = (
            (
                w * (0.18 + 0.09 * math.sin(t * 0.9)),
                h * (0.20 + 0.08 * math.cos(t * 0.7)),
                max(w, h) * 0.42,
                QColor(14, 165, 233, 46),  # luminous cyan
            ),
            (
                w * (0.82 + 0.08 * math.cos(t * 0.8 + 1.2)),
                h * (0.24 + 0.09 * math.sin(t * 0.6 + 0.5)),
                max(w, h) * 0.44,
                QColor(139, 92, 246, 44),  # royal violet
            ),
            (
                w * (0.52 + 0.11 * math.sin(t * 0.7 + 2.4)),
                h * (0.86 + 0.07 * math.cos(t * 0.9 + 1.8)),
                max(w, h) * 0.40,
                QColor(16, 185, 129, 36),  # soft emerald
            ),
            (
                w * (0.22 + 0.07 * math.cos(t * 0.6 + 3.8)),
                h * (0.78 + 0.06 * math.sin(t * 0.8 + 2.1)),
                max(w, h) * 0.34,
                QColor(79, 70, 229, 36),   # deep indigo
            ),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        for cx, cy, rad, col in orbs:
            grad = QRadialGradient(QPointF(cx, cy), rad)
            grad.setColorAt(0.0, col)
            grad.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
            painter.setBrush(grad)
            painter.drawEllipse(QPointF(cx, cy), rad, rad)
