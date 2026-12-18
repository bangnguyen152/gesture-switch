"""Frameless, transparent, click-through, non-focus-stealing HUD overlay."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from gesture_switch.models import HoldProgress
from gesture_switch.windows.switcher_session import SwitcherViewState


class HudOverlay(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._mode: str = "none"  # "switcher" | "hold" | "toast" | "none"
        self._switcher_state: SwitcherViewState | None = None
        self._switcher_icons: list[QIcon] = []
        self._hold: HoldProgress | None = None
        self._hold_icon: QIcon | None = None
        self._toast_text: str = ""
        self._toast_icon: QIcon | None = None

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)

    def _center_on_primary_screen(self, width: int, height: int, y_ratio: float = 0.5) -> None:
        self.resize(width, height)
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.left() + (geo.width() - width) // 2
        y = geo.top() + int((geo.height() - height) * y_ratio)
        self.move(x, y)

    def show_switcher(
        self,
        state: SwitcherViewState,
        icon_provider: Callable[[str], QIcon],
    ) -> None:
        if not state.active or not state.windows:
            if self._mode == "switcher":
                self._mode = "none"
                self._switcher_state = None
                self._switcher_icons = []
                self.hide()
            return

        self._toast_timer.stop()
        self._mode = "switcher"
        self._switcher_state = state
        self._switcher_icons = [icon_provider(w.exe_path) for w in state.windows]

        visible_count = min(len(state.windows), 8)
        width = max(320, visible_count * 92 + 40)
        height = 124
        self._center_on_primary_screen(width, height, y_ratio=0.45)
        self.show()
        self.update()

    def show_hold_progress(
        self,
        progress: HoldProgress | None,
        icon: QIcon | None = None,
    ) -> None:
        if progress is None:
            if self._mode == "hold":
                self._mode = "none"
                self._hold = None
                self._hold_icon = None
                self.hide()
            return

        if self._mode == "switcher":
            return

        self._toast_timer.stop()
        self._mode = "hold"
        self._hold = progress
        self._hold_icon = icon
        self._center_on_primary_screen(300, 74, y_ratio=0.84)
        self.show()
        self.update()

    def show_action_toast(
        self,
        text: str,
        icon: QIcon | None = None,
        duration_ms: int = 1200,
    ) -> None:
        self._mode = "toast"
        self._toast_text = text
        self._toast_icon = icon
        self._center_on_primary_screen(320, 62, y_ratio=0.84)
        self.show()
        self.update()
        self._toast_timer.start(duration_ms)

    def _clear_toast(self) -> None:
        if self._mode == "toast":
            self._mode = "none"
            self.hide()

    def paintEvent(self, _event) -> None:
        if self._mode == "none":
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(4, 4, -4, -4)

        border_color = QColor(255, 255, 255, 40)
        if (
            self._mode == "switcher"
            and self._switcher_state is not None
            and self._switcher_state.hit_boundary
        ):
            border_color = QColor("#f59e0b")

        painter.setBrush(QColor(18, 22, 31, 232))
        painter.setPen(QPen(border_color, 1.5))
        painter.drawRoundedRect(rect, 18, 18)

        if self._mode == "switcher" and self._switcher_state is not None:
            self._paint_switcher(painter, rect)
        elif self._mode == "hold" and self._hold is not None:
            self._paint_hold(painter, rect)
        elif self._mode == "toast":
            self._paint_toast(painter, rect)

    def _paint_switcher(self, painter: QPainter, rect: QRect) -> None:
        assert self._switcher_state is not None
        wins = self._switcher_state.windows
        sel = self._switcher_state.selected_index
        max_items = 8
        start = 0
        if len(wins) > max_items:
            start = max(0, min(sel - max_items // 2, len(wins) - max_items))
        slice_wins = wins[start : start + max_items]
        slice_icons = self._switcher_icons[start : start + max_items]

        item_w = 88
        total_w = len(slice_wins) * item_w
        x0 = rect.left() + (rect.width() - total_w) // 2
        top_y = rect.top() + 14

        for idx, (win, icon) in enumerate(zip(slice_wins, slice_icons)):
            abs_idx = start + idx
            tile = QRect(x0 + idx * item_w + 4, top_y, item_w - 8, 66)
            is_selected = abs_idx == sel
            if is_selected:
                painter.setBrush(QColor(56, 189, 248, 52))
                painter.setPen(QPen(QColor("#38bdf8"), 2.0))
                painter.drawRoundedRect(tile, 12, 12)
            else:
                painter.setBrush(QColor(255, 255, 255, 10))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(tile, 12, 12)

            icon_rect = QRect(tile.center().x() - 18, tile.top() + 12, 36, 36)
            if not icon.isNull():
                icon.paint(painter, icon_rect)
            else:
                painter.setBrush(QColor("#334155"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(icon_rect, 8, 8)
                painter.setPen(QColor("#f8fafc"))
                painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
                letter = (win.title[:1] or "?").upper()
                painter.drawText(icon_rect, Qt.AlignmentFlag.AlignCenter, letter)

            if win.is_minimized:
                painter.setBrush(QColor("#f59e0b"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(tile.right() - 12, tile.top() + 6, 7, 7)

        active_win = wins[sel]
        suffix = "  •  Đang thu nhỏ (dừng để mở)" if active_win.is_minimized else ""
        title_rect = QRect(rect.left() + 14, rect.bottom() - 32, rect.width() - 28, 24)
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        elided = painter.fontMetrics().elidedText(
            active_win.title + suffix, Qt.TextElideMode.ElideRight, title_rect.width()
        )
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, elided)

    def _paint_hold(self, painter: QPainter, rect: QRect) -> None:
        assert self._hold is not None
        ring_rect = QRectF(rect.left() + 16, rect.top() + 12, 42, 42)
        painter.setPen(QPen(QColor(255, 255, 255, 35), 4.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring_rect)

        pen = QPen(QColor("#34d399"), 4.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        span_angle = -int(round(self._hold.progress * 360 * 16))
        painter.drawArc(ring_rect, 90 * 16, span_angle)

        if self._hold_icon is not None and not self._hold_icon.isNull():
            self._hold_icon.paint(
                painter, QRect(int(ring_rect.left() + 9), int(ring_rect.top() + 9), 24, 24)
            )
        else:
            painter.setPen(QColor("#e2e8f0"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(ring_rect, Qt.AlignmentFlag.AlignCenter, f"{int(self._hold.progress * 100)}%")

        text_rect = QRect(rect.left() + 72, rect.top() + 12, rect.width() - 86, 42)
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
            self._hold.app_name,
        )
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
            f"Giữ cử chỉ: {self._hold.binding_name}",
        )

    def _paint_toast(self, painter: QPainter, rect: QRect) -> None:
        left_pad = 18
        if self._toast_icon is not None and not self._toast_icon.isNull():
            self._toast_icon.paint(painter, QRect(rect.left() + 16, rect.center().y() - 12, 24, 24))
            left_pad = 50
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        painter.drawText(
            rect.adjusted(left_pad, 0, -14, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._toast_text,
        )
