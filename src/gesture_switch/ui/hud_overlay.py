"""Dynamic Island-style top-center animated HUD overlay (click-through, non-focus-stealing)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEasingCurve, QRect, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QApplication, QWidget

from gesture_switch.models import HoldProgress
from gesture_switch.windows.switcher_session import SwitcherViewState

CANVAS_WIDTH = 760
CANVAS_HEIGHT = 156
COLLAPSED_W = 124.0
COLLAPSED_H = 30.0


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
        self._collapsing: bool = False
        self._switcher_state: SwitcherViewState | None = None
        self._switcher_icons: list[QIcon] = []
        self._hold: HoldProgress | None = None
        self._hold_icon: QIcon | None = None
        self._toast_text: str = ""
        self._toast_icon: QIcon | None = None

        # Animated Dynamic Island geometry inside the fixed transparent top-center canvas
        self._curr_w: float = COLLAPSED_W
        self._curr_h: float = COLLAPSED_H
        self._curr_alpha: float = 0.0
        self._start_w: float = COLLAPSED_W
        self._start_h: float = COLLAPSED_H
        self._start_alpha: float = 0.0
        self._target_w: float = COLLAPSED_W
        self._target_h: float = COLLAPSED_H
        self._target_alpha: float = 0.0

        self._morph_anim = QVariantAnimation(self)
        self._morph_anim.setStartValue(0.0)
        self._morph_anim.setEndValue(1.0)
        self._morph_anim.valueChanged.connect(self._on_morph_tick)
        self._morph_anim.finished.connect(self._on_morph_finished)

        # Smooth sliding selection highlight index inside Switcher Island
        self._visual_sel_idx: float = 0.0
        self._sel_anim = QVariantAnimation(self)
        self._sel_anim.setDuration(190)
        self._sel_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._sel_anim.valueChanged.connect(self._on_sel_tick)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)

        self._position_top_center()

    @property
    def target_pill_size(self) -> tuple[float, float]:
        return (self._target_w, self._target_h)

    def _position_top_center(self) -> None:
        self.resize(CANVAS_WIDTH, CANVAS_HEIGHT)
        screen = QApplication.primaryScreen()
        if screen is None:
            self.move(100, 12)
            return
        geo = screen.availableGeometry()
        x = geo.left() + (geo.width() - CANVAS_WIDTH) // 2
        y = geo.top() + 10
        self.move(x, y)

    def _animate_to(
        self,
        target_w: float,
        target_h: float,
        target_alpha: float,
        duration_ms: int,
        collapsing: bool = False,
    ) -> None:
        self._collapsing = collapsing
        self._start_w = self._curr_w
        self._start_h = self._curr_h
        self._start_alpha = self._curr_alpha
        self._target_w = target_w
        self._target_h = target_h
        self._target_alpha = target_alpha

        self._morph_anim.stop()
        self._morph_anim.setDuration(duration_ms)
        if collapsing:
            self._morph_anim.setEasingCurve(QEasingCurve.Type.InCubic)
        else:
            curve = QEasingCurve(QEasingCurve.Type.OutBack)
            curve.setOvershoot(0.85)
            self._morph_anim.setEasingCurve(curve)
        self._morph_anim.start()

    def _on_morph_tick(self, value: float) -> None:
        t = float(value)
        self._curr_w = max(84.0, self._start_w + (self._target_w - self._start_w) * t)
        self._curr_h = max(24.0, self._start_h + (self._target_h - self._start_h) * t)
        t_alpha = max(0.0, min(1.0, t))
        self._curr_alpha = self._start_alpha + (self._target_alpha - self._start_alpha) * t_alpha
        self.update()

    def _on_morph_finished(self) -> None:
        self._curr_w = self._target_w
        self._curr_h = self._target_h
        self._curr_alpha = self._target_alpha
        if self._collapsing:
            self._collapsing = False
            self._mode = "none"
            self._switcher_state = None
            self._switcher_icons = []
            self._hold = None
            self._hold_icon = None
            self.hide()
        else:
            self.update()

    def _on_sel_tick(self, value: float) -> None:
        self._visual_sel_idx = float(value)
        self.update()

    def _collapse_and_hide(self) -> None:
        if not self.isVisible() or self._collapsing:
            return
        self._animate_to(
            COLLAPSED_W,
            COLLAPSED_H,
            0.0,
            duration_ms=200,
            collapsing=True,
        )

    def show_switcher(
        self,
        state: SwitcherViewState,
        icon_provider: Callable[[str], QIcon],
    ) -> None:
        if not state.active or not state.windows:
            if self._mode == "switcher":
                self._collapse_and_hide()
            return

        self._toast_timer.stop()
        was_switcher = self._mode == "switcher" and self.isVisible() and not self._collapsing
        self._mode = "switcher"
        self._switcher_state = state
        self._switcher_icons = [icon_provider(w.exe_path) for w in state.windows]

        visible_count = min(len(state.windows), 8)
        target_w = float(min(CANVAS_WIDTH - 24, max(340, visible_count * 82 + 44)))
        target_h = 118.0

        self._position_top_center()
        if not self.isVisible():
            self._curr_w = COLLAPSED_W
            self._curr_h = COLLAPSED_H
            self._curr_alpha = 0.0
            self._visual_sel_idx = float(state.selected_index)
            self.show()
            self._animate_to(target_w, target_h, 1.0, duration_ms=280, collapsing=False)
        elif not was_switcher or abs(self._target_w - target_w) > 4 or abs(self._target_h - target_h) > 4:
            self._visual_sel_idx = float(state.selected_index)
            self._animate_to(target_w, target_h, 1.0, duration_ms=250, collapsing=False)
        else:
            # Smoothly glide the glowing highlight tile to the newly selected app
            self._sel_anim.stop()
            self._sel_anim.setStartValue(self._visual_sel_idx)
            self._sel_anim.setEndValue(float(state.selected_index))
            self._sel_anim.start()
            self.update()

    def show_hold_progress(
        self,
        progress: HoldProgress | None,
        icon: QIcon | None = None,
    ) -> None:
        if progress is None:
            if self._mode == "hold":
                self._collapse_and_hide()
            return

        if self._mode == "switcher" and not self._collapsing:
            return

        self._toast_timer.stop()
        already_hold = self._mode == "hold" and self.isVisible() and not self._collapsing
        self._mode = "hold"
        self._hold = progress
        self._hold_icon = icon

        target_w = 324.0
        target_h = 54.0
        self._position_top_center()
        if not self.isVisible():
            self._curr_w = COLLAPSED_W
            self._curr_h = COLLAPSED_H
            self._curr_alpha = 0.0
            self.show()
            self._animate_to(target_w, target_h, 1.0, duration_ms=240, collapsing=False)
        elif not already_hold:
            self._animate_to(target_w, target_h, 1.0, duration_ms=220, collapsing=False)
        else:
            self.update()

    def show_action_toast(
        self,
        text: str,
        icon: QIcon | None = None,
        duration_ms: int = 1250,
    ) -> None:
        self._mode = "toast"
        self._toast_text = text
        self._toast_icon = icon
        target_w = 340.0
        target_h = 52.0
        self._position_top_center()
        if not self.isVisible():
            self._curr_w = COLLAPSED_W
            self._curr_h = COLLAPSED_H
            self._curr_alpha = 0.0
            self.show()
        self._animate_to(target_w, target_h, 1.0, duration_ms=250, collapsing=False)
        self._toast_timer.start(duration_ms)

    def _clear_toast(self) -> None:
        if self._mode == "toast":
            self._collapse_and_hide()

    def hide_immediately(self) -> None:
        self._toast_timer.stop()
        self._morph_anim.stop()
        self._sel_anim.stop()
        self._collapsing = False
        self._mode = "none"
        self._curr_alpha = 0.0
        self.hide()

    def paintEvent(self, _event) -> None:
        if self._mode == "none" or self._curr_alpha <= 0.01:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(max(0.0, min(1.0, self._curr_alpha)))

        w = min(self._curr_w, CANVAS_WIDTH - 16.0)
        h = min(self._curr_h, CANVAS_HEIGHT - 16.0)
        x = (self.width() - w) / 2.0
        y = 8.0
        pill = QRectF(x, y, w, h)
        radius = min(h / 2.0, 28.0)

        # Layered soft shadow halo for floating Dynamic Island depth
        for pad, alpha in ((6.0, 22), (3.0, 44)):
            shadow_rect = pill.adjusted(-pad, pad * 0.5, pad, pad * 1.1)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(shadow_rect, radius + pad * 0.5, radius + pad * 0.5)

        # Obsidian Dynamic Island body with subtle top gloss gradient
        grad = QLinearGradient(pill.left(), pill.top(), pill.left(), pill.bottom())
        grad.setColorAt(0.0, QColor("#13161f"))
        grad.setColorAt(0.28, QColor("#08090d"))
        grad.setColorAt(1.0, QColor("#050608"))

        border_color = QColor(255, 255, 255, 36)
        if (
            self._mode == "switcher"
            and self._switcher_state is not None
            and self._switcher_state.hit_boundary
        ):
            border_color = QColor("#f59e0b")
        elif self._mode == "hold":
            border_color = QColor(52, 211, 153, 95)
        elif self._mode == "toast":
            border_color = QColor(56, 189, 248, 95)

        painter.setBrush(grad)
        painter.setPen(QPen(border_color, 1.3))
        painter.drawRoundedRect(pill, radius, radius)

        # Clip inner contents strictly inside the morphing pill
        clip_path = QPainterPath()
        clip_path.addRoundedRect(pill.adjusted(2, 2, -2, -2), max(4.0, radius - 2), max(4.0, radius - 2))
        painter.setClipPath(clip_path)

        content_alpha = max(0.0, min(1.0, (w - COLLAPSED_W) / max(1.0, self._target_w - COLLAPSED_W)))
        if self._collapsing:
            content_alpha *= 0.6
        if content_alpha <= 0.15:
            return

        painter.setOpacity(max(0.0, min(1.0, self._curr_alpha * content_alpha)))
        int_rect = pill.toRect()

        if self._mode == "switcher" and self._switcher_state is not None:
            self._paint_switcher(painter, int_rect)
        elif self._mode == "hold" and self._hold is not None:
            self._paint_hold(painter, int_rect)
        elif self._mode == "toast":
            self._paint_toast(painter, int_rect)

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

        item_w = 82
        total_w = len(slice_wins) * item_w
        x0 = rect.left() + (rect.width() - total_w) // 2
        top_y = rect.top() + 14

        # Smooth sliding glowing pill behind the selected app icon
        rel_sel = max(0.0, min(float(len(slice_wins) - 1), self._visual_sel_idx - start))
        hl_rect = QRectF(x0 + rel_sel * item_w + 5, top_y, item_w - 10, 62)
        painter.setBrush(QColor(56, 189, 248, 46))
        painter.setPen(QPen(QColor("#38bdf8"), 1.8))
        painter.drawRoundedRect(hl_rect, 16, 16)

        for idx, (win, icon) in enumerate(zip(slice_wins, slice_icons)):
            tile = QRect(x0 + idx * item_w + 5, top_y, item_w - 10, 62)
            if start + idx != sel:
                painter.setBrush(QColor(255, 255, 255, 10))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(tile, 16, 16)

            icon_rect = QRect(tile.center().x() - 17, tile.top() + 13, 34, 34)
            if not icon.isNull():
                icon.paint(painter, icon_rect)
            else:
                painter.setBrush(QColor("#1e293b"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(icon_rect, 9, 9)
                painter.setPen(QColor("#f8fafc"))
                painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
                painter.drawText(icon_rect, Qt.AlignmentFlag.AlignCenter, (win.title[:1] or "?").upper())

            if win.is_minimized:
                painter.setBrush(QColor("#f59e0b"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(tile.right() - 12, tile.top() + 7, 7, 7)

        active_win = wins[sel]
        suffix = "  •  Đang thu nhỏ" if active_win.is_minimized else ""
        title_rect = QRect(rect.left() + 18, rect.bottom() - 32, rect.width() - 36, 22)
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        elided = painter.fontMetrics().elidedText(
            active_win.title + suffix, Qt.TextElideMode.ElideRight, title_rect.width()
        )
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, elided)

    def _paint_hold(self, painter: QPainter, rect: QRect) -> None:
        assert self._hold is not None
        ring_rect = QRectF(rect.left() + 12, rect.top() + 9, 36, 36)
        painter.setPen(QPen(QColor(255, 255, 255, 30), 3.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring_rect)

        pen = QPen(QColor("#34d399"), 3.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        span_angle = -int(round(self._hold.progress * 360 * 16))
        painter.drawArc(ring_rect, 90 * 16, span_angle)

        if self._hold_icon is not None and not self._hold_icon.isNull():
            self._hold_icon.paint(
                painter, QRect(int(ring_rect.left() + 8), int(ring_rect.top() + 8), 20, 20)
            )
        else:
            painter.setPen(QColor("#34d399"))
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            symbol = "←" if self._hold.binding_id == "__switch_left__" else ("→" if self._hold.binding_id == "__switch_right__" else "✦")
            painter.drawText(ring_rect, Qt.AlignmentFlag.AlignCenter, symbol)

        pct_rect = QRect(rect.right() - 56, rect.top() + 14, 42, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(52, 211, 153, 32))
        painter.drawRoundedRect(pct_rect, 11, 11)
        painter.setPen(QColor("#6ee7b7"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(pct_rect, Qt.AlignmentFlag.AlignCenter, f"{int(self._hold.progress * 100)}%")

        text_rect = QRect(rect.left() + 58, rect.top() + 9, rect.width() - 122, 36)
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        elided_app = painter.fontMetrics().elidedText(
            self._hold.app_name, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, elided_app)
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 8))
        elided_sub = painter.fontMetrics().elidedText(
            f"Giữ: {self._hold.binding_name}", Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft, elided_sub)

    def _paint_toast(self, painter: QPainter, rect: QRect) -> None:
        left_x = rect.left() + 16
        if self._toast_icon is not None and not self._toast_icon.isNull():
            self._toast_icon.paint(painter, QRect(left_x, rect.center().y() - 12, 24, 24))
            left_x += 34
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#34d399"))
            painter.drawEllipse(left_x, rect.center().y() - 5, 10, 10)
            left_x += 20

        text_rect = QRect(left_x, rect.top(), rect.right() - left_x - 16, rect.height())
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        elided = painter.fontMetrics().elidedText(
            self._toast_text, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
