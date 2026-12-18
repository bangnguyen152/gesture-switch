"""Native-refresh-rate Dynamic Island HUD overlay with spring physics and 4 visual effect themes."""

from __future__ import annotations

from collections.abc import Callable
import math
import time

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QWidget

from gesture_switch.models import HoldProgress, HudEffectStyle
from gesture_switch.ui.hud_effects import (
    ParticleSystem,
    SpringValue,
    clamp_refresh_rate_hz,
    timer_interval_ms_for_hz,
)
from gesture_switch.windows.switcher_session import SwitcherViewState
from gesture_switch.windows.window_manager import WindowInfo

CANVAS_WIDTH = 790
CANVAS_HEIGHT = 176
COLLAPSED_W = 122.0
COLLAPSED_H = 30.0


class HudOverlay(QWidget):
    def __init__(
        self,
        effect_style: HudEffectStyle = HudEffectStyle.APPLE_GLOW,
        parent=None,
    ) -> None:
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

        self._style: HudEffectStyle = effect_style
        self._mode: str = "none"  # "switcher" | "hold" | "toast" | "none"
        self._collapsing: bool = False
        self._switcher_state: SwitcherViewState | None = None
        self._switcher_icons: list[QIcon] = []
        self._hold: HoldProgress | None = None
        self._hold_icon: QIcon | None = None
        self._toast_text: str = ""
        self._toast_icon: QIcon | None = None

        # Spring-driven Dynamic Island state (frame-rate independent)
        self._w_spring = SpringValue(COLLAPSED_W, stiffness=340.0, damping=23.0)
        self._h_spring = SpringValue(COLLAPSED_H, stiffness=340.0, damping=23.0)
        self._y_spring = SpringValue(-10.0, stiffness=320.0, damping=24.0)
        self._alpha_spring = SpringValue(0.0, stiffness=300.0, damping=28.0)
        self._sel_spring = SpringValue(0.0, stiffness=380.0, damping=28.0)
        self._shake_spring = SpringValue(0.0, stiffness=560.0, damping=18.0)
        self._icon_pop_spring = SpringValue(1.0, stiffness=420.0, damping=20.0)
        self._title_slide_spring = SpringValue(0.0, stiffness=360.0, damping=27.0)
        self._ring_spring = SpringValue(0.0, stiffness=280.0, damping=26.0)

        # Continuous shader / glow / directional sweep state
        self._fx = ParticleSystem()
        self._phase: float = 0.0
        self._sweep_t: float = 1.0  # 0..1 active directional light sweep across island
        self._sweep_dir: int = 1
        self._last_tick_t: float = time.perf_counter()

        # Native monitor refresh rate timer (60..240 Hz, runs ONLY while visible/animating)
        self._refresh_hz: float = 60.0
        self._frame_timer = QTimer(self)
        self._frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._frame_timer.timeout.connect(self._on_frame_tick)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)

        self._preview_timers: list[QTimer] = []
        self._connected_screen = None

        self._sync_screen_refresh_rate()
        app = QApplication.instance()
        if app is not None and hasattr(app, "primaryScreenChanged"):
            app.primaryScreenChanged.connect(self._on_screen_changed)
        self._position_top_center()

    @property
    def refresh_rate_hz(self) -> float:
        return self._refresh_hz

    @property
    def effect_style(self) -> HudEffectStyle:
        return self._style

    @property
    def target_pill_size(self) -> tuple[float, float]:
        return (self._w_spring.target, self._h_spring.target)

    def set_effect_style(self, style: HudEffectStyle) -> None:
        self._style = style
        if self.isVisible():
            self.update()

    def _on_screen_changed(self, _screen=None) -> None:
        self._sync_screen_refresh_rate()
        self._position_top_center()

    def _sync_screen_refresh_rate(self) -> None:
        screen = QApplication.primaryScreen()
        raw_hz = float(screen.refreshRate()) if screen is not None else 60.0
        self._refresh_hz = clamp_refresh_rate_hz(raw_hz)
        interval = timer_interval_ms_for_hz(self._refresh_hz)
        self._frame_timer.setInterval(interval)
        if screen is not self._connected_screen:
            if self._connected_screen is not None:
                try:
                    self._connected_screen.refreshRateChanged.disconnect(self._on_screen_changed)
                except (RuntimeError, TypeError):
                    pass
            self._connected_screen = screen
            if screen is not None:
                screen.refreshRateChanged.connect(self._on_screen_changed)

    def _position_top_center(self) -> None:
        self.resize(CANVAS_WIDTH, CANVAS_HEIGHT)
        screen = QApplication.primaryScreen()
        if screen is None:
            self.move(100, 10)
            return
        geo = screen.availableGeometry()
        x = geo.left() + (geo.width() - CANVAS_WIDTH) // 2
        y = geo.top() + 8
        self.move(x, y)

    def _spring_tuning(self, collapsing: bool = False) -> tuple[float, float]:
        if collapsing:
            return (420.0, 34.0)
        if self._style == HudEffectStyle.MINIMAL_GLASS:
            return (360.0, 32.0)  # restrained, crisp, minimal bounce
        if self._style == HudEffectStyle.CYBER_PULSE:
            return (410.0, 22.0)  # snappy energetic pop
        return (340.0, 22.0)      # classic elastic Apple Dynamic Island

    def _ensure_animating(self) -> None:
        if not self._frame_timer.isActive():
            self._last_tick_t = time.perf_counter()
            self._frame_timer.start()

    def _stop_preview_sequence(self) -> None:
        for t in self._preview_timers:
            t.stop()
            t.deleteLater()
        self._preview_timers.clear()

    def _morph_to(self, target_w: float, target_h: float, collapsing: bool = False) -> None:
        self._collapsing = collapsing
        stiff, damp = self._spring_tuning(collapsing)
        self._w_spring.set_target(target_w, stiff, damp)
        self._h_spring.set_target(target_h, stiff, damp)
        self._y_spring.set_target(-10.0 if collapsing else 10.0, stiff, damp + 4.0)
        self._alpha_spring.set_target(0.0 if collapsing else 1.0, 320.0, 30.0)
        self._ensure_animating()

    def _collapse_and_hide(self) -> None:
        if not self.isVisible() or self._collapsing:
            return
        self._morph_to(COLLAPSED_W, COLLAPSED_H, collapsing=True)

    def _trigger_sweep(self, direction: int) -> None:
        if self._style == HudEffectStyle.MINIMAL_GLASS:
            return
        self._sweep_t = 0.0
        self._sweep_dir = -1 if direction < 0 else 1

    def _active_tile_center(self) -> tuple[float, float]:
        if self._switcher_state is None or not self._switcher_state.windows:
            return (self.width() * 0.5, 58.0)
        wins = self._switcher_state.windows
        sel = self._switcher_state.selected_index
        max_items = 8
        start = max(0, min(sel - max_items // 2, len(wins) - max_items)) if len(wins) > max_items else 0
        count = min(len(wins), max_items)
        item_w = 82.0
        x0 = (self.width() - count * item_w) * 0.5
        cx = x0 + (sel - start + 0.5) * item_w
        cy = max(10.0, self._y_spring.value) + 46.0
        return (cx, cy)

    def show_switcher(
        self,
        state: SwitcherViewState,
        icon_provider: Callable[[str], QIcon],
        direction: int = 1,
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
        target_w = float(min(CANVAS_WIDTH - 36, max(350, visible_count * 82 + 48)))
        target_h = 122.0

        self._position_top_center()
        if not self.isVisible():
            self._w_spring.snap(COLLAPSED_W)
            self._h_spring.snap(COLLAPSED_H)
            self._y_spring.snap(-12.0)
            self._alpha_spring.snap(0.0)
            self._sel_spring.snap(float(state.selected_index))
            self._fx.clear()
            self.show()
        elif not was_switcher:
            self._sel_spring.snap(float(state.selected_index))
        else:
            self._sel_spring.set_target(float(state.selected_index))

        self._morph_to(target_w, target_h, collapsing=False)

        # Elastic micro-effects on switch
        self._icon_pop_spring.snap(1.0)
        self._icon_pop_spring.impulse(2.8)
        self._title_slide_spring.snap(26.0 * (1 if direction >= 0 else -1))
        self._title_slide_spring.set_target(0.0)
        self._trigger_sweep(direction)

        if state.hit_boundary:
            self._shake_spring.impulse(460.0 * (1 if direction >= 0 else -1))

        cx, cy = self._active_tile_center()
        if self._style == HudEffectStyle.AURORA_WAVE:
            self._fx.emit_ripple(cx, cy, max_radius=46.0, color_hex="#34d399", duration=0.42)
            self._fx.emit_burst(cx, cy, count=10, color_hex="#38bdf8", secondary_hex="#c084fc", speed=110.0)
        elif self._style == HudEffectStyle.CYBER_PULSE:
            self._fx.emit_ripple(cx, cy, max_radius=52.0, color_hex="#38bdf8", duration=0.36)
            self._fx.emit_ripple(cx, cy, max_radius=36.0, color_hex="#e879f9", duration=0.28)
        elif self._style == HudEffectStyle.APPLE_GLOW:
            self._fx.emit_ripple(cx, cy, max_radius=42.0, color_hex="#38bdf8", duration=0.38)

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
        was_hold = self._mode == "hold" and self.isVisible() and not self._collapsing
        self._mode = "hold"
        self._hold = progress
        self._hold_icon = icon

        target_w = 332.0
        target_h = 56.0
        self._position_top_center()
        if not self.isVisible():
            self._w_spring.snap(COLLAPSED_W)
            self._h_spring.snap(COLLAPSED_H)
            self._y_spring.snap(-10.0)
            self._alpha_spring.snap(0.0)
            self._ring_spring.snap(0.0)
            self._fx.clear()
            self.show()
        elif not was_hold:
            self._ring_spring.snap(progress.progress)

        self._ring_spring.set_target(progress.progress)
        self._morph_to(target_w, target_h, collapsing=False)

    def show_action_toast(
        self,
        text: str,
        icon: QIcon | None = None,
        duration_ms: int = 1250,
    ) -> None:
        self._mode = "toast"
        self._toast_text = text
        self._toast_icon = icon
        target_w = 348.0
        target_h = 54.0
        self._position_top_center()
        if not self.isVisible():
            self._w_spring.snap(COLLAPSED_W)
            self._h_spring.snap(COLLAPSED_H)
            self._y_spring.snap(-10.0)
            self._alpha_spring.snap(0.0)
            self._fx.clear()
            self.show()

        self._morph_to(target_w, target_h, collapsing=False)
        self._icon_pop_spring.snap(1.0)
        self._icon_pop_spring.impulse(3.2)
        self._trigger_sweep(1)

        cx = self.width() * 0.5 - target_w * 0.5 + 30.0
        cy = 10.0 + target_h * 0.5
        if self._style == HudEffectStyle.AURORA_WAVE:
            self._fx.emit_ripple(cx, cy, max_radius=44.0, color_hex="#34d399", duration=0.45)
            self._fx.emit_burst(cx, cy, count=14, color_hex="#34d399", secondary_hex="#a855f7", speed=125.0)
        elif self._style == HudEffectStyle.CYBER_PULSE:
            self._fx.emit_ripple(cx, cy, max_radius=46.0, color_hex="#38bdf8", duration=0.38)
            self._fx.emit_burst(cx, cy, count=10, color_hex="#38bdf8", secondary_hex="#f472b6", speed=120.0)
        elif self._style == HudEffectStyle.APPLE_GLOW:
            self._fx.emit_ripple(cx, cy, max_radius=38.0, color_hex="#34d399", duration=0.40)
            self._fx.emit_burst(cx, cy, count=8, color_hex="#34d399", secondary_hex="#38bdf8", speed=90.0)

        self._toast_timer.start(duration_ms)

    def show_effect_preview(self) -> None:
        """Run a live Dynamic Island showcase (Hold -> Switcher steps -> Confirm Toast)."""
        self._stop_preview_sequence()
        sample_wins = [
            WindowInfo(1, "Google Chrome", "", "chrome.exe", False),
            WindowInfo(2, "VS Code", "", "Code.exe", False),
            WindowInfo(3, "Zalo", "", "Zalo.exe", True),
            WindowInfo(4, "Spotify", "", "Spotify.exe", False),
        ]

        def _schedule(delay_ms: int, fn: Callable[[], None]) -> None:
            t = QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(fn)
            t.start(delay_ms)
            self._preview_timers.append(t)

        # Stage 1: Hold progress fill
        self.show_hold_progress(HoldProgress("__switch_right__", "Chữ V", "Sang app bên phải", "", 0.35))
        _schedule(220, lambda: self.show_hold_progress(HoldProgress("__switch_right__", "Chữ V", "Sang app bên phải", "", 0.92)))
        # Stage 2: Morph into Switcher Island & glide across windows
        _schedule(
            480,
            lambda: self.show_switcher(
                SwitcherViewState(active=True, windows=sample_wins, selected_index=1),
                lambda _e: QIcon(),
                direction=1,
            ),
        )
        _schedule(
            980,
            lambda: self.show_switcher(
                SwitcherViewState(active=True, windows=sample_wins, selected_index=2),
                lambda _e: QIcon(),
                direction=1,
            ),
        )
        _schedule(
            1480,
            lambda: self.show_switcher(
                SwitcherViewState(active=True, windows=sample_wins, selected_index=0, hit_boundary=True),
                lambda _e: QIcon(),
                direction=-1,
            ),
        )
        # Stage 3: Morph into Confirmation Toast & auto-collapse
        _schedule(
            2050,
            lambda: self.show_action_toast(
                f"Đã chuyển sang Chrome ({int(round(self._refresh_hz))}Hz)",
                duration_ms=1100,
            ),
        )

    def _clear_toast(self) -> None:
        if self._mode == "toast":
            self._collapse_and_hide()

    def hide_immediately(self) -> None:
        self._stop_preview_sequence()
        self._toast_timer.stop()
        self._frame_timer.stop()
        self._collapsing = False
        self._mode = "none"
        self._alpha_spring.snap(0.0)
        self._fx.clear()
        self.hide()

    def _on_frame_tick(self) -> None:
        now = time.perf_counter()
        dt = max(0.001, min(now - self._last_tick_t, 0.05))
        self._last_tick_t = now

        self._phase = (self._phase + dt * 2.2) % (2.0 * math.pi)
        if self._sweep_t < 1.0:
            self._sweep_t = min(1.0, self._sweep_t + dt * 2.4)

        self._w_spring.step(dt)
        self._h_spring.step(dt)
        self._y_spring.step(dt)
        self._alpha_spring.step(dt)
        self._sel_spring.step(dt)
        self._shake_spring.step(dt)
        self._icon_pop_spring.step(dt)
        self._title_slide_spring.step(dt)
        self._ring_spring.step(dt)
        self._fx.step(dt)

        if self._collapsing and self._alpha_spring.value <= 0.02 and self._w_spring.is_settled(2.5, 4.0):
            self._collapsing = False
            self._mode = "none"
            self._switcher_state = None
            self._switcher_icons = []
            self._hold = None
            self._hold_icon = None
            self._fx.clear()
            self._frame_timer.stop()
            self.hide()
            return

        self.update()

    def _draw_rim_border(self, painter: QPainter, pill: QRectF, radius: float) -> None:
        angle_deg = math.degrees(self._phase)
        if (
            self._mode == "switcher"
            and self._switcher_state is not None
            and self._switcher_state.hit_boundary
        ):
            painter.setPen(QPen(QColor("#f59e0b"), 1.8))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pill, radius, radius)
            return

        if self._style == HudEffectStyle.MINIMAL_GLASS:
            painter.setPen(QPen(QColor(255, 255, 255, 46), 1.1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pill, radius, radius)
            return

        conic = QConicalGradient(pill.center(), -angle_deg * 1.4)
        if self._style == HudEffectStyle.AURORA_WAVE:
            conic.setColorAt(0.0, QColor(52, 211, 153, 210))
            conic.setColorAt(0.30, QColor(56, 189, 248, 220))
            conic.setColorAt(0.62, QColor(168, 85, 247, 215))
            conic.setColorAt(0.85, QColor(244, 114, 182, 190))
            conic.setColorAt(1.0, QColor(52, 211, 153, 210))
            width = 1.9
        elif self._style == HudEffectStyle.CYBER_PULSE:
            conic.setColorAt(0.0, QColor(56, 189, 248, 230))
            conic.setColorAt(0.25, QColor(14, 165, 233, 60))
            conic.setColorAt(0.50, QColor(232, 121, 249, 230))
            conic.setColorAt(0.75, QColor(14, 165, 233, 60))
            conic.setColorAt(1.0, QColor(56, 189, 248, 230))
            width = 1.8
        else:  # APPLE_GLOW
            conic.setColorAt(0.0, QColor(56, 189, 248, 145))
            conic.setColorAt(0.25, QColor(255, 255, 255, 42))
            conic.setColorAt(0.50, QColor(129, 140, 248, 135))
            conic.setColorAt(0.75, QColor(52, 211, 153, 120))
            conic.setColorAt(1.0, QColor(56, 189, 248, 145))
            width = 1.45

        painter.setPen(QPen(conic, width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(pill, radius, radius)

    def paintEvent(self, _event) -> None:
        alpha = max(0.0, min(1.0, self._alpha_spring.value))
        if self._mode == "none" or alpha <= 0.01:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(alpha)

        w = max(86.0, min(self._w_spring.value, CANVAS_WIDTH - 24.0))
        h = max(24.0, min(self._h_spring.value, CANVAS_HEIGHT - 24.0))
        x = (self.width() - w) * 0.5 + self._shake_spring.value
        y = max(2.0, self._y_spring.value)
        pill = QRectF(x, y, w, h)
        radius = min(h * 0.5, 28.0)

        # Ambient colored outer glow (Aurora / Cyber / subtle Apple)
        if self._style == HudEffectStyle.AURORA_WAVE:
            glow_c = QColor(56, 189, 248, 38) if self._mode == "switcher" else QColor(52, 211, 153, 42)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow_c)
            painter.drawRoundedRect(pill.adjusted(-7, -2, 7, 8), radius + 6, radius + 6)
        elif self._style == HudEffectStyle.CYBER_PULSE:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(56, 189, 248, 44))
            painter.drawRoundedRect(pill.adjusted(-6, -2, 6, 7), radius + 5, radius + 5)

        # Multi-layer soft elevation shadow
        for pad, sa in ((8.0, 18), (4.0, 38), (1.5, 62)):
            shadow = pill.adjusted(-pad, pad * 0.45, pad, pad * 1.15)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, sa))
            painter.drawRoundedRect(shadow, radius + pad * 0.4, radius + pad * 0.4)

        # Obsidian capsule base with top glass specular highlight
        body_grad = QLinearGradient(pill.left(), pill.top(), pill.left(), pill.bottom())
        if self._style == HudEffectStyle.MINIMAL_GLASS:
            body_grad.setColorAt(0.0, QColor("#181b24"))
            body_grad.setColorAt(1.0, QColor("#0c0e14"))
        else:
            body_grad.setColorAt(0.0, QColor("#151924"))
            body_grad.setColorAt(0.22, QColor("#08090e"))
            body_grad.setColorAt(1.0, QColor("#040508"))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(body_grad)
        painter.drawRoundedRect(pill, radius, radius)

        # Clip everything inside the morphing pill cleanly
        clip_path = QPainterPath()
        clip_path.addRoundedRect(pill.adjusted(1.5, 1.5, -1.5, -1.5), max(4.0, radius - 1.5), max(4.0, radius - 1.5))
        painter.save()
        painter.setClipPath(clip_path)

        # Internal ambient aurora wash
        if self._style == HudEffectStyle.AURORA_WAVE:
            wash_x = pill.center().x() + math.cos(self._phase) * (w * 0.25)
            wash = QRadialGradient(QPointF(wash_x, pill.top()), w * 0.55)
            wash.setColorAt(0.0, QColor(168, 85, 247, 45))
            wash.setColorAt(0.5, QColor(56, 189, 248, 22))
            wash.setColorAt(1.0, QColor(0, 0, 0, 0))
            painter.fillRect(pill, wash)

        # Directional light sweep streak across the island on switch/confirm
        if self._sweep_t < 1.0:
            s_t = self._sweep_t
            prog = s_t if self._sweep_dir > 0 else (1.0 - s_t)
            sx = pill.left() - 90.0 + (w + 180.0) * prog
            sweep_grad = QLinearGradient(sx - 70.0, pill.top(), sx + 70.0, pill.bottom())
            sweep_alpha = int((1.0 - s_t) * (72 if self._style == HudEffectStyle.CYBER_PULSE else 42))
            col = QColor(56, 189, 248, sweep_alpha) if self._style != HudEffectStyle.AURORA_WAVE else QColor(192, 132, 252, sweep_alpha)
            sweep_grad.setColorAt(0.0, QColor(0, 0, 0, 0))
            sweep_grad.setColorAt(0.5, col)
            sweep_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
            painter.fillRect(pill, sweep_grad)

        # Shockwave ripples & burst particles
        for r in self._fx.ripples:
            t = r.life / r.max_life
            ra = int((1.0 - t) * 165)
            c = QColor(r.color_hex)
            c.setAlpha(ra)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(c, max(1.0, 2.4 * (1.0 - t))))
            painter.drawEllipse(QPointF(r.x, r.y), r.radius, r.radius)

        for p in self._fx.particles:
            t = p.life / p.max_life
            pa = int((1.0 - t) * 230)
            c = QColor(p.color_hex)
            c.setAlpha(pa)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(c)
            rr = max(0.8, p.radius * (1.0 - 0.55 * t))
            painter.drawEllipse(QPointF(p.x, p.y), rr, rr)

        # Content fade tied smoothly to capsule expansion
        content_alpha = max(
            0.0,
            min(1.0, (w - COLLAPSED_W) / max(1.0, self._w_spring.target - COLLAPSED_W)),
        )
        if self._collapsing:
            content_alpha *= 0.55

        if content_alpha > 0.14:
            painter.setOpacity(max(0.0, min(1.0, alpha * content_alpha)))
            int_rect = pill.toRect()
            if self._mode == "switcher" and self._switcher_state is not None:
                self._paint_switcher(painter, int_rect)
            elif self._mode == "hold" and self._hold is not None:
                self._paint_hold(painter, int_rect)
            elif self._mode == "toast":
                self._paint_toast(painter, int_rect)

        painter.restore()

        # Crisp animated specular/conic border on top
        painter.setOpacity(alpha)
        self._draw_rim_border(painter, pill, radius)

    def _paint_ambient_bars(self, painter: QPainter, x: int, cy: int, color: QColor) -> None:
        if self._style == HudEffectStyle.MINIMAL_GLASS:
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for i in range(3):
            amp = 0.45 + 0.55 * abs(math.sin(self._phase * 2.2 + i * 1.1))
            bh = int(round(5 + amp * 9))
            painter.drawRoundedRect(x + i * 5, cy - bh // 2, 3, bh, 1.5, 1.5)

    def _paint_switcher(self, painter: QPainter, rect: QRect) -> None:
        assert self._switcher_state is not None
        wins = self._switcher_state.windows
        sel = self._switcher_state.selected_index
        max_items = 8
        start = max(0, min(sel - max_items // 2, len(wins) - max_items)) if len(wins) > max_items else 0
        slice_wins = wins[start : start + max_items]
        slice_icons = self._switcher_icons[start : start + max_items]

        item_w = 82
        total_w = len(slice_wins) * item_w
        x0 = rect.left() + (rect.width() - total_w) // 2
        top_y = rect.top() + 14

        # Smooth spring-gliding glowing highlight behind selected icon
        rel_sel = max(0.0, min(float(len(slice_wins) - 1), self._sel_spring.value - start))
        hl_rect = QRectF(x0 + rel_sel * item_w + 5, top_y, item_w - 10, 64)
        hl_fill = (
            QColor(255, 255, 255, 24)
            if self._style == HudEffectStyle.MINIMAL_GLASS
            else QColor(56, 189, 248, 48)
        )
        hl_edge = (
            QColor(255, 255, 255, 150)
            if self._style == HudEffectStyle.MINIMAL_GLASS
            else (QColor("#c084fc") if self._style == HudEffectStyle.AURORA_WAVE else QColor("#38bdf8"))
        )
        painter.setBrush(hl_fill)
        painter.setPen(QPen(hl_edge, 1.8))
        painter.drawRoundedRect(hl_rect, 17, 17)

        pop = max(0.92, min(1.24, self._icon_pop_spring.value))
        for idx, (win, icon) in enumerate(zip(slice_wins, slice_icons)):
            tile = QRect(x0 + idx * item_w + 5, top_y, item_w - 10, 64)
            is_sel = (start + idx) == sel
            if not is_sel:
                painter.setBrush(QColor(255, 255, 255, 9))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(tile, 16, 16)

            sz = int(round(34 * (pop if is_sel else 1.0)))
            icon_rect = QRect(tile.center().x() - sz // 2, tile.center().y() - sz // 2, sz, sz)
            if not icon.isNull():
                icon.paint(painter, icon_rect)
            else:
                painter.setBrush(QColor("#1e293b"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(icon_rect, 10, 10)
                painter.setPen(QColor("#f8fafc"))
                painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
                painter.drawText(icon_rect, Qt.AlignmentFlag.AlignCenter, (win.title[:1] or "?").upper())

            if win.is_minimized:
                painter.setBrush(QColor("#f59e0b"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(tile.right() - 12, tile.top() + 7, 7, 7)

        active_win = wins[sel]
        suffix = "  •  Đang thu nhỏ" if active_win.is_minimized else ""
        slide_dx = int(round(self._title_slide_spring.value))
        title_rect = QRect(rect.left() + 18 + slide_dx, rect.bottom() - 32, rect.width() - 36, 22)
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        elided = painter.fontMetrics().elidedText(
            active_win.title + suffix, Qt.TextElideMode.ElideRight, max(60, rect.width() - 48)
        )
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, elided)

    def _paint_hold(self, painter: QPainter, rect: QRect) -> None:
        assert self._hold is not None
        smooth_p = max(0.0, min(1.0, self._ring_spring.value))
        ring_rect = QRectF(rect.left() + 12, rect.top() + 10, 36, 36)
        painter.setPen(QPen(QColor(255, 255, 255, 28), 3.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring_rect)

        accent = (
            QColor("#e2e8f0")
            if self._style == HudEffectStyle.MINIMAL_GLASS
            else (QColor("#38bdf8") if self._style == HudEffectStyle.CYBER_PULSE else QColor("#34d399"))
        )
        pen = QPen(accent, 3.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(ring_rect, 90 * 16, -int(round(smooth_p * 360 * 16)))

        if self._hold_icon is not None and not self._hold_icon.isNull():
            self._hold_icon.paint(
                painter, QRect(int(ring_rect.left() + 8), int(ring_rect.top() + 8), 20, 20)
            )
        else:
            painter.setPen(accent)
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            symbol = (
                "←"
                if self._hold.binding_id == "__switch_left__"
                else ("→" if self._hold.binding_id == "__switch_right__" else "✦")
            )
            painter.drawText(ring_rect, Qt.AlignmentFlag.AlignCenter, symbol)

        # Living wave bars + % pill on right
        self._paint_ambient_bars(painter, rect.right() - 78, rect.center().y(), accent)
        pct_rect = QRect(rect.right() - 56, rect.top() + 15, 42, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        badge_bg = QColor(accent)
        badge_bg.setAlpha(34)
        painter.setBrush(badge_bg)
        painter.drawRoundedRect(pct_rect, 11, 11)
        painter.setPen(accent)
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(pct_rect, Qt.AlignmentFlag.AlignCenter, f"{int(round(smooth_p * 100))}%")

        text_rect = QRect(rect.left() + 58, rect.top() + 10, rect.width() - 144, 36)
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
        pop = max(0.92, min(1.24, self._icon_pop_spring.value))
        left_x = rect.left() + 16
        if self._toast_icon is not None and not self._toast_icon.isNull():
            sz = int(round(24 * pop))
            self._toast_icon.paint(
                painter, QRect(left_x + (24 - sz) // 2, rect.center().y() - sz // 2, sz, sz)
            )
            left_x += 34
        else:
            r = 5.5 * pop
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#34d399"))
            painter.drawEllipse(QPointF(left_x + 6, rect.center().y()), r, r)
            left_x += 20

        self._paint_ambient_bars(painter, rect.right() - 32, rect.center().y(), QColor("#38bdf8"))
        text_rect = QRect(left_x, rect.top(), rect.right() - left_x - 42, rect.height())
        painter.setPen(QColor("#f8fafc"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        elided = painter.fontMetrics().elidedText(
            self._toast_text, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
