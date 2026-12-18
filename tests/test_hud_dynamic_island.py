from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon

from gesture_switch.models import HoldProgress, HudEffectStyle
from gesture_switch.ui.hud_overlay import HudOverlay
from gesture_switch.windows.switcher_session import SwitcherViewState
from gesture_switch.windows.window_manager import WindowInfo


def test_dynamic_island_preserves_non_focus_and_click_through_flags(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)
    flags = hud.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.WindowTransparentForInput)
    assert bool(flags & Qt.WindowType.WindowDoesNotAcceptFocus)
    assert hud.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert hud.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)


def test_dynamic_island_uses_precise_refresh_rate_timer_and_stops_when_hidden(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)
    assert hud.refresh_rate_hz >= 60.0
    assert hud._frame_timer.timerType() == Qt.TimerType.PreciseTimer
    assert hud._frame_timer.isActive() is False

    hud.show_hold_progress(HoldProgress("b1", "Peace", "Chrome", r"C:\chrome.exe", 0.5), icon=QIcon())
    assert hud.isVisible() is True
    assert hud._frame_timer.isActive() is True
    assert hud.y() <= 40

    hud.show_hold_progress(None)
    qtbot.waitUntil(lambda: not hud.isVisible(), timeout=2000)
    assert hud._frame_timer.isActive() is False


def test_dynamic_island_supports_all_effect_styles_direction_and_boundary_shake(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)
    wins = [
        WindowInfo(1, "Chrome", r"C:\chrome.exe", "chrome.exe", False),
        WindowInfo(2, "VS Code", r"C:\Code.exe", "Code.exe", True),
        WindowInfo(3, "Zalo", r"C:\Zalo.exe", "Zalo.exe", False),
    ]
    for style in HudEffectStyle:
        hud.set_effect_style(style)
        assert hud.effect_style == style
        hud.show_switcher(
            SwitcherViewState(active=True, windows=wins, selected_index=1, hit_boundary=True),
            icon_provider=lambda _exe: QIcon(),
            direction=-1,
        )
        assert hud.isVisible() is True
        assert abs(hud._shake_spring.velocity) > 50.0
        hud.repaint()
    hud.hide_immediately()
    assert hud.isVisible() is False


def test_dynamic_island_toast_and_effect_preview_showcase(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)
    hud.show_action_toast("Đã chuyển sang Chrome", icon=QIcon(), duration_ms=120)
    assert hud.isVisible() is True
    qtbot.waitUntil(lambda: not hud.isVisible(), timeout=2000)

    hud.show_effect_preview()
    assert hud.isVisible() is True
    hud.hide_immediately()
    assert hud.isVisible() is False
