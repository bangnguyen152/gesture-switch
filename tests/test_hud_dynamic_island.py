from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon

from gesture_switch.models import HoldProgress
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


def test_dynamic_island_docks_at_top_center_and_morphs_smoothly(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)

    hud.show_hold_progress(HoldProgress("b1", "Peace", "Chrome", r"C:\chrome.exe", 0.5), icon=QIcon())
    assert hud.isVisible() is True
    assert hud.y() <= 40
    assert hud.target_pill_size[0] >= 280 and hud.target_pill_size[1] <= 64

    wins = [
        WindowInfo(1, "Chrome", r"C:\chrome.exe", "chrome.exe", False),
        WindowInfo(2, "VS Code", r"C:\Code.exe", "Code.exe", True),
        WindowInfo(3, "Zalo", r"C:\Zalo.exe", "Zalo.exe", False),
    ]
    hud.show_switcher(
        SwitcherViewState(active=True, windows=wins, selected_index=1),
        icon_provider=lambda _exe: QIcon(),
    )
    assert hud.isVisible() is True
    assert hud.target_pill_size[1] >= 100

    hud.show_switcher(SwitcherViewState(active=False), icon_provider=lambda _exe: QIcon())
    qtbot.waitUntil(lambda: not hud.isVisible(), timeout=1500)


def test_dynamic_island_toast_morphs_and_auto_collapses(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)
    hud.show_action_toast("Đã chuyển sang Chrome", icon=QIcon(), duration_ms=120)
    assert hud.isVisible() is True
    qtbot.waitUntil(lambda: not hud.isVisible(), timeout=1500)
