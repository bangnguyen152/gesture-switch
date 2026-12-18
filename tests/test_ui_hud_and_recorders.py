from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon

from gesture_switch.models import AppTarget, HoldProgress, SwitchAction
from gesture_switch.ui.hud_overlay import HudOverlay
from gesture_switch.ui.recorder_dialogs import MotionRecorderDialog, PoseRecorderDialog
from gesture_switch.windows.switcher_session import SwitcherViewState
from gesture_switch.windows.window_manager import WindowInfo


def test_hud_overlay_flags_prevent_focus_stealing_and_mouse_blocking(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)
    flags = hud.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.WindowTransparentForInput)
    assert bool(flags & Qt.WindowType.WindowDoesNotAcceptFocus)
    assert hud.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)


def test_hud_overlay_shows_and_hides_switcher_and_hold_progress(qtbot):
    hud = HudOverlay()
    qtbot.addWidget(hud)

    wins = [
        WindowInfo(1, "Chrome", r"C:\chrome.exe", "chrome.exe", False),
        WindowInfo(2, "VS Code", r"C:\Code.exe", "Code.exe", True),
    ]
    hud.show_switcher(
        SwitcherViewState(active=True, windows=wins, selected_index=1, hit_boundary=False),
        icon_provider=lambda _exe: QIcon(),
    )
    assert hud.isVisible() is True

    hud.show_switcher(SwitcherViewState(active=False), icon_provider=lambda _exe: QIcon())
    assert hud.isVisible() is False

    hud.show_hold_progress(
        HoldProgress("b1", "Peace", "Chrome", r"C:\chrome.exe", 0.6),
        icon=QIcon(),
    )
    assert hud.isVisible() is True

    hud.show_hold_progress(None)
    assert hud.isVisible() is False


def test_pose_and_motion_recorders_pause_and_resume_live_triggers(qtbot):
    events: list[bool] = []
    pose_dlg = PoseRecorderDialog(
        running_apps=[AppTarget("Chrome", r"C:\chrome.exe", "chrome.exe")],
        start_menu_apps=[],
        existing_bindings=[],
        on_live_trigger_pause=events.append,
    )
    qtbot.addWidget(pose_dlg)
    pose_dlg.show()
    assert events == [False]
    pose_dlg.reject()
    assert events == [False, True]

    motion_events: list[bool] = []
    motion_dlg = MotionRecorderDialog(
        action=SwitchAction.SWITCH_LEFT,
        opposite_template=None,
        on_live_trigger_pause=motion_events.append,
    )
    qtbot.addWidget(motion_dlg)
    motion_dlg.show()
    assert motion_events == [False]
    motion_dlg.reject()
    assert motion_events == [False, True]
