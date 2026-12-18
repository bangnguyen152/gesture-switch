import numpy as np

from gesture_switch.models import AppTarget, DetectedHand, HandFrame, HandMode, SwitchAction
from gesture_switch.ui.recorder_dialogs import PoseRecorderDialog, SwitchPoseRecorderDialog
from gesture_switch.ui.tray_app import SystemTrayController, parse_hotkey
from tests.conftest import make_open_palm


def test_pose_and_switch_recorders_pause_and_resume_live_triggers(qtbot):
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

    switch_events: list[bool] = []
    switch_dlg = SwitchPoseRecorderDialog(
        action=SwitchAction.SWITCH_LEFT,
        existing_bindings=[],
        extra_named_poses=[],
        on_live_trigger_pause=switch_events.append,
    )
    qtbot.addWidget(switch_dlg)
    switch_dlg.show()
    assert switch_events == [False]
    switch_dlg.reject()
    assert switch_events == [False, True]


def test_switch_pose_recorder_filters_frames_by_selected_hand_mode(qtbot):
    dlg = SwitchPoseRecorderDialog(
        action=SwitchAction.SWITCH_RIGHT,
        existing_bindings=[],
        extra_named_poses=[],
        on_live_trigger_pause=lambda _e: None,
    )
    qtbot.addWidget(dlg)
    idx = dlg._hand_mode_combo.findData(HandMode.RIGHT.value)
    dlg._hand_mode_combo.setCurrentIndex(idx)
    dlg._phase = "capturing"
    blank = np.zeros((60, 80, 3), dtype=np.uint8)

    # LEFT hand ignored when RIGHT mode selected
    dlg.on_camera_frame(blank, HandFrame(10, [DetectedHand("Left", make_open_palm())]))
    assert len(dlg._captured_frames) == 0

    # RIGHT hand captured
    dlg.on_camera_frame(blank, HandFrame(40, [DetectedHand("Right", make_open_palm())]))
    assert len(dlg._captured_frames) == 1


def test_parse_hotkey_requires_modifier_and_tray_retains_menu(qtbot):
    assert parse_hotkey("G") is None
    assert parse_hotkey("Ctrl+Alt+G") is not None

    tray = SystemTrayController(
        on_open_settings=lambda: None,
        on_toggle_pause=lambda: None,
        on_toggle_autostart=lambda _b: None,
        on_quit=lambda: None,
    )
    assert hasattr(tray, "_menu") and tray._menu is not None
