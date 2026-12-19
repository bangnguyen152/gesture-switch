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


def test_pose_and_switch_dialogs_save_1_click_preset_without_recording(qtbot):
    from gesture_switch.models import PresetGesture

    pose_dlg = PoseRecorderDialog(
        running_apps=[AppTarget("Chrome", r"C:\chrome.exe", "chrome.exe")],
        start_menu_apps=[],
        existing_bindings=[],
        on_live_trigger_pause=lambda _e: None,
    )
    qtbot.addWidget(pose_dlg)
    pose_dlg._set_target(AppTarget("Chrome", r"C:\chrome.exe", "chrome.exe"))
    pose_dlg._preset_grid.select_preset(PresetGesture.ROCK_ON)
    assert pose_dlg._save_btn.isEnabled() is True
    pose_dlg.accept()
    binding = pose_dlg.result_binding()
    assert binding is not None and binding.pose.preset == PresetGesture.ROCK_ON

    sw_dlg = SwitchPoseRecorderDialog(
        action=SwitchAction.SWITCH_LEFT,
        existing_bindings=[],
        extra_named_poses=[],
        on_live_trigger_pause=lambda _e: None,
    )
    qtbot.addWidget(sw_dlg)
    sw_dlg._preset_grid.select_preset(PresetGesture.THUMBS_UP)
    assert sw_dlg._save_btn.isEnabled() is True
    sw_dlg.accept()
    sw_binding = sw_dlg.result_switch_binding()
    assert sw_binding is not None and sw_binding.pose is not None
    assert sw_binding.pose.preset == PresetGesture.THUMBS_UP


def test_pose_dialog_populates_and_selects_browser_profile(qtbot):
    from gesture_switch.models import PresetGesture

    prof = AppTarget(
        display_name="Google Chrome — Work",
        exe_path=r"C:\Chrome\chrome.exe",
        process_name="chrome.exe",
        launch_args=["--profile-directory=Profile 1"],
        profile_name="Work",
        profile_dir="Profile 1",
    )
    dlg = PoseRecorderDialog(
        running_apps=[],
        start_menu_apps=[],
        browser_profiles=[prof],
        existing_bindings=[],
        on_live_trigger_pause=lambda _e: None,
    )
    qtbot.addWidget(dlg)
    assert dlg._profiles_list.count() == 1
    dlg._on_app_item_clicked(dlg._profiles_list.item(0))
    dlg._preset_grid.select_preset(PresetGesture.OK_SIGN)
    dlg.accept()
    binding = dlg.result_binding()
    assert binding is not None
    assert binding.target.profile_dir == "Profile 1"
    assert binding.target.launch_args == ["--profile-directory=Profile 1"]
