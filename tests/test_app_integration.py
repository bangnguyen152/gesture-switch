from pathlib import Path

from PySide6.QtCore import QObject, Signal

from gesture_switch.app import GestureSwitchApp
from gesture_switch.gestures.features import extract_hand_pose_vector
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    BoundaryMode,
    DetectedHand,
    HandFrame,
    HandMode,
    PoseTemplate,
    SwitchAction,
    SwitchPoseBinding,
)
from gesture_switch.storage.config_store import ConfigStore
from gesture_switch.ui.settings_window import SettingsWindow
from gesture_switch.windows.window_manager import WindowInfo, WindowManager
from tests.conftest import make_fist, make_peace_sign


class _FakeCameraWorker(QObject):
    hand_frame_ready = Signal(object)
    preview_available = Signal()
    status_changed = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self.paused = False
        self.preview_enabled = False
        self.camera_index = 0
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True
        self.status_changed.emit("active", "Đang lắng nghe")

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.status_changed.emit(
            "paused" if paused else "active",
            "Đang tạm dừng" if paused else "Đang lắng nghe",
        )

    def set_preview_enabled(self, enabled: bool) -> None:
        self.preview_enabled = enabled

    def set_camera_index(self, idx: int) -> None:
        self.camera_index = idx

    def take_latest_preview(self):
        return None

    def stop(self) -> None:
        self.stopped = True

    def wait(self, _ms: int = 0) -> bool:
        return True


def test_closing_settings_window_hides_to_tray_and_disables_preview(qtbot, tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    vis_events: list[bool] = []
    win = SettingsWindow(
        config=cfg,
        on_config_changed=lambda _c: None,
        on_toggle_pause=lambda: None,
        on_visibility_changed=vis_events.append,
        on_record_switch_pose=lambda _a: None,
        on_clear_switch_pose=lambda _a: None,
        on_add_binding=lambda: None,
        on_edit_binding=lambda _b: None,
    )
    qtbot.addWidget(win)
    win.show()
    assert vis_events[-1] is True
    win.close()
    assert win.isVisible() is False
    assert vis_events[-1] is False


def test_settings_window_updates_boundary_mode_and_persists_config(qtbot, tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    win = SettingsWindow(
        config=cfg,
        on_config_changed=store.save,
        on_toggle_pause=lambda: None,
        on_visibility_changed=lambda _v: None,
        on_record_switch_pose=lambda _a: None,
        on_clear_switch_pose=lambda _a: None,
        on_add_binding=lambda: None,
        on_edit_binding=lambda _b: None,
    )
    qtbot.addWidget(win)
    win.set_boundary_mode_ui(BoundaryMode.STOP)
    reloaded = store.load()
    assert reloaded.settings.boundary_mode == BoundaryMode.STOP


def test_end_to_end_pipeline_routes_switch_pose_and_app_pose_with_mock_camera(qtbot, tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()

    fist_vec = extract_hand_pose_vector(make_fist(), "Right", mirror_to_canonical=True).tolist()
    cfg.switch_left = SwitchPoseBinding(
        action=SwitchAction.SWITCH_LEFT,
        enabled=True,
        pose=PoseTemplate(hand_mode=HandMode.EITHER, single_vec=fist_vec),
    )

    peace_vec = extract_hand_pose_vector(make_peace_sign(), "Right", mirror_to_canonical=True).tolist()
    cfg.bindings.append(
        AppBinding(
            id="p1",
            name="Peace Chrome",
            enabled=True,
            target=AppTarget("Chrome", r"C:\Apps\chrome.exe", "chrome.exe"),
            pose=PoseTemplate(hand_mode=HandMode.EITHER, single_vec=peace_vec),
        )
    )
    store.save(cfg)

    focused: list[int] = []
    launched: list[str] = []
    running = [
        WindowInfo(10, "Editor", r"C:\Apps\editor.exe", "editor.exe", False),
        WindowInfo(20, "Browser", r"C:\Apps\browser.exe", "browser.exe", False),
    ]
    wm = WindowManager(
        own_pid=9999,
        _window_lister=lambda: list(running),
        _focus_impl=lambda hwnd, _r: (focused.append(hwnd) or True),
        _launch_impl=lambda path: (launched.append(path) or True),
    )
    fake_cam = _FakeCameraWorker()

    app_ctrl = GestureSwitchApp(
        config_store=store,
        window_manager=wm,
        camera_worker=fake_cam,
        enable_tray=False,
        enable_hotkey=False,
    )
    app_ctrl.start()
    try:
        # 1. Hold static switch_left pose (fist, >= 0.35s) -> wraps from 0 to 1 (Browser, hwnd=20)
        for ts in (0, 200, 400):
            fake_cam.hand_frame_ready.emit(HandFrame(ts, [DetectedHand("Right", make_fist())]))
        assert focused == [20]

        # Release briefly, then hold static peace sign (>= 0.5s) -> launches Chrome
        fake_cam.hand_frame_ready.emit(HandFrame(500, []))
        for ts in (600, 900, 1150):
            fake_cam.hand_frame_ready.emit(HandFrame(ts, [DetectedHand("Right", make_peace_sign())]))
        assert launched == [r"C:\Apps\chrome.exe"]

        # 3. Toggle pause -> releases camera immediately via set_paused(True)
        app_ctrl.toggle_pause()
        assert fake_cam.paused is True
    finally:
        app_ctrl.shutdown()


def test_settings_window_camera_dropdown_updates_config_and_camera_index(qtbot, tmp_path: Path):
    from gesture_switch.vision.camera_worker import CameraDevice

    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    win = SettingsWindow(
        config=cfg,
        on_config_changed=store.save,
        on_toggle_pause=lambda: None,
        on_visibility_changed=lambda _v: None,
        on_record_switch_pose=lambda _a: None,
        on_clear_switch_pose=lambda _a: None,
        on_add_binding=lambda: None,
        on_edit_binding=lambda _b: None,
        available_cameras=[
            CameraDevice(0, "IR Sensor"),
            CameraDevice(1, "Logitech C920"),
        ],
    )
    qtbot.addWidget(win)
    win.select_camera_index_ui(1)
    reloaded = store.load()
    assert reloaded.settings.camera_index == 1


def test_reboot_app_shuts_down_releases_mutex_and_spawns_new_process(qtbot, tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    wm = WindowManager(
        own_pid=9999,
        _window_lister=lambda: [],
        _focus_impl=lambda _h, _r: True,
        _launch_impl=lambda _p: True,
    )
    fake_cam = _FakeCameraWorker()
    order: list[str] = []

    orig_stop = fake_cam.stop

    def tracked_stop():
        order.append("stop_camera")
        orig_stop()

    fake_cam.stop = tracked_stop

    app_ctrl = GestureSwitchApp(
        config_store=store,
        window_manager=wm,
        camera_worker=fake_cam,
        enable_tray=False,
        enable_hotkey=False,
        on_release_mutex=lambda: order.append("release_mutex"),
        on_spawn_relaunch=lambda show_settings: order.append(f"relaunch:{show_settings}"),
        on_quit_loop=lambda: order.append("quit_loop"),
    )
    app_ctrl.start()
    app_ctrl.reboot_app(show_settings=True)
    assert order == ["stop_camera", "release_mutex", "relaunch:True", "quit_loop"]
