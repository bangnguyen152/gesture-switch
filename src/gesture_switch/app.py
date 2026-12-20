"""Main application controller wiring Vision, GestureEngine, Win32, Dynamic Island HUD, Studio, and Tray."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from PySide6.QtCore import QFileInfo, QObject, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QFileIconProvider, QMessageBox

from gesture_switch.gestures.engine import GestureEngine
from gesture_switch.models import (
    AppBinding,
    AppConfig,
    HandFrame,
    PoseTemplate,
    SwitchAction,
)
from gesture_switch.storage.config_store import (
    ConfigStore,
    create_default_switch_pose,
)
from gesture_switch.ui.hud_overlay import HudOverlay
from gesture_switch.ui.recorder_dialogs import PoseRecorderDialog, SwitchPoseRecorderDialog
from gesture_switch.ui.settings_window import SettingsWindow
from gesture_switch.ui.tray_app import GlobalHotkeyFilter, SystemTrayController
from gesture_switch.ui.update_dialog import UpdateDialog
from gesture_switch.updater import ReleaseInfo, UpdateCheckWorker, spawn_windows_self_updater
from gesture_switch.vision.camera_worker import CameraWorker, list_available_cameras
from gesture_switch.windows.switcher_session import SwitcherSession
from gesture_switch.windows.system_actions import (
    create_desktop_shortcut,
    execute_system_action,
    is_foreground_fullscreen_or_meeting,
    play_tactile_chime,
    system_action_display_label,
)
from gesture_switch.windows.window_manager import WindowManager


def _relaunch_args(show_settings: bool) -> list[str]:
    if getattr(sys, "frozen", False):
        args = [sys.executable]
    else:
        args = [sys.executable, "-m", "gesture_switch.main"]
    if not show_settings:
        args.append("--minimized")
    return args


def _default_spawn_relaunch(show_settings: bool) -> None:
    args = _relaunch_args(show_settings)
    cwd = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[2]
    )
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        args,
        cwd=str(cwd) if cwd.exists() else None,
        creationflags=flags,
        close_fds=True,
    )


def _autostart_command() -> str:
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}" --minimized'
    project_root = Path(__file__).resolve().parents[2]
    vbs = project_root / "run_silent.vbs"
    if vbs.exists():
        return f'wscript.exe "{vbs}"'
    return f'"{project_root / "run.bat"}"'


class GestureSwitchApp(QObject):
    def __init__(
        self,
        config_store: ConfigStore | None = None,
        window_manager: WindowManager | None = None,
        camera_worker: Any | None = None,
        enable_tray: bool = True,
        enable_hotkey: bool = True,
        enable_update_check: bool | None = None,
        on_release_mutex: Callable[[], None] | None = None,
        on_spawn_relaunch: Callable[[bool], None] | None = None,
        on_quit_loop: Callable[[], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._store = config_store or ConfigStore()
        self._config = self._store.load()
        self._wm = window_manager or WindowManager()
        self._engine = GestureEngine(self._config)
        self._switcher = SwitcherSession(
            window_provider=self._wm.list_switchable_windows,
            focus_fn=self._wm.focus_window,
            boundary_mode=self._config.settings.boundary_mode,
        )

        self._camera = camera_worker or CameraWorker(
            camera_index=self._config.settings.camera_index,
            power_mode=self._config.settings.camera_power_mode,
            motion_gate_enabled=self._config.settings.motion_gate_enabled,
            idle_sleep_seconds=self._config.settings.camera_idle_sleep_minutes * 60.0,
            roi_enabled=self._config.settings.roi_enabled,
            detection_roi=self._config.settings.detection_roi,
        )
        self._on_release_mutex = on_release_mutex
        self._on_spawn_relaunch = on_spawn_relaunch or _default_spawn_relaunch
        self._on_quit_loop = on_quit_loop
        self._hud = HudOverlay(effect_style=self._config.settings.hud_effect_style)
        self._icon_provider = QFileIconProvider()
        self._icon_cache: dict[str, QIcon] = {}
        self._paused = False
        self._manual_paused = False
        self._auto_paused_reason: str | None = None
        self._last_status_text = ""
        self._active_recorder: PoseRecorderDialog | SwitchPoseRecorderDialog | None = None
        self._enable_update_check = (
            bool(enable_update_check) if enable_update_check is not None else bool(enable_tray)
        )
        self._latest_release: ReleaseInfo | None = None
        self._bg_update_worker: UpdateCheckWorker | None = None

        self._settings_window = SettingsWindow(
            config=self._config,
            on_config_changed=self._on_config_changed,
            on_toggle_pause=self.toggle_pause,
            on_visibility_changed=self._on_settings_visibility_changed,
            on_record_switch_pose=self._open_switch_pose_recorder,
            on_clear_switch_pose=self._clear_switch_pose,
            on_add_binding=self._open_add_binding_dialog,
            on_edit_binding=self._open_edit_binding_dialog,
            on_preview_hud=self._hud.show_effect_preview,
            on_refresh_cameras=self.refresh_cameras,
            on_reboot_app=lambda: self.reboot_app(show_settings=True),
            on_export_config=self.export_config,
            on_import_config=self.import_config,
            on_create_shortcut=self.create_desktop_shortcut_action,
            on_check_updates=self.open_update_dialog,
            available_cameras=list_available_cameras(),
        )

        self._tray: SystemTrayController | None = None
        if enable_tray:
            self._tray = SystemTrayController(
                on_open_settings=self.show_settings,
                on_toggle_pause=self.toggle_pause,
                on_toggle_autostart=self._on_tray_toggle_autostart,
                on_quit=self.quit_app,
                on_reboot=lambda: self.reboot_app(show_settings=self._settings_window.isVisible()),
                autostart_checked=self._config.settings.start_with_windows,
            )

        self._hotkey_filter: GlobalHotkeyFilter | None = None
        if enable_hotkey:
            self._hotkey_filter = GlobalHotkeyFilter(on_triggered=self.toggle_pause)
            app = QApplication.instance()
            if app is not None:
                app.installNativeEventFilter(self._hotkey_filter)
            self._hotkey_filter.register(self._config.settings.pause_hotkey)

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(100)
        self._tick_timer.timeout.connect(self._on_switcher_tick)

        self._auto_pause_timer = QTimer(self)
        self._auto_pause_timer.setInterval(1500)
        self._auto_pause_timer.timeout.connect(self._check_auto_pause)

        self._camera.hand_frame_ready.connect(self._on_hand_frame)
        self._camera.preview_available.connect(self._on_preview_available)
        self._camera.status_changed.connect(self._on_camera_status)

    def start(self, show_settings: bool = False) -> None:
        if self._tray is not None:
            self._tray.show()
        self._tick_timer.start()
        self._auto_pause_timer.start()
        self._camera.start()
        if self._enable_update_check:
            QTimer.singleShot(4500, self._check_updates_silently)
        if show_settings:
            self.show_settings()

    def show_settings(self) -> None:
        self._settings_window.show()
        self._settings_window.raise_()
        self._settings_window.activateWindow()

    def _get_exe_icon(self, exe_path: str) -> QIcon:
        key = exe_path.lower().strip()
        if not key:
            return QIcon()
        cached = self._icon_cache.get(key)
        if cached is not None:
            return cached
        icon = self._icon_provider.icon(QFileInfo(exe_path)) if os.path.exists(exe_path) else QIcon()
        self._icon_cache[key] = icon
        return icon

    def _on_settings_visibility_changed(self, visible: bool) -> None:
        self._camera.set_preview_enabled(visible or self._active_recorder is not None)

    def toggle_pause(self) -> None:
        if getattr(self, "_camera_sleeping", False):
            self._camera_sleeping = False
            self._paused = False
            self._manual_paused = False
            self._auto_paused_reason = None
            if hasattr(self._camera, "reconnect_now"):
                self._camera.reconnect_now()
            else:
                self._camera.set_paused(False)
            self._engine.set_live_trigger_enabled(self._active_recorder is None)
            if self._config.settings.show_hud:
                self._hud.show_action_toast("Đã đánh thức Camera", duration_ms=1000)
            return

        self._paused = not self._paused
        self._manual_paused = self._paused
        self._auto_paused_reason = None
        self._camera.set_paused(self._paused)
        if self._paused:
            self._engine.set_live_trigger_enabled(False)
            self._switcher.cancel()
            self._hud.hide_immediately()
            if self._config.settings.show_hud:
                self._hud.show_action_toast("Đã tạm dừng Camera", duration_ms=1000)
        else:
            self._engine.set_live_trigger_enabled(self._active_recorder is None)
            if self._config.settings.show_hud:
                self._hud.show_action_toast("Đã bật lại Camera", duration_ms=1000)

    def _check_auto_pause(self) -> None:
        if (
            not self._config.settings.auto_pause_on_meeting
            or self._manual_paused
            or self._active_recorder is not None
            or self._settings_window.isVisible()
        ):
            if self._auto_paused_reason is not None and not self._manual_paused:
                self._auto_paused_reason = None
                self._paused = False
                self._camera.set_paused(False)
                self._engine.set_live_trigger_enabled(self._active_recorder is None)
            return

        busy, reason = is_foreground_fullscreen_or_meeting(os.getpid())
        if busy and self._auto_paused_reason is None:
            self._auto_paused_reason = reason or "Họp / Game"
            self._paused = True
            self._camera.set_paused(True)
            self._engine.set_live_trigger_enabled(False)
            self._switcher.cancel()
            if self._config.settings.show_hud:
                self._hud.show_action_toast(
                    f"🎥 Tự nhả camera cho {self._auto_paused_reason}", duration_ms=1800
                )
        elif not busy and self._auto_paused_reason is not None:
            self._auto_paused_reason = None
            self._paused = False
            self._camera.set_paused(False)
            self._engine.set_live_trigger_enabled(self._active_recorder is None)
            if self._config.settings.show_hud:
                self._hud.show_action_toast("▶ Tự bật lại Camera", duration_ms=1200)

    def _on_camera_status(self, status: str, message: str) -> None:
        was_sleeping = getattr(self, "_camera_sleeping", False)
        self._camera_sleeping = status == "sleeping"
        if self._camera_sleeping and not was_sleeping and self._config.settings.show_hud:
            self._hud.show_action_toast(
                "🌙 Camera đã nghỉ cho mát (Ctrl+Alt+G để bật lại)", duration_ms=2000
            )
        self._settings_window.set_camera_status(status, message)
        if self._tray is not None:
            self._tray.set_status(status, message)

    def _on_hand_frame(self, frame: HandFrame) -> None:
        if self._paused:
            return
        update = self._engine.process(frame)
        self._last_status_text = update.status_text

        if update.event is not None:
            now_ms = int(time.monotonic() * 1000)
            if update.event.kind == "switch_left":
                state = self._switcher.step(SwitchAction.SWITCH_LEFT, now_ms)
                if self._config.settings.sound_feedback_enabled:
                    play_tactile_chime()
                if self._config.settings.show_hud:
                    self._hud.show_switcher(state, self._get_exe_icon, direction=-1)
            elif update.event.kind == "switch_right":
                state = self._switcher.step(SwitchAction.SWITCH_RIGHT, now_ms)
                if self._config.settings.sound_feedback_enabled:
                    play_tactile_chime()
                if self._config.settings.show_hud:
                    self._hud.show_switcher(state, self._get_exe_icon, direction=1)
            elif update.event.kind == "launch_app" and update.event.binding_id:
                binding = next(
                    (b for b in self._config.bindings if b.id == update.event.binding_id),
                    None,
                )
                if binding is not None:
                    if binding.target.system_action is not None:
                        ok = execute_system_action(
                            binding.target.system_action,
                            binding.target.custom_hotkey,
                        )
                        if ok and self._config.settings.sound_feedback_enabled:
                            play_tactile_chime()
                        if self._config.settings.show_hud:
                            lbl = system_action_display_label(
                                binding.target.system_action,
                                binding.target.custom_hotkey,
                            )
                            self._hud.show_action_toast(lbl, duration_ms=1100)
                    else:
                        res = self._wm.focus_or_launch(binding.target)
                        if res in ("focused", "launched") and self._config.settings.sound_feedback_enabled:
                            play_tactile_chime()
                        if self._config.settings.show_hud:
                            if res == "focused":
                                msg = f"Đã chuyển sang {binding.target.display_name}"
                            elif res == "launched":
                                msg = f"Đang mở {binding.target.display_name}"
                            else:
                                msg = f"Không mở được {binding.target.display_name}"
                            self._hud.show_action_toast(
                                msg,
                                icon=self._get_exe_icon(binding.target.exe_path),
                            )
            return

        if self._config.settings.show_hud:
            icon = (
                self._get_exe_icon(update.hold_progress.exe_path)
                if update.hold_progress is not None
                else None
            )
            self._hud.show_hold_progress(update.hold_progress, icon=icon)

    def _on_preview_available(self) -> None:
        item = self._camera.take_latest_preview()
        if item is None:
            return
        rgb, hand_frame = item
        if self._active_recorder is not None:
            self._active_recorder.on_camera_frame(rgb, hand_frame)
        if self._settings_window.isVisible():
            self._settings_window.update_camera_preview(
                rgb, hand_frame, self._last_status_text
            )

    def _on_switcher_tick(self) -> None:
        if self._paused:
            return
        now_ms = int(time.monotonic() * 1000)
        state = self._switcher.tick(now_ms)
        if not state.active:
            self._hud.show_switcher(state, self._get_exe_icon)

    def _on_config_changed(self, config: AppConfig) -> None:
        self._config = config
        self._store.save(config)
        self._engine.update_config(config)
        self._switcher.set_boundary_mode(config.settings.boundary_mode)
        self._hud.set_effect_style(config.settings.hud_effect_style)
        self._camera.set_camera_index(config.settings.camera_index)
        if hasattr(self._camera, "set_power_settings"):
            self._camera.set_power_settings(
                power_mode=config.settings.camera_power_mode,
                motion_gate_enabled=config.settings.motion_gate_enabled,
                idle_sleep_seconds=config.settings.camera_idle_sleep_minutes * 60.0,
            )
        if hasattr(self._camera, "set_roi"):
            self._camera.set_roi(
                config.settings.roi_enabled,
                config.settings.detection_roi,
            )

        if self._hotkey_filter is not None:
            self._hotkey_filter.register(config.settings.pause_hotkey)

        try:
            self._wm.set_autostart(
                config.settings.start_with_windows, _autostart_command()
            )
        except OSError:
            pass
        if self._tray is not None:
            self._tray.set_autostart_checked(config.settings.start_with_windows)

    def _on_tray_toggle_autostart(self, checked: bool) -> None:
        self._config.settings.start_with_windows = checked
        self._settings_window.refresh_from_config(self._config)
        self._on_config_changed(self._config)

    def _set_live_from_recorder(self, enabled: bool) -> None:
        if not self._paused:
            self._engine.set_live_trigger_enabled(enabled)

    def _switch_named_poses(
        self, exclude_action: SwitchAction | None = None
    ) -> list[tuple[str, PoseTemplate | None]]:
        out: list[tuple[str, PoseTemplate | None]] = []
        if exclude_action != SwitchAction.SWITCH_LEFT:
            out.append(("Sang app bên trái", self._config.switch_left.pose))
        if exclude_action != SwitchAction.SWITCH_RIGHT:
            out.append(("Sang app bên phải", self._config.switch_right.pose))
        return out

    def _open_switch_pose_recorder(self, action: SwitchAction) -> None:
        current = (
            self._config.switch_left
            if action == SwitchAction.SWITCH_LEFT
            else self._config.switch_right
        )
        was_paused = self._paused
        if was_paused:
            self.toggle_pause()

        dlg = SwitchPoseRecorderDialog(
            action=action,
            existing_bindings=self._config.bindings,
            extra_named_poses=self._switch_named_poses(exclude_action=action),
            on_live_trigger_pause=self._set_live_from_recorder,
            initial_pose=current,
            roi_enabled=self._config.settings.roi_enabled,
            detection_roi=self._config.settings.detection_roi,
            parent=self._settings_window,
        )
        self._active_recorder = dlg
        self._camera.set_preview_enabled(True)
        try:
            if dlg.exec():
                updated = dlg.result_switch_binding()
                if updated is not None:
                    if action == SwitchAction.SWITCH_LEFT:
                        self._config.switch_left = updated
                    else:
                        self._config.switch_right = updated
                    self._settings_window.refresh_from_config(self._config)
                    self._on_config_changed(self._config)
        finally:
            self._active_recorder = None
            self._camera.set_preview_enabled(self._settings_window.isVisible())

    def _clear_switch_pose(self, action: SwitchAction) -> None:
        fresh = create_default_switch_pose(action)
        if action == SwitchAction.SWITCH_LEFT:
            self._config.switch_left = fresh
        else:
            self._config.switch_right = fresh
        self._settings_window.refresh_from_config(self._config)
        self._on_config_changed(self._config)

    def _open_add_binding_dialog(self) -> None:
        self._run_pose_dialog(initial=None)

    def _open_edit_binding_dialog(self, binding: AppBinding) -> None:
        self._run_pose_dialog(initial=binding)

    def _run_pose_dialog(self, initial: AppBinding | None) -> None:
        if self._paused:
            self.toggle_pause()

        running = self._wm.list_bindable_running_apps()
        browser_profiles = self._wm.list_browser_profiles()
        start_menu = self._wm.list_start_menu_apps()
        dlg = PoseRecorderDialog(
            running_apps=running,
            start_menu_apps=start_menu,
            browser_profiles=browser_profiles,
            existing_bindings=self._config.bindings,
            on_live_trigger_pause=self._set_live_from_recorder,
            initial_binding=initial,
            extra_named_poses=self._switch_named_poses(),
            roi_enabled=self._config.settings.roi_enabled,
            detection_roi=self._config.settings.detection_roi,
            parent=self._settings_window,
        )
        self._active_recorder = dlg
        self._camera.set_preview_enabled(True)
        try:
            if dlg.exec():
                binding = dlg.result_binding()
                if binding is not None:
                    if initial is None:
                        self._config.bindings.append(binding)
                    else:
                        self._config.bindings = [
                            binding if b.id == initial.id else b
                            for b in self._config.bindings
                        ]
                    self._settings_window.refresh_from_config(self._config)
                    self._on_config_changed(self._config)
        finally:
            self._active_recorder = None
            self._camera.set_preview_enabled(self._settings_window.isVisible())

    def refresh_cameras(self) -> None:
        """Re-scan connected Windows webcams and immediately retry opening the selected camera."""
        cams = list_available_cameras()
        self._settings_window.set_available_cameras(cams)
        if self._paused:
            self._paused = False
            self._engine.set_live_trigger_enabled(self._active_recorder is None)
        if hasattr(self._camera, "reconnect_now"):
            self._camera.reconnect_now()

    def reboot_app(self, show_settings: bool = True) -> None:
        """Cleanly release camera & single-instance mutex, spawn a fresh instance, and exit."""
        try:
            self._store.save(self._config)
        except OSError:
            pass
        self.shutdown()
        if self._on_release_mutex is not None:
            self._on_release_mutex()
        self._on_spawn_relaunch(show_settings)
        if self._on_quit_loop is not None:
            self._on_quit_loop()
        else:
            app = QApplication.instance()
            if app is not None:
                app.quit()

    def export_config(self) -> None:
        dest, _ = QFileDialog.getSaveFileName(
            self._settings_window,
            "Sao lưu cấu hình GestureSwitch",
            "gestureswitch-backup.json",
            "JSON Backup (*.json)",
        )
        if not dest:
            return
        try:
            self._store.export_to(self._config, Path(dest))
            QMessageBox.information(
                self._settings_window,
                "Đã sao lưu cấu hình",
                f"Đã lưu bản sao lưu thành công tại:\n{dest}",
            )
        except Exception as exc:
            QMessageBox.warning(
                self._settings_window,
                "Lỗi sao lưu",
                f"Không thể xuất file cấu hình: {exc}",
            )

    def import_config(self) -> None:
        src, _ = QFileDialog.getOpenFileName(
            self._settings_window,
            "Khôi phục cấu hình GestureSwitch",
            "",
            "JSON Backup (*.json)",
        )
        if not src:
            return
        try:
            loaded = self._store.import_from(Path(src))
            self._settings_window.refresh_from_config(loaded)
            self._on_config_changed(loaded)
            QMessageBox.information(
                self._settings_window,
                "Đã khôi phục cấu hình",
                f"Đã nạp lại cấu hình thành công ({len(loaded.bindings)} cử chỉ)!",
            )
        except Exception as exc:
            QMessageBox.warning(
                self._settings_window,
                "Lỗi khôi phục",
                f"File cấu hình không hợp lệ hoặc bị lỗi: {exc}",
            )

    def create_desktop_shortcut_action(self) -> None:
        target = (
            Path(sys.executable)
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[2] / "run_silent.vbs"
        )
        try:
            lnk = create_desktop_shortcut(target)
            QMessageBox.information(
                self._settings_window,
                "Đã tạo Shortcut Desktop",
                f"Đã tạo biểu tượng GestureSwitch ngoài Desktop:\n{lnk}",
            )
        except Exception as exc:
            QMessageBox.warning(
                self._settings_window,
                "Không thể tạo Shortcut",
                f"Lỗi khi tạo shortcut Desktop: {exc}",
            )

    def _check_updates_silently(self) -> None:
        if self._bg_update_worker is not None and self._bg_update_worker.isRunning():
            return
        self._bg_update_worker = UpdateCheckWorker(parent=self)
        self._bg_update_worker.finished_check.connect(self._on_silent_update_checked)
        self._bg_update_worker.start()

    def _on_silent_update_checked(self, info: ReleaseInfo | None, _err: str | None) -> None:
        if info is None:
            return
        self._latest_release = info
        if info.is_newer:
            self._settings_window.set_update_available(info.version)
            if self._config.settings.show_hud:
                self._hud.show_action_toast(
                    f"✨ Có bản mới GestureSwitch v{info.version} — mở Cài đặt để cập nhật",
                    duration_ms=2800,
                )

    def open_update_dialog(self) -> None:
        dlg = UpdateDialog(
            cached_release=self._latest_release if (self._latest_release and self._latest_release.is_newer) else None,
            parent=self._settings_window,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.staged_update_dir is not None:
            staged = dlg.staged_update_dir
            # Defer until after modal dialog loop unwinds completely so Qt exits cleanly
            QTimer.singleShot(80, lambda s=staged: self.apply_staged_update(s))

    def apply_staged_update(self, staged_app_dir: Path) -> None:
        """Cleanly exit current portable EXE and hand off file swap + relaunch to updater script."""
        try:
            self._store.save(self._config)
        except OSError:
            pass
        install_dir = Path(sys.executable).resolve().parent
        self.shutdown()
        if self._on_release_mutex is not None:
            self._on_release_mutex()
        spawn_windows_self_updater(
            install_dir=install_dir,
            staged_app_dir=staged_app_dir,
            exe_name=Path(sys.executable).name,
            wait_pid=os.getpid(),
        )
        if self._on_quit_loop is not None:
            self._on_quit_loop()
        else:
            app = QApplication.instance()
            if app is not None:
                app.quit()
            # Safety net for frozen EXE: guarantee process terminates so Wait-Process never stalls
            if getattr(sys, "frozen", False):
                QTimer.singleShot(1500, lambda: os._exit(0))

    def shutdown(self) -> None:
        self._tick_timer.stop()
        self._auto_pause_timer.stop()
        if self._hotkey_filter is not None:
            self._hotkey_filter.unregister()
            app = QApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self._hotkey_filter)
        self._camera.stop()
        self._camera.wait(2500)
        self._hud.hide_immediately()
        self._settings_window.allow_close()
        self._settings_window.close()
        if self._tray is not None:
            self._tray.hide()

    def quit_app(self) -> None:
        self.shutdown()
        app = QApplication.instance()
        if app is not None:
            app.quit()
