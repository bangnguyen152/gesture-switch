"""System Tray icon/menu and Windows global hotkey filter (Ctrl+Alt+G)."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse strings like 'Ctrl+Alt+G' into (Win32 modifiers, virtual key)."""
    if not spec or not spec.strip():
        return None
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        return None
    mods = MOD_NOREPEAT
    vk: int | None = None
    for token in parts:
        if token in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif token == "alt":
            mods |= MOD_ALT
        elif token == "shift":
            mods |= MOD_SHIFT
        elif token in ("win", "meta"):
            mods |= MOD_WIN
        elif len(token) == 1 and token.isalnum():
            vk = ord(token.upper())
        elif token.startswith("f") and token[1:].isdigit():
            num = int(token[1:])
            if 1 <= num <= 12:
                vk = 0x70 + (num - 1)
    if vk is None or mods == MOD_NOREPEAT:
        return None
    return mods, vk


class GlobalHotkeyFilter(QAbstractNativeEventFilter):
    """Registers a Win32 thread-level hotkey (e.g. Ctrl+Alt+G) for quick pause/resume."""

    def __init__(self, on_triggered: Callable[[], None], hotkey_id: int = 0x4753) -> None:
        super().__init__()
        self._on_triggered = on_triggered
        self._hotkey_id = hotkey_id
        self._registered = False

    def register(self, spec: str) -> bool:
        self.unregister()
        parsed = parse_hotkey(spec)
        if parsed is None:
            return False
        mods, vk = parsed
        try:
            ok = bool(ctypes.windll.user32.RegisterHotKey(None, self._hotkey_id, mods, vk))
            self._registered = ok
            return ok
        except Exception:
            return False

    def unregister(self) -> None:
        if self._registered:
            try:
                ctypes.windll.user32.UnregisterHotKey(None, self._hotkey_id)
            except Exception:
                pass
            self._registered = False

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG" or event_type == "windows_generic_MSG":
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == self._hotkey_id:
                    self._on_triggered()
                    return True, 0
            except Exception:
                pass
        return False, 0


def make_tray_icon(status: str = "active") -> QIcon:
    color_map = {
        "active": "#22c55e",
        "paused": "#64748b",
        "sleeping": "#818cf8",
        "reconnecting": "#f59e0b",
        "error": "#ef4444",
    }
    accent = QColor(color_map.get(status, "#38bdf8"))
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#111827"))
    p.drawRoundedRect(4, 4, 56, 56, 16, 16)
    p.setBrush(accent)
    p.drawEllipse(16, 16, 32, 32)
    p.end()
    return QIcon(pix)


class SystemTrayController(QSystemTrayIcon):
    def __init__(
        self,
        on_open_settings: Callable[[], None],
        on_toggle_pause: Callable[[], None],
        on_toggle_autostart: Callable[[bool], None],
        on_quit: Callable[[], None],
        on_reboot: Callable[[], None] | None = None,
        autostart_checked: bool = False,
        parent=None,
    ) -> None:
        super().__init__(make_tray_icon("active"), parent)
        self._on_open_settings = on_open_settings
        self._on_toggle_pause = on_toggle_pause
        self._on_toggle_autostart = on_toggle_autostart
        self._on_quit = on_quit
        self._on_reboot = on_reboot

        self.setToolTip("GestureSwitch — Đang khởi động")

        menu = QMenu()
        self._status_action = QAction("Trạng thái: Đang khởi động", menu)
        self._status_action.setEnabled(False)
        menu.addAction(self._status_action)
        menu.addSeparator()

        self._pause_action = QAction("Tạm dừng (tắt camera)", menu)
        self._pause_action.triggered.connect(self._on_toggle_pause)
        menu.addAction(self._pause_action)

        open_action = QAction("Mở Cài đặt (Gesture Studio)", menu)
        open_action.triggered.connect(self._on_open_settings)
        menu.addAction(open_action)

        self._autostart_action = QAction("Khởi động cùng Windows", menu)
        self._autostart_action.setCheckable(True)
        self._autostart_action.setChecked(autostart_checked)
        self._autostart_action.triggered.connect(self._on_toggle_autostart)
        menu.addAction(self._autostart_action)

        menu.addSeparator()
        if self._on_reboot is not None:
            reboot_action = QAction("🔁 Khởi động lại GestureSwitch", menu)
            reboot_action.triggered.connect(self._on_reboot)
            menu.addAction(reboot_action)
        quit_action = QAction("Thoát GestureSwitch", menu)
        quit_action.triggered.connect(self._on_quit)
        menu.addAction(quit_action)

        self._menu = menu
        self.setContextMenu(self._menu)
        self.activated.connect(self._on_activated)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._on_open_settings()

    def set_status(self, status: str, message: str) -> None:
        self.setIcon(make_tray_icon(status))
        self.setToolTip(f"GestureSwitch — {message}")
        self._status_action.setText(f"Trạng thái: {message}")
        if status in ("paused", "sleeping"):
            self._pause_action.setText("▶ Bật lại / Đánh thức camera")
        else:
            self._pause_action.setText("⏸ Tạm dừng (tắt camera)")

    def set_autostart_checked(self, checked: bool) -> None:
        self._autostart_action.setChecked(checked)
