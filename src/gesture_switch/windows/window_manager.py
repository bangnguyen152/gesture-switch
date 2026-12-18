"""Win32 window enumeration, reliable foreground focus, Start Menu scan, and autostart."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import Literal
import winreg

from gesture_switch.models import AppTarget

GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
DWMWA_CLOAKED = 14
SW_RESTORE = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
VK_MENU = 0x12
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

EXCLUDED_CLASS_NAMES = frozenset(
    {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW"}
)
AUTOSTART_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_VALUE_NAME = "GestureSwitch"


@dataclass(slots=True)
class WindowInfo:
    hwnd: int
    title: str
    exe_path: str
    process_name: str
    is_minimized: bool
    is_cloaked: bool = False
    is_tool_window: bool = False
    has_owner: bool = False
    class_name: str = ""
    pid: int = 0


def is_switchable_window(win: WindowInfo, exclude_pid: int | None = None) -> bool:
    if not win.title.strip():
        return False
    if win.is_cloaked or win.is_tool_window or win.has_owner:
        return False
    if win.class_name in EXCLUDED_CLASS_NAMES:
        return False
    if exclude_pid is not None and win.pid == exclude_pid:
        return False
    return True


def is_bindable_win32_app(win: WindowInfo, exclude_pid: int | None = None) -> bool:
    if not is_switchable_window(win, exclude_pid=exclude_pid):
        return False
    if not win.exe_path.strip():
        return False
    if win.process_name.lower() == "applicationframehost.exe":
        return False
    return True


def _query_process_exe(pid: int) -> tuple[str, str]:
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return "", ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            exe_path = buf.value
            return exe_path, Path(exe_path).name
        return "", ""
    finally:
        kernel32.CloseHandle(handle)


def _is_dwm_cloaked(hwnd: int) -> bool:
    try:
        dwmapi = ctypes.windll.dwmapi
        cloaked = wintypes.DWORD(0)
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def _enum_win32_windows() -> list[WindowInfo]:
    user32 = ctypes.windll.user32
    results: list[WindowInfo] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True

        title_buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title_buf, length + 1)
        title = title_buf.value.strip()
        if not title:
            return True

        cls_buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls_buf, 256)
        class_name = cls_buf.value

        ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        is_tool = bool(ex_style & WS_EX_TOOLWINDOW) and not bool(ex_style & WS_EX_APPWINDOW)
        has_owner = bool(user32.GetWindow(hwnd, GW_OWNER))
        is_minimized = bool(user32.IsIconic(hwnd))
        is_cloaked = _is_dwm_cloaked(hwnd)

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        exe_path, process_name = _query_process_exe(pid.value)

        results.append(
            WindowInfo(
                hwnd=int(hwnd),
                title=title,
                exe_path=exe_path,
                process_name=process_name,
                is_minimized=is_minimized,
                is_cloaked=is_cloaked,
                is_tool_window=is_tool,
                has_owner=has_owner,
                class_name=class_name,
                pid=int(pid.value),
            )
        )
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return results


def _focus_win32_window(hwnd: int, restore_minimized: bool = True) -> bool:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    if not user32.IsWindow(hwnd):
        return False

    if restore_minimized and user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)

    fg_hwnd = user32.GetForegroundWindow()
    if fg_hwnd == hwnd:
        return True

    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    cur_tid = kernel32.GetCurrentThreadId()
    target_tid = user32.GetWindowThreadProcessId(hwnd, None)

    attached_fg = False
    attached_target = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid and target_tid != fg_tid:
            attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))

        user32.BringWindowToTop(hwnd)
        ok = bool(user32.SetForegroundWindow(hwnd))
        if not ok:
            # Brief synthetic Alt key nudge bypasses foreground lock timeout cleanly
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
            user32.BringWindowToTop(hwnd)
            ok = bool(user32.SetForegroundWindow(hwnd))
        return ok
    finally:
        if attached_target:
            user32.AttachThreadInput(cur_tid, target_tid, False)
        if attached_fg:
            user32.AttachThreadInput(cur_tid, fg_tid, False)


def _launch_win32_target(path: str) -> bool:
    target = Path(path)
    if not path.strip():
        return False
    try:
        if target.suffix.lower() == ".lnk":
            os.startfile(str(target))
        else:
            subprocess.Popen(
                [str(target)],
                cwd=str(target.parent) if target.parent.exists() else None,
                close_fds=True,
            )
        return True
    except OSError:
        return False


def _scan_start_menu_links() -> list[AppTarget]:
    roots = []
    program_data = os.environ.get("ProgramData")
    appdata = os.environ.get("APPDATA")
    if program_data:
        roots.append(Path(program_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    if appdata:
        roots.append(Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")

    apps: dict[str, AppTarget] = {}
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return []

    pythoncom.CoInitialize()
    try:
        shell = win32com.client.Dispatch("WScript.Shell")
        for root in roots:
            if not root.exists():
                continue
            for lnk in root.rglob("*.lnk"):
                lower_stem = lnk.stem.lower()
                if any(skip in lower_stem for skip in ("uninstall", "readme", "help", "manual")):
                    continue
                try:
                    sc = shell.CreateShortCut(str(lnk))
                    target_path = str(sc.Targetpath or "").strip()
                except Exception:
                    continue
                if not target_path.lower().endswith(".exe"):
                    continue
                p = Path(target_path)
                if not p.exists():
                    continue
                key = str(p).lower()
                if key not in apps:
                    apps[key] = AppTarget(
                        display_name=lnk.stem,
                        exe_path=str(p),
                        process_name=p.name,
                    )
    finally:
        pythoncom.CoUninitialize()

    return sorted(apps.values(), key=lambda a: a.display_name.lower())


class WindowManager:
    def __init__(
        self,
        own_pid: int | None = None,
        _window_lister: Callable[[], list[WindowInfo]] | None = None,
        _focus_impl: Callable[[int, bool], bool] | None = None,
        _launch_impl: Callable[[str], bool] | None = None,
    ) -> None:
        self._own_pid = os.getpid() if own_pid is None else own_pid
        self._window_lister = _window_lister or _enum_win32_windows
        self._focus_impl = _focus_impl or _focus_win32_window
        self._launch_impl = _launch_impl or _launch_win32_target

    def list_switchable_windows(self) -> list[WindowInfo]:
        return [
            w
            for w in self._window_lister()
            if is_switchable_window(w, exclude_pid=self._own_pid)
        ]

    def list_bindable_running_apps(self) -> list[AppTarget]:
        seen: dict[str, AppTarget] = {}
        for w in self._window_lister():
            if not is_bindable_win32_app(w, exclude_pid=self._own_pid):
                continue
            key = w.exe_path.lower()
            if key not in seen:
                label = Path(w.exe_path).stem or w.title
                seen[key] = AppTarget(
                    display_name=label,
                    exe_path=w.exe_path,
                    process_name=w.process_name,
                )
        return sorted(seen.values(), key=lambda a: a.display_name.lower())

    def list_start_menu_apps(self) -> list[AppTarget]:
        return _scan_start_menu_links()

    def focus_window(self, hwnd: int, restore_minimized: bool = True) -> bool:
        return self._focus_impl(hwnd, restore_minimized)

    def focus_or_launch(
        self, target: AppTarget
    ) -> Literal["focused", "launched", "failed"]:
        windows = self.list_switchable_windows()
        target_exe = target.exe_path.lower().strip()
        target_proc = target.process_name.lower().strip()

        # Priority 1: exact exe_path match (highest Z-order comes first from EnumWindows)
        for w in windows:
            if target_exe and w.exe_path.lower() == target_exe:
                self._focus_impl(w.hwnd, True)
                return "focused"

        # Priority 2: process_name match
        for w in windows:
            if target_proc and w.process_name.lower() == target_proc:
                self._focus_impl(w.hwnd, True)
                return "focused"

        # Not running -> launch
        if self._launch_impl(target.exe_path):
            return "launched"
        return "failed"

    @staticmethod
    def is_autostart_enabled() -> bool:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTOSTART_RUN_KEY, 0, winreg.KEY_READ) as key:
                winreg.QueryValueEx(key, AUTOSTART_VALUE_NAME)
                return True
        except OSError:
            return False

    @staticmethod
    def set_autostart(enabled: bool, command: str) -> None:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, AUTOSTART_RUN_KEY, 0, winreg.KEY_SET_VALUE
        ) as key:
            if enabled:
                winreg.SetValueEx(key, AUTOSTART_VALUE_NAME, 0, winreg.REG_SZ, command)
            else:
                try:
                    winreg.DeleteValue(key, AUTOSTART_VALUE_NAME)
                except FileNotFoundError:
                    pass
