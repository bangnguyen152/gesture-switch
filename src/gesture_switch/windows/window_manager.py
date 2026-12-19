"""Win32 window enumeration, reliable foreground focus, Start Menu scan, and autostart."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import subprocess
from typing import Any, Literal
import winreg

from gesture_switch.models import AppTarget
from gesture_switch.windows.browser_profiles import (
    discover_all_browser_profiles,
    match_aumid_for_profile,
    match_title_for_profile,
)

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

# Explicit 64-bit safe Win32 ctypes bindings
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
try:
    _dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
except OSError:
    _dwmapi = None

_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
_kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.GetCurrentThreadId.argtypes = []
_kernel32.GetCurrentThreadId.restype = wintypes.DWORD

_user32.IsWindow.argtypes = [wintypes.HWND]
_user32.IsWindow.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.IsIconic.restype = wintypes.BOOL
_user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.GetWindowLongW.restype = wintypes.LONG
_user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetWindow.restype = wintypes.HWND
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wintypes.BOOL
_user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
_user32.AttachThreadInput.restype = wintypes.BOOL
_user32.BringWindowToTop.argtypes = [wintypes.HWND]
_user32.BringWindowToTop.restype = wintypes.BOOL
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
_user32.keybd_event.restype = None

if _dwmapi is not None:
    _dwmapi.DwmGetWindowAttribute.argtypes = [
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long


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
    app_user_model_id: str = ""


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
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return "", ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            exe_path = buf.value
            return exe_path, Path(exe_path).name
        return "", ""
    finally:
        _kernel32.CloseHandle(handle)


def _is_dwm_cloaked(hwnd: int) -> bool:
    if _dwmapi is None:
        return False
    try:
        cloaked = wintypes.DWORD(0)
        hr = _dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def _enum_win32_windows() -> list[WindowInfo]:
    results: list[WindowInfo] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            length = _user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True

            title_buf = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, title_buf, length + 1)
            title = title_buf.value.strip()
            if not title:
                return True

            cls_buf = ctypes.create_unicode_buffer(256)
            _user32.GetClassNameW(hwnd, cls_buf, 256)
            class_name = cls_buf.value

            ex_style = _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            is_tool = bool(ex_style & WS_EX_TOOLWINDOW) and not bool(ex_style & WS_EX_APPWINDOW)
            has_owner = bool(_user32.GetWindow(hwnd, GW_OWNER))
            is_minimized = bool(_user32.IsIconic(hwnd))
            is_cloaked = _is_dwm_cloaked(hwnd)

            pid = wintypes.DWORD(0)
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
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
        except Exception:
            pass
        return True

    _user32.EnumWindows(enum_proc_type(_callback), 0)
    return results


def _focus_win32_window(hwnd: int, restore_minimized: bool = True) -> bool:
    if not _user32.IsWindow(hwnd):
        return False

    if restore_minimized and _user32.IsIconic(hwnd):
        _user32.ShowWindow(hwnd, SW_RESTORE)

    fg_hwnd = _user32.GetForegroundWindow()
    if fg_hwnd == hwnd:
        return True

    fg_tid = _user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    cur_tid = _kernel32.GetCurrentThreadId()
    target_tid = _user32.GetWindowThreadProcessId(hwnd, None)

    attached_fg = False
    attached_target = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(_user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid and target_tid != fg_tid:
            attached_target = bool(_user32.AttachThreadInput(cur_tid, target_tid, True))

        _user32.BringWindowToTop(hwnd)
        ok = bool(_user32.SetForegroundWindow(hwnd))
        if not ok:
            # Brief synthetic Alt key nudge bypasses foreground lock timeout cleanly
            _user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0)
            _user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
            _user32.BringWindowToTop(hwnd)
            ok = bool(_user32.SetForegroundWindow(hwnd))
        return ok
    finally:
        if attached_target:
            _user32.AttachThreadInput(cur_tid, target_tid, False)
        if attached_fg:
            _user32.AttachThreadInput(cur_tid, fg_tid, False)


def resolve_shortcut_target(lnk_path: str) -> str | None:
    """Resolve a Windows .lnk shortcut to its target path, or None on failure."""
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return None
    com_init = False
    try:
        pythoncom.CoInitialize()
        com_init = True
        shell = win32com.client.Dispatch("WScript.Shell")
        sc = shell.CreateShortCut(str(lnk_path))
        target = str(sc.Targetpath or "").strip()
        return target or None
    except Exception:
        return None
    finally:
        if com_init:
            pythoncom.CoUninitialize()


def target_from_file_path(file_path: str) -> AppTarget:
    """Build AppTarget from a browsed .exe or .lnk, resolving .lnk process_name to its target .exe."""
    p = Path(file_path)
    process_name = p.name
    if p.suffix.lower() == ".lnk":
        resolved = resolve_shortcut_target(str(p))
        if resolved and resolved.lower().endswith(".exe"):
            process_name = Path(resolved).name
    return AppTarget(
        display_name=p.stem,
        exe_path=str(p),
        process_name=process_name,
    )


def _get_window_aumid(hwnd: int) -> str:
    """Query Win32 per-HWND System.AppUserModel.ID (distinguishes Chromium browser profiles)."""
    try:
        from win32com.propsys import propsys, pscon

        store = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
        val = store.GetValue(pscon.PKEY_AppUserModel_ID).GetValue()
        return str(val or "").strip()
    except Exception:
        return ""


def _launch_win32_target(path: str, args: list[str] | None = None) -> bool:
    target = Path(path)
    if not path.strip():
        return False
    extra = list(args or [])
    try:
        if target.suffix.lower() == ".lnk" and not extra:
            os.startfile(str(target))
        else:
            subprocess.Popen(
                [str(target), *extra],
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
        _launch_impl: Callable[..., bool] | None = None,
        _aumid_impl: Callable[[int], str] | None = None,
    ) -> None:
        self._own_pid = os.getpid() if own_pid is None else own_pid
        self._window_lister = _window_lister or _enum_win32_windows
        self._focus_impl = _focus_impl or _focus_win32_window
        self._launch_impl = _launch_impl or _launch_win32_target
        self._aumid_impl = _aumid_impl or _get_window_aumid

    def list_browser_profiles(self) -> list[AppTarget]:
        return discover_all_browser_profiles()

    def _invoke_launcher(self, path: str, args: list[str]) -> bool:
        try:
            params = inspect.signature(self._launch_impl).parameters
            accepts_args = (
                len(params) >= 2
                or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_args = True
        if accepts_args:
            return bool(self._launch_impl(path, args))
        return bool(self._launch_impl(path))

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

        matching_windows = [
            w
            for w in windows
            if (target_exe and w.exe_path.lower() == target_exe)
            or (target_proc and w.process_name.lower() == target_proc)
        ]

        # Browser-profile aware 3-tier matching: never focus a DIFFERENT profile of the same browser!
        is_profile_target = bool(target.profile_dir or target.profile_name)
        if is_profile_target:
            # Tier 1: Exact per-HWND AppUserModelID match (Chromium profiles)
            if target.profile_dir:
                for w in matching_windows:
                    aumid = w.app_user_model_id or self._aumid_impl(w.hwnd)
                    if aumid and match_aumid_for_profile(aumid, target.profile_dir):
                        self._focus_impl(w.hwnd, True)
                        return "focused"

            # Tier 2: Window title profile-name fallback (Edge, Firefox, named windows)
            if target.profile_name:
                for w in matching_windows:
                    if match_title_for_profile(w.title, target.profile_name):
                        self._focus_impl(w.hwnd, True)
                        return "focused"

            # Tier 3: Target profile is not open yet -> launch with its exact profile arguments
            if self._invoke_launcher(target.exe_path, target.launch_args):
                return "launched"
            return "failed"

        # Classic Win32 app matching: exact exe_path first, then process_name
        for w in windows:
            if target_exe and w.exe_path.lower() == target_exe:
                self._focus_impl(w.hwnd, True)
                return "focused"

        for w in windows:
            if target_proc and w.process_name.lower() == target_proc:
                self._focus_impl(w.hwnd, True)
                return "focused"

        if self._invoke_launcher(target.exe_path, target.launch_args):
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
