"""System quick commands, custom hotkeys, meeting/game auto-pause, tactile sound, and desktop shortcut."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import time
import wave

from gesture_switch.models import SystemActionKind


@dataclass(frozen=True, slots=True)
class SystemActionMeta:
    kind: SystemActionKind
    emoji: str
    label: str
    hint: str
    repeatable: bool = False


SYSTEM_ACTION_META: tuple[SystemActionMeta, ...] = (
    SystemActionMeta(SystemActionKind.MEDIA_PLAY_PAUSE, "⏯️", "Play / Pause nhạc & video", "Phát hoặc tạm dừng Spotify / YouTube"),
    SystemActionMeta(SystemActionKind.MEDIA_NEXT, "⏭️", "Bài tiếp theo", "Chuyển sang bài hát / video kế tiếp"),
    SystemActionMeta(SystemActionKind.MEDIA_PREV, "⏮️", "Bài trước đó", "Quay lại bài hát / video trước"),
    SystemActionMeta(SystemActionKind.VOLUME_MUTE, "🔇", "Tắt / Bật tiếng", "Mute hoặc Unmute loa máy tính"),
    SystemActionMeta(SystemActionKind.VOLUME_UP, "🔊", "Tăng âm lượng", "Giữ tay để tăng âm lượng liên tục", repeatable=True),
    SystemActionMeta(SystemActionKind.VOLUME_DOWN, "🔉", "Giảm âm lượng", "Giữ tay để giảm âm lượng liên tục", repeatable=True),
    SystemActionMeta(SystemActionKind.TAB_NEXT, "➡️", "Chuyển Tab phải", "Ctrl+Tab (trình duyệt, VS Code...) ", repeatable=True),
    SystemActionMeta(SystemActionKind.TAB_PREV, "⬅️", "Chuyển Tab trái", "Ctrl+Shift+Tab", repeatable=True),
    SystemActionMeta(SystemActionKind.CLOSE_TAB, "✖️", "Đóng Tab hiện tại", "Ctrl+W"),
    SystemActionMeta(SystemActionKind.SHOW_DESKTOP, "🖥️", "Thu gọn về Desktop", "Win+D (hiện / ẩn màn hình chính)"),
    SystemActionMeta(SystemActionKind.LOCK_SCREEN, "🔒", "Khóa máy tính", "Lock màn hình Windows tức thì"),
)

_SYS_META_MAP: dict[SystemActionKind, SystemActionMeta] = {m.kind: m for m in SYSTEM_ACTION_META}

REPEATABLE_SYSTEM_ACTIONS: frozenset[SystemActionKind] = frozenset(
    m.kind for m in SYSTEM_ACTION_META if m.repeatable
)

_AUTO_PAUSE_PROCESSES: frozenset[str] = frozenset(
    {
        "zoom.exe",
        "teams.exe",
        "ms-teams.exe",
        "obs64.exe",
        "obs32.exe",
        "webexhost.exe",
        "ciscowebexstart.exe",
        "skype.exe",
        "discordptb.exe",
        "nvidia broadcast.exe",
    }
)

_FULLSCREEN_IGNORE_PROCESSES: frozenset[str] = frozenset(
    {
        "explorer.exe",
        "shellexperiencehost.exe",
        "searchhost.exe",
        "startmenuexperiencehost.exe",
        "lockapp.exe",
        "applicationframehost.exe",
        "dwm.exe",
    }
)

_KEY_VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "shift": 0x10,
    "alt": 0x12,
    "win": 0x5B,
    "lwin": 0x5B,
    "meta": 0x5B,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "insert": 0x2D,
    "home": 0x24,
    "end": 0x23,
    "pgup": 0x21,
    "pageup": 0x21,
    "pgdn": 0x22,
    "pagedown": 0x22,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "printscreen": 0x2C,
    "prtsc": 0x2C,
}
for _i in range(1, 13):
    _KEY_VK_MAP[f"f{_i}"] = 0x6F + _i


def system_action_display_label(kind: SystemActionKind, custom_hotkey: str = "") -> str:
    if kind == SystemActionKind.CUSTOM_HOTKEY:
        hk = custom_hotkey.strip() or "Phím tắt"
        return f"⌨️ Phím tắt: {hk}"
    meta = _SYS_META_MAP.get(kind)
    if meta is not None:
        return f"{meta.emoji} {meta.label}"
    return kind.value


def parse_shortcut_combo(spec: str) -> list[int] | None:
    """Parse a human hotkey like 'Ctrl+Shift+M' or 'Win+D' into Windows Virtual-Key codes."""
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    if not parts:
        return None
    vks: list[int] = []
    for part in parts:
        low = part.lower()
        if low in _KEY_VK_MAP:
            vks.append(_KEY_VK_MAP[low])
        elif len(part) == 1 and part.isalnum():
            vks.append(ord(part.upper()))
        else:
            return None
    return vks


def _send_vk_combo(vks: list[int]) -> bool:
    if os.name != "nt" or not vks:
        return False
    user32 = ctypes.windll.user32
    KEYEVENTF_KEYUP = 0x0002
    try:
        for vk in vks:
            user32.keybd_event(vk, 0, 0, 0)
        time.sleep(0.015)
        for vk in reversed(vks):
            user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
        return True
    except Exception:
        return False


def execute_system_action(kind: SystemActionKind, custom_hotkey: str = "") -> bool:
    """Trigger a Windows media/system command or custom hotkey combo."""
    if os.name != "nt":
        return False

    if kind == SystemActionKind.LOCK_SCREEN:
        try:
            return bool(ctypes.windll.user32.LockWorkStation())
        except Exception:
            return False

    if kind == SystemActionKind.CUSTOM_HOTKEY:
        vks = parse_shortcut_combo(custom_hotkey)
        return _send_vk_combo(vks) if vks else False

    combo_map: dict[SystemActionKind, list[int]] = {
        SystemActionKind.MEDIA_PLAY_PAUSE: [0xB3],
        SystemActionKind.MEDIA_NEXT: [0xB0],
        SystemActionKind.MEDIA_PREV: [0xB1],
        SystemActionKind.VOLUME_MUTE: [0xAD],
        SystemActionKind.VOLUME_UP: [0xAF],
        SystemActionKind.VOLUME_DOWN: [0xAE],
        SystemActionKind.TAB_NEXT: [0x11, 0x09],  # Ctrl+Tab
        SystemActionKind.TAB_PREV: [0x11, 0x10, 0x09],  # Ctrl+Shift+Tab
        SystemActionKind.CLOSE_TAB: [0x11, ord("W")],  # Ctrl+W
        SystemActionKind.SHOW_DESKTOP: [0x5B, ord("D")],  # Win+D
    }
    vks = combo_map.get(kind)
    return _send_vk_combo(vks) if vks else False


def should_auto_pause_process(process_name: str) -> bool:
    """Return True if the foreground process is a known video-call / capture app."""
    return process_name.strip().lower() in _AUTO_PAUSE_PROCESSES


def is_foreground_fullscreen_or_meeting(own_pid: int) -> tuple[bool, str]:
    """Detect whether the user is currently in a meeting app or fullscreen game."""
    if os.name != "nt":
        return False, ""
    try:
        from ctypes import wintypes
        from gesture_switch.windows.window_manager import get_process_exe_path

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False, ""

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) == own_pid or int(pid.value) == 0:
            return False, ""

        exe_path = get_process_exe_path(int(pid.value))
        proc_name = Path(exe_path).name if exe_path else ""
        if should_auto_pause_process(proc_name):
            return True, Path(proc_name).stem

        if proc_name.lower() in _FULLSCREEN_IGNORE_PROCESSES:
            return False, ""

        # Check exclusive/borderless fullscreen covering the entire monitor
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False, ""
        MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return False, ""

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return False, ""

        mon = mi.rcMonitor
        GWL_STYLE = -16
        WS_CAPTION = 0x00C00000
        style = user32.GetWindowLongW(hwnd, GWL_STYLE)
        # Borderless/exclusive fullscreen (no titlebar caption and covers full monitor)
        covers_monitor = (
            rect.left <= mon.left
            and rect.top <= mon.top
            and rect.right >= mon.right
            and rect.bottom >= mon.bottom
        )
        if covers_monitor and (style & WS_CAPTION) != WS_CAPTION:
            label = Path(proc_name).stem if proc_name else "Toàn màn hình"
            return True, label
    except Exception:
        return False, ""
    return False, ""


_CHIME_WAV_BYTES: bytes | None = None


def _build_tactile_chime_wav() -> bytes:
    """Synthesize a crisp, ultra-subtle 55ms macOS-like soft pop chime in memory."""
    sample_rate = 22050
    duration = 0.058
    n_samples = int(sample_rate * duration)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sample_rate
            # Smooth exponential decay envelope with gentle upward pitch glide (740 -> 1080 Hz)
            attack = min(1.0, t / 0.004)
            decay = math.exp(-t * 58.0)
            freq = 740.0 + 340.0 * (t / duration)
            sample = 0.16 * attack * decay * math.sin(2.0 * math.pi * freq * t)
            val = max(-32767, min(32767, int(sample * 32767)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def play_tactile_chime() -> None:
    """Play a gentle non-blocking confirmation pop on Windows."""
    if os.name != "nt":
        return
    global _CHIME_WAV_BYTES
    try:
        import winsound

        if _CHIME_WAV_BYTES is None:
            _CHIME_WAV_BYTES = _build_tactile_chime_wav()
        winsound.PlaySound(
            _CHIME_WAV_BYTES,
            winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )
    except Exception:
        pass


def create_desktop_shortcut(target_exe: Path, shortcut_name: str = "GestureSwitch") -> Path:
    """Create a Windows .lnk shortcut on the user's Desktop pointing to GestureSwitch."""
    desktop = Path.home() / "Desktop"
    onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
    if not desktop.exists() and onedrive_desktop.exists():
        desktop = onedrive_desktop
    desktop.mkdir(parents=True, exist_ok=True)
    lnk_path = desktop / f"{shortcut_name}.lnk"

    target_str = str(target_exe.resolve()).replace("'", "''")
    work_str = str(target_exe.resolve().parent).replace("'", "''")
    lnk_str = str(lnk_path).replace("'", "''")

    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{lnk_str}'); "
        f"$s.TargetPath = '{target_str}'; "
        f"$s.WorkingDirectory = '{work_str}'; "
        "$s.Description = 'GestureSwitch — Điều khiển cử chỉ tay 3D'; "
        "$s.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return lnk_path
