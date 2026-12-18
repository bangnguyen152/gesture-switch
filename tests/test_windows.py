from gesture_switch.models import AppTarget, BoundaryMode, SwitchAction
from gesture_switch.windows.switcher_session import SwitcherSession
from gesture_switch.windows.window_manager import (
    WindowInfo,
    WindowManager,
    is_bindable_win32_app,
    is_switchable_window,
)


def _win(
    hwnd: int,
    title: str,
    exe: str = r"C:\Apps\app.exe",
    proc: str = "app.exe",
    minimized: bool = False,
    cloaked: bool = False,
    tool: bool = False,
    owner: bool = False,
    cls: str = "MainWnd",
    pid: int = 100,
) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title=title,
        exe_path=exe,
        process_name=proc,
        is_minimized=minimized,
        is_cloaked=cloaked,
        is_tool_window=tool,
        has_owner=owner,
        class_name=cls,
        pid=pid,
    )


def test_window_filters_exclude_cloaked_tool_and_uwp_host():
    assert is_switchable_window(_win(1, "Hidden UWP", cloaked=True)) is False
    assert is_switchable_window(_win(2, "Tooltip", tool=True)) is False
    assert is_switchable_window(_win(3, "Taskbar", cls="Shell_TrayWnd")) is False
    assert is_switchable_window(_win(4, "Own HUD", pid=999), exclude_pid=999) is False

    uwp = _win(5, "Photos", r"C:\Windows\System32\ApplicationFrameHost.exe", "ApplicationFrameHost.exe")
    assert is_switchable_window(uwp) is True
    assert is_bindable_win32_app(uwp) is False

    chrome = _win(6, "Google Chrome", r"C:\Program Files\Chrome\chrome.exe", "chrome.exe")
    assert is_switchable_window(chrome) is True
    assert is_bindable_win32_app(chrome) is True


def test_switcher_session_wraps_around_and_keeps_snapshot_across_swipes():
    windows = [_win(10, "A"), _win(20, "B"), _win(30, "C")]
    calls: list[tuple[int, bool]] = []
    snapshots_taken = 0

    def provider():
        nonlocal snapshots_taken
        snapshots_taken += 1
        return list(windows)

    def focus(hwnd: int, restore: bool) -> bool:
        calls.append((hwnd, restore))
        return True

    session = SwitcherSession(provider, focus, boundary_mode=BoundaryMode.WRAP)

    # Swipe left from index 0 wraps to index 2 (C) and focuses immediately
    s1 = session.step(SwitchAction.SWITCH_LEFT, now_ms=100)
    assert s1.active is True and s1.selected_index == 2 and s1.hit_boundary is False
    assert calls == [(30, True)]

    # Swipe right within 1.5s wraps back to index 0 (A) on the SAME snapshot
    s2 = session.step(SwitchAction.SWITCH_RIGHT, now_ms=500)
    assert s2.selected_index == 0
    assert snapshots_taken == 1
    assert calls == [(30, True), (10, True)]

    # Tick after 1.5s closes session
    s3 = session.tick(now_ms=2100)
    assert s3.active is False


def test_switcher_session_stop_mode_clamps_and_flags_boundary():
    windows = [_win(10, "A"), _win(20, "B")]
    calls: list[tuple[int, bool]] = []
    session = SwitcherSession(
        lambda: list(windows),
        lambda hwnd, restore: (calls.append((hwnd, restore)) or True),
        boundary_mode=BoundaryMode.STOP,
    )

    s1 = session.step(SwitchAction.SWITCH_LEFT, now_ms=100)
    assert s1.active is True and s1.selected_index == 0 and s1.hit_boundary is True
    assert calls == []


def test_minimized_window_defers_restore_until_pause():
    windows = [_win(1, "A"), _win(2, "B", minimized=True), _win(3, "C")]
    calls: list[tuple[int, bool]] = []
    session = SwitcherSession(
        lambda: list(windows),
        lambda hwnd, restore: (calls.append((hwnd, restore)) or True),
        session_timeout_ms=1500,
        minimized_restore_delay_ms=800,
        boundary_mode=BoundaryMode.WRAP,
    )

    # Pass over B (minimized) -> do NOT restore yet
    s1 = session.step(SwitchAction.SWITCH_RIGHT, now_ms=0)
    assert s1.selected_index == 1 and calls == []

    # Continue to C (normal) at t=300 -> focuses C immediately; B was never restored
    s2 = session.step(SwitchAction.SWITCH_RIGHT, now_ms=300)
    assert s2.selected_index == 2 and calls == [(3, True)]

    # End session, start fresh at t=3000 and stop on B (minimized)
    session.tick(now_ms=2000)
    calls.clear()
    session.step(SwitchAction.SWITCH_RIGHT, now_ms=3000)
    session.tick(now_ms=3500)
    assert calls == []
    session.tick(now_ms=3850)
    assert calls == [(2, True)]


def test_swipe_with_zero_or_one_window_is_safe_noop():
    calls: list[tuple[int, bool]] = []
    empty_session = SwitcherSession(lambda: [], lambda h, r: (calls.append((h, r)) or True))
    s0 = empty_session.step(SwitchAction.SWITCH_LEFT, now_ms=0)
    assert s0.active is False and calls == []

    one_session = SwitcherSession(lambda: [_win(1, "Only")], lambda h, r: (calls.append((h, r)) or True))
    s1 = one_session.step(SwitchAction.SWITCH_RIGHT, now_ms=0)
    assert s1.active is False and calls == []


def test_focus_or_launch_prefers_running_exe_and_launches_when_missing():
    running = [
        _win(101, "Chrome", r"C:\Apps\Chrome\chrome.exe", "chrome.exe"),
        _win(102, "Notepad", r"C:\Windows\notepad.exe", "notepad.exe"),
    ]
    focused: list[int] = []
    launched: list[str] = []

    wm = WindowManager(
        own_pid=9999,
        _window_lister=lambda: list(running),
        _focus_impl=lambda hwnd, restore: (focused.append(hwnd) or True),
        _launch_impl=lambda path: (launched.append(path) or True),
    )

    assert wm.focus_or_launch(AppTarget("Chrome", r"C:\Apps\Chrome\chrome.exe", "chrome.exe")) == "focused"
    assert focused == [101]

    # Match by process_name fallback if path differs
    assert wm.focus_or_launch(AppTarget("Notepad", r"D:\Other\notepad.exe", "notepad.exe")) == "focused"
    assert focused == [101, 102]

    # Launch when not running
    assert wm.focus_or_launch(AppTarget("Code", r"C:\Apps\Code.exe", "Code.exe")) == "launched"
    assert launched == [r"C:\Apps\Code.exe"]


def test_switcher_session_cancel_clears_deferred_minimized_restore():
    windows = [_win(1, "A"), _win(2, "B", minimized=True)]
    calls: list[tuple[int, bool]] = []
    session = SwitcherSession(
        lambda: list(windows),
        lambda hwnd, restore: (calls.append((hwnd, restore)) or True),
        minimized_restore_delay_ms=800,
    )
    session.step(SwitchAction.SWITCH_RIGHT, now_ms=0)
    session.cancel()
    st = session.tick(now_ms=1000)
    assert st.active is False
    assert calls == []


def test_win32_ctypes_bindings_have_64bit_safe_signatures():
    from gesture_switch.windows import window_manager as wm_mod

    assert wm_mod._kernel32.OpenProcess.restype is not None
    assert wm_mod._user32.GetForegroundWindow.restype is not None
    assert wm_mod._user32.SetForegroundWindow.argtypes is not None


def test_resolve_target_from_shortcut_uses_exe_process_name(monkeypatch):
    from gesture_switch.windows.window_manager import target_from_file_path

    monkeypatch.setattr(
        "gesture_switch.windows.window_manager.resolve_shortcut_target",
        lambda _p: r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    )
    tgt = target_from_file_path(r"C:\Users\me\Desktop\Google Chrome.lnk")
    assert tgt.exe_path == r"C:\Users\me\Desktop\Google Chrome.lnk"
    assert tgt.process_name == "chrome.exe"
