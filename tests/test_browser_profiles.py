import json
from pathlib import Path

from gesture_switch.models import (
    AppBinding,
    AppTarget,
    HandMode,
    PoseTemplate,
    PresetGesture,
)
from gesture_switch.storage.config_store import ConfigStore
from gesture_switch.windows.browser_profiles import (
    discover_chromium_profiles,
    discover_firefox_profiles,
    match_aumid_for_profile,
    match_title_for_profile,
)
from gesture_switch.windows.window_manager import WindowInfo, WindowManager


def test_discover_chromium_profiles_reads_local_state_info_cache(tmp_path: Path):
    user_data = tmp_path / "User Data"
    user_data.mkdir()
    local_state = {
        "profile": {
            "info_cache": {
                "Default": {"name": "Cá nhân", "shortcut_name": "Cá nhân"},
                "Profile 1": {"name": "Công việc", "gaia_name": "Work Acc"},
                "System Profile": {"name": "System"},
            }
        }
    }
    (user_data / "Local State").write_text(json.dumps(local_state), encoding="utf-8")
    fake_exe = tmp_path / "chrome.exe"
    fake_exe.write_bytes(b"")

    targets = discover_chromium_profiles("Google Chrome", fake_exe, user_data)
    assert len(targets) == 2
    by_dir = {t.profile_dir: t for t in targets}
    assert by_dir["Default"].display_name == "Google Chrome — Cá nhân"
    assert by_dir["Default"].launch_args == ["--profile-directory=Default"]
    assert by_dir["Profile 1"].profile_name == "Công việc"
    assert by_dir["Profile 1"].launch_args == ["--profile-directory=Profile 1"]


def test_discover_firefox_profiles_parses_profiles_ini(tmp_path: Path):
    ff_dir = tmp_path / "Firefox"
    ff_dir.mkdir()
    (ff_dir / "profiles.ini").write_text(
        "[General]\nStartWithLastProfile=1\n\n"
        "[Profile0]\nName=default-release\nIsRelative=1\nPath=Profiles/abc.default\n\n"
        "[Profile1]\nName=Work\nIsRelative=1\nPath=Profiles/xyz.work\n",
        encoding="utf-8",
    )
    fake_exe = tmp_path / "firefox.exe"
    fake_exe.write_bytes(b"")

    targets = discover_firefox_profiles(fake_exe, ff_dir)
    assert len(targets) == 2
    names = {t.profile_name: t for t in targets}
    assert names["Work"].display_name == "Firefox — Work"
    assert names["Work"].launch_args == ["-P", "Work"]


def test_aumid_and_title_matching_distinguish_default_vs_numbered_profiles():
    # Chromium sets "Chrome" for Default and "Chrome.UserData.Profile1" for Profile 1
    assert match_aumid_for_profile("Chrome", "Default") is True
    assert match_aumid_for_profile("Chrome.ABCD1234", "Default") is True
    assert match_aumid_for_profile("Chrome.UserData.Profile1", "Default") is False
    assert match_aumid_for_profile("Chrome.UserData.Profile1", "Profile 1") is True
    assert match_aumid_for_profile("MSEdge.UserData.Profile2", "Profile 2") is True
    assert match_aumid_for_profile("MSEdge.UserData.Profile1", "Profile 2") is False

    # Title fallback (Edge / Firefox / named windows)
    assert match_title_for_profile("GitHub - Work - Microsoft Edge", "Work") is True
    assert match_title_for_profile("GitHub - Personal - Microsoft Edge", "Work") is False


def test_focus_or_launch_distinguishes_two_open_profiles_and_launches_unopened_profile():
    running = [
        WindowInfo(
            hwnd=101,
            title="YouTube - Google Chrome",
            exe_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            process_name="chrome.exe",
            is_minimized=False,
            app_user_model_id="Chrome",
        ),
        WindowInfo(
            hwnd=102,
            title="Jira - Google Chrome",
            exe_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            process_name="chrome.exe",
            is_minimized=True,
            app_user_model_id="Chrome.UserData.Profile1",
        ),
    ]
    focused: list[int] = []
    launched: list[tuple[str, list[str]]] = []

    wm = WindowManager(
        own_pid=9999,
        _window_lister=lambda: list(running),
        _focus_impl=lambda hwnd, _r: (focused.append(hwnd) or True),
        _launch_impl=lambda path, args=None: (launched.append((path, list(args or []))) or True),
    )

    chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    prof_default = AppTarget("Chrome — Cá nhân", chrome_exe, "chrome.exe", ["--profile-directory=Default"], "Cá nhân", "Default")
    prof_work = AppTarget("Chrome — Công việc", chrome_exe, "chrome.exe", ["--profile-directory=Profile 1"], "Công việc", "Profile 1")
    prof_dev = AppTarget("Chrome — Dev", chrome_exe, "chrome.exe", ["--profile-directory=Profile 2"], "Dev", "Profile 2")

    assert wm.focus_or_launch(prof_work) == "focused"
    assert focused == [102]

    assert wm.focus_or_launch(prof_default) == "focused"
    assert focused == [102, 101]

    # Profile 2 is NOT open even though Chrome Default & Profile 1 ARE open -> MUST launch with --profile-directory=Profile 2!
    assert wm.focus_or_launch(prof_dev) == "launched"
    assert launched == [(chrome_exe, ["--profile-directory=Profile 2"])]


def test_config_store_roundtrips_browser_profile_target(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    cfg.bindings.append(
        AppBinding(
            id="b_work",
            name="Work Chrome",
            enabled=True,
            target=AppTarget(
                display_name="Google Chrome — Công việc",
                exe_path=r"C:\Chrome\chrome.exe",
                process_name="chrome.exe",
                launch_args=["--profile-directory=Profile 1"],
                profile_name="Công việc",
                profile_dir="Profile 1",
            ),
            pose=PoseTemplate(hand_mode=HandMode.RIGHT, preset=PresetGesture.ROCK_ON),
        )
    )
    store.save(cfg)
    reloaded = store.load()
    tgt = reloaded.bindings[0].target
    assert tgt.launch_args == ["--profile-directory=Profile 1"]
    assert tgt.profile_name == "Công việc"
    assert tgt.profile_dir == "Profile 1"
