"""Discover installed browser profiles (Chrome, Edge, Brave, CocCoc, Vivaldi, Firefox) & match windows."""

from __future__ import annotations

import configparser
import json
import os
from pathlib import Path
import re

from gesture_switch.models import AppTarget

SKIP_PROFILE_DIRS = frozenset({"system profile", "guest profile"})


def _normalize_profile_token(profile_dir: str) -> str:
    return re.sub(r"[^a-z0-9]", "", profile_dir.lower())


def match_aumid_for_profile(aumid: str, profile_dir: str) -> bool:
    """Match Chromium Windows Taskbar AppUserModelID against a specific profile directory.

    Chromium assigns e.g. 'Chrome' / 'Chrome.<hash>' for Default and
    'Chrome.UserData.Profile1' (or 'MSEdge.UserData.Profile2') for non-default profiles.
    """
    if not aumid or not profile_dir:
        return False
    low_aumid = aumid.lower().strip()
    token = _normalize_profile_token(profile_dir)
    if not token:
        return False

    if token == "default":
        if ".userdata." in low_aumid:
            return low_aumid.endswith(".userdata.default")
        # Default profile has no '.UserData.<ProfileX>' suffix
        return True

    return (
        low_aumid.endswith(f".userdata.{token}")
        or f".userdata.{token}." in low_aumid
        or low_aumid.endswith(f".{token}")
    )


def match_title_for_profile(window_title: str, profile_name: str) -> bool:
    """Match profile name inside a browser window title (Edge, Firefox, named Chrome windows)."""
    if not window_title or not profile_name:
        return False
    title_low = window_title.lower()
    prof_low = profile_name.strip().lower()
    if not prof_low:
        return False
    # Check delimited segments like " - Work - ", " - Work", "(Work)", "[Work]"
    patterns = (
        f" - {prof_low} - ",
        f" - {prof_low}",
        f"({prof_low})",
        f"[{prof_low}]",
        f"— {prof_low}",
    )
    return any(pat in title_low for pat in patterns) or title_low.startswith(f"{prof_low} - ")


def discover_chromium_profiles(
    browser_label: str,
    exe_path: Path,
    user_data_dir: Path,
) -> list[AppTarget]:
    """Read `<UserDataDir>/Local State` and return one AppTarget per browser profile."""
    local_state_path = user_data_dir / "Local State"
    if not exe_path.exists() or not local_state_path.exists():
        return []
    try:
        raw = json.loads(local_state_path.read_text(encoding="utf-8"))
        info_cache = raw.get("profile", {}).get("info_cache", {})
        if not isinstance(info_cache, dict):
            return []
    except Exception:
        return []

    targets: list[AppTarget] = []
    for dir_name, meta in info_cache.items():
        if not isinstance(dir_name, str) or not isinstance(meta, dict):
            continue
        if dir_name.strip().lower() in SKIP_PROFILE_DIRS:
            continue
        prof_name = (
            str(meta.get("shortcut_name") or "").strip()
            or str(meta.get("name") or "").strip()
            or str(meta.get("gaia_name") or "").strip()
            or dir_name
        )
        targets.append(
            AppTarget(
                display_name=f"{browser_label} — {prof_name}",
                exe_path=str(exe_path),
                process_name=exe_path.name,
                launch_args=[f"--profile-directory={dir_name}"],
                profile_name=prof_name,
                profile_dir=dir_name,
            )
        )

    targets.sort(key=lambda t: (0 if t.profile_dir == "Default" else 1, t.display_name.lower()))
    return targets


def discover_firefox_profiles(exe_path: Path, firefox_appdata_dir: Path) -> list[AppTarget]:
    """Parse `%APPDATA%/Mozilla/Firefox/profiles.ini` into Firefox profile AppTargets."""
    ini_path = firefox_appdata_dir / "profiles.ini"
    if not exe_path.exists() or not ini_path.exists():
        return []
    parser = configparser.ConfigParser()
    try:
        parser.read(ini_path, encoding="utf-8")
    except Exception:
        return []

    targets: list[AppTarget] = []
    for section in parser.sections():
        if not section.lower().startswith("profile"):
            continue
        name = parser.get(section, "Name", fallback="").strip()
        if not name:
            continue
        targets.append(
            AppTarget(
                display_name=f"Firefox — {name}",
                exe_path=str(exe_path),
                process_name=exe_path.name,
                launch_args=["-P", name],
                profile_name=name,
                profile_dir=name,
            )
        )
    targets.sort(key=lambda t: t.display_name.lower())
    return targets


def _first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def discover_all_browser_profiles() -> list[AppTarget]:
    """Auto-discover installed Chrome, Edge, Brave, CocCoc, Vivaldi, and Firefox profiles on Windows."""
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    roaming_app = Path(os.environ.get("APPDATA", ""))
    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    pf86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))

    chromium_specs = [
        (
            "Google Chrome",
            [
                pf / "Google" / "Chrome" / "Application" / "chrome.exe",
                pf86 / "Google" / "Chrome" / "Application" / "chrome.exe",
                local_app / "Google" / "Chrome" / "Application" / "chrome.exe",
            ],
            local_app / "Google" / "Chrome" / "User Data",
        ),
        (
            "Microsoft Edge",
            [
                pf86 / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                pf / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            ],
            local_app / "Microsoft" / "Edge" / "User Data",
        ),
        (
            "Brave",
            [
                pf / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                pf86 / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                local_app / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
            ],
            local_app / "BraveSoftware" / "Brave-Browser" / "User Data",
        ),
        (
            "Cốc Cốc",
            [
                pf / "CocCoc" / "Browser" / "Application" / "browser.exe",
                pf86 / "CocCoc" / "Browser" / "Application" / "browser.exe",
                local_app / "CocCoc" / "Browser" / "Application" / "browser.exe",
            ],
            local_app / "CocCoc" / "Browser" / "User Data",
        ),
        (
            "Vivaldi",
            [
                local_app / "Vivaldi" / "Application" / "vivaldi.exe",
                pf / "Vivaldi" / "Application" / "vivaldi.exe",
            ],
            local_app / "Vivaldi" / "User Data",
        ),
    ]

    results: list[AppTarget] = []
    for label, exe_candidates, user_data in chromium_specs:
        exe = _first_existing(exe_candidates)
        if exe is not None and user_data.exists():
            results.extend(discover_chromium_profiles(label, exe, user_data))

    ff_exe = _first_existing(
        [
            pf / "Mozilla Firefox" / "firefox.exe",
            pf86 / "Mozilla Firefox" / "firefox.exe",
        ]
    )
    ff_dir = roaming_app / "Mozilla" / "Firefox"
    if ff_exe is not None and ff_dir.exists():
        results.extend(discover_firefox_profiles(ff_exe, ff_dir))

    return results
