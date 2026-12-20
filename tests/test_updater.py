"""Tests for GitHub Releases online auto-updater."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from gesture_switch.updater import (
    ReleaseInfo,
    check_latest_release,
    extract_and_find_app_root,
    is_dir_writable,
    is_newer_version,
    parse_version,
    select_portable_asset,
    spawn_windows_self_updater,
)


def test_version_parsing_and_comparison():
    assert parse_version("v0.2.1") == (0, 2, 1)
    assert parse_version("0.10.0") == (0, 10, 0)
    assert is_newer_version("v0.2.1", "0.2.0") is True
    assert is_newer_version("v0.10.0", "0.2.9") is True
    assert is_newer_version("v0.2.1", "0.2.1") is False
    assert is_newer_version("v0.1.9", "0.2.0") is False


def test_select_portable_asset_prefers_windows_zip():
    assets = [
        {"name": "source.tar.gz", "browser_download_url": "https://example.com/s.tar.gz", "size": 100},
        {
            "name": "GestureSwitch-v0.3.0-windows.zip",
            "browser_download_url": "https://example.com/gs.zip",
            "size": 123456,
        },
        {"name": "checksums.txt", "browser_download_url": "https://example.com/c.txt", "size": 50},
    ]
    picked = select_portable_asset(assets)
    assert picked is not None
    assert picked["name"] == "GestureSwitch-v0.3.0-windows.zip"


def test_check_latest_release_parses_github_api_json():
    payload = {
        "tag_name": "v0.3.0",
        "body": "Thêm nhiều tính năng mới",
        "html_url": "https://github.com/bangnguyen152/gesture-switch/releases/tag/v0.3.0",
        "assets": [
            {
                "name": "GestureSwitch-v0.3.0-windows.zip",
                "browser_download_url": "https://github.com/bangnguyen152/gesture-switch/releases/download/v0.3.0/GestureSwitch-v0.3.0-windows.zip",
                "size": 52428800,
            }
        ],
    }

    def fake_fetch(_url: str, _timeout: float) -> bytes:
        return json.dumps(payload).encode("utf-8")

    info, err = check_latest_release(
        repo="bangnguyen152/gesture-switch",
        current_version="0.2.1",
        fetcher=fake_fetch,
    )
    assert err is None
    assert isinstance(info, ReleaseInfo)
    assert info.version == "0.3.0"
    assert info.is_newer is True
    assert info.asset_name == "GestureSwitch-v0.3.0-windows.zip"
    assert info.asset_size == 52428800


def test_extract_and_find_app_root_and_rejects_zip_slip(tmp_path: Path):
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("GestureSwitch/GestureSwitch.exe", b"MZ-fake-exe")
        zf.writestr("GestureSwitch/_internal/data.txt", b"ok")

    app_root = extract_and_find_app_root(good_zip, tmp_path / "extracted")
    assert (app_root / "GestureSwitch.exe").exists()
    assert (app_root / "_internal" / "data.txt").read_text(encoding="utf-8") == "ok"

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.txt", b"nope")

    with pytest.raises(ValueError):
        extract_and_find_app_root(bad_zip, tmp_path / "evil_out")


def test_spawn_windows_self_updater_writes_safe_script(tmp_path: Path):
    import subprocess
    import sys

    install_dir = tmp_path / "Phần mềm của tôi" / "Gesture Switch"
    staged_dir = tmp_path / "stage dir" / "GestureSwitch"
    install_dir.mkdir(parents=True)
    staged_dir.mkdir(parents=True)
    (staged_dir / "GestureSwitch.exe").write_bytes(b"new-exe")
    assert is_dir_writable(install_dir) is True

    launched: list[tuple[list[str], dict]] = []

    def fake_popen(cmd, **kwargs):
        launched.append((list(cmd), dict(kwargs)))

    script_path = spawn_windows_self_updater(
        install_dir=install_dir,
        staged_app_dir=staged_dir,
        wait_pid=99999,
        launcher=fake_popen,
        temp_root=tmp_path / "updater_tmp",
    )
    assert script_path.exists()
    raw_bytes = script_path.read_bytes()
    # Must start with UTF-8 BOM for PowerShell 5.1 Vietnamese/Unicode path safety
    assert raw_bytes.startswith(b"\xef\xbb\xbf")

    content = script_path.read_text(encoding="utf-8-sig")
    assert "Wait-Process" in content
    assert "& robocopy.exe $src $dst" in content
    assert "Start-Process -FilePath 'robocopy.exe'" not in content
    assert "Unblock-File" in content
    assert "Copy-Item" in content
    assert str(install_dir.resolve()) in content
    assert str(staged_dir.resolve()) in content

    assert len(launched) == 1
    cmd, kwargs = launched[0]
    assert str(script_path) in cmd
    if sys.platform == "win32":
        flags = kwargs.get("creationflags", 0)
        # Never combine mutually exclusive DETACHED_PROCESS + CREATE_NO_WINDOW
        assert not ((flags & subprocess.DETACHED_PROCESS) and (flags & subprocess.CREATE_NO_WINDOW))


def test_update_dialog_records_staged_dir_and_accepts_cleanly(qtbot, tmp_path: Path):
    from PySide6.QtWidgets import QDialog
    from gesture_switch.ui.update_dialog import UpdateDialog

    release = ReleaseInfo(
        version="9.9.9",
        tag="v9.9.9",
        notes="Test release",
        asset_name="GestureSwitch-v9.9.9-windows.zip",
        download_url="https://example.com/gs.zip",
        asset_size=1024,
        html_url="https://example.com/release",
        is_newer=True,
    )
    dlg = UpdateDialog(cached_release=release)
    qtbot.addWidget(dlg)
    staged = tmp_path / "staged_app"
    staged.mkdir()
    dlg._on_download_finished(staged, None)
    assert dlg.staged_update_dir == staged
    assert dlg.result() == QDialog.DialogCode.Accepted
