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
    install_dir = tmp_path / "install"
    staged_dir = tmp_path / "staged"
    install_dir.mkdir()
    staged_dir.mkdir()
    (staged_dir / "GestureSwitch.exe").write_bytes(b"new-exe")

    launched_cmds: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        launched_cmds.append(list(cmd))

    script_path = spawn_windows_self_updater(
        install_dir=install_dir,
        staged_app_dir=staged_dir,
        wait_pid=99999,
        launcher=fake_popen,
        temp_root=tmp_path / "updater_tmp",
    )
    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "Wait-Process" in content or "Get-Process" in content
    assert str(install_dir.resolve()) in content
    assert str(staged_dir.resolve()) in content
    assert len(launched_cmds) == 1
    assert str(script_path) in launched_cmds[0]
