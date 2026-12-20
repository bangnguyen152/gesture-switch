"""GitHub Releases online auto-updater for GestureSwitch Portable."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

from PySide6.QtCore import QThread, Signal

from gesture_switch import GITHUB_REPO, __version__


@dataclass(frozen=True, slots=True)
class ReleaseInfo:
    version: str
    tag: str
    notes: str
    asset_name: str
    download_url: str
    asset_size: int
    html_url: str
    is_newer: bool


def parse_version(raw: str) -> tuple[int, ...]:
    """Parse version strings like 'v0.2.1' or '0.10.0-beta' into comparable int tuples."""
    cleaned = raw.strip().lstrip("vV")
    nums = [int(m) for m in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(remote_tag: str, current_version: str = __version__) -> bool:
    r = parse_version(remote_tag)
    c = parse_version(current_version)
    n = max(len(r), len(c))
    r_pad = r + (0,) * (n - len(r))
    c_pad = c + (0,) * (n - len(c))
    return r_pad > c_pad


def select_portable_asset(assets: Sequence[dict]) -> dict | None:
    """Pick the best Windows portable ZIP asset from a GitHub release's assets list."""
    zips = [a for a in assets if str(a.get("name", "")).lower().endswith(".zip")]
    if not zips:
        return None
    for asset in zips:
        name = str(asset.get("name", "")).lower()
        if "windows" in name or "win" in name or "gestureswitch" in name:
            return asset
    return zips[0]


def _default_fetch_bytes(url: str, timeout_sec: float) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"GestureSwitch/{__version__}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read()


def check_latest_release(
    repo: str = GITHUB_REPO,
    current_version: str = __version__,
    timeout_sec: float = 10.0,
    fetcher: Callable[[str, float], bytes] = _default_fetch_bytes,
) -> tuple[ReleaseInfo | None, str | None]:
    """Query GitHub Releases API for the latest release; returns (ReleaseInfo, error_msg)."""
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    try:
        raw = fetcher(api_url, timeout_sec)
        data = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None, "Chưa có bản phát hành nào trên GitHub."
        if exc.code == 403:
            return None, "GitHub tạm giới hạn lượt kiểm tra. Hãy thử lại sau vài phút."
        return None, f"Lỗi máy chủ GitHub (HTTP {exc.code})."
    except Exception as exc:
        return None, f"Không thể kết nối GitHub để kiểm tra cập nhật: {exc}"

    tag = str(data.get("tag_name") or "").strip()
    if not tag:
        return None, "Phản hồi bản phát hành không hợp lệ."

    asset = select_portable_asset(data.get("assets") or [])
    info = ReleaseInfo(
        version=tag.lstrip("vV"),
        tag=tag,
        notes=str(data.get("body") or "").strip(),
        asset_name=str(asset.get("name", "")) if asset else "",
        download_url=str(asset.get("browser_download_url", "")) if asset else "",
        asset_size=int(asset.get("size", 0)) if asset else 0,
        html_url=str(data.get("html_url") or f"https://github.com/{repo}/releases"),
        is_newer=is_newer_version(tag, current_version),
    )
    return info, None


def download_release_zip(
    url: str,
    dest_zip: Path,
    expected_size: int = 0,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    timeout_sec: float = 30.0,
) -> Path:
    """Stream-download a release ZIP atomically with progress and cancel support."""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_zip.with_suffix(".zip.part")
    req = urllib.request.Request(url, headers={"User-Agent": f"GestureSwitch/{__version__}"})

    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            total = int(resp.headers.get("Content-Length") or expected_size or 0)
            with open(part_path, "wb") as out:
                while True:
                    if cancel_check is not None and cancel_check():
                        raise RuntimeError("Đã hủy tải xuống.")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        on_progress(downloaded, total)
        os.replace(part_path, dest_zip)
        return dest_zip
    except Exception:
        try:
            if part_path.exists():
                part_path.unlink()
        except OSError:
            pass
        raise


def extract_and_find_app_root(
    zip_path: Path,
    extract_dir: Path,
    exe_name: str = "GestureSwitch.exe",
) -> Path:
    """Safely extract release ZIP (blocking Zip Slip) and locate folder containing GestureSwitch.exe."""
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest_path = (root_resolved / member.filename).resolve()
            if not str(dest_path).startswith(str(root_resolved)):
                raise ValueError(f"Unsafe ZIP entry blocked: {member.filename}")
        zf.extractall(root_resolved)

    if (root_resolved / exe_name).is_file():
        return root_resolved
    for candidate in root_resolved.rglob(exe_name):
        if candidate.is_file():
            return candidate.parent
    raise FileNotFoundError(f"Không tìm thấy {exe_name} trong gói cập nhật.")


def is_dir_writable(directory: Path) -> bool:
    """Return True if the current user can create/replace files in directory."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".gs_write_probe_{os.getpid()}.tmp"
        probe.write_bytes(b"ok")
        probe.unlink()
        return True
    except OSError:
        return False


def spawn_windows_self_updater(
    install_dir: Path,
    staged_app_dir: Path,
    exe_name: str = "GestureSwitch.exe",
    wait_pid: int | None = None,
    relaunch_args: Sequence[str] = (),
    launcher: Callable[..., object] = subprocess.Popen,
    temp_root: Path | None = None,
) -> Path:
    """Write a UTF-8-BOM PowerShell updater safe for spaces/Unicode paths and spawn it detached."""
    work_dir = temp_root or (Path(tempfile.gettempdir()) / "GestureSwitch_update")
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / "apply_update.ps1"
    log_path = work_dir / "update.log"

    src_str = str(staged_app_dir.resolve()).replace("'", "''")
    dst_str = str(install_dir.resolve()).replace("'", "''")
    exe_str = str((install_dir.resolve() / exe_name)).replace("'", "''")
    log_str = str(log_path.resolve()).replace("'", "''")
    stage_parent = str(staged_app_dir.resolve().parent).replace("'", "''")
    pid_val = int(wait_pid if wait_pid is not None else os.getpid())
    args_ps = ", ".join("'" + a.replace("'", "''") + "'" for a in relaunch_args)
    start_cmd = (
        f"Start-Process -FilePath $exe -ArgumentList @({args_ps}) -WorkingDirectory $dst -PassThru -ErrorAction Stop"
        if args_ps
        else "Start-Process -FilePath $exe -WorkingDirectory $dst -PassThru -ErrorAction Stop"
    )

    script = f"""$ErrorActionPreference = 'Continue'
$log = '{log_str}'
function Log([string]$msg) {{
    try {{ Add-Content -LiteralPath $log -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] " + $msg) -Encoding UTF8 }} catch {{}}
}}
Log "Start update for PID {pid_val}"

$pidToWait = {pid_val}
try {{
    $proc = Get-Process -Id $pidToWait -ErrorAction SilentlyContinue
    if ($proc) {{
        Wait-Process -Id $pidToWait -Timeout 25 -ErrorAction SilentlyContinue
    }}
}} catch {{}}
Start-Sleep -Milliseconds 500

$src = '{src_str}'
$dst = '{dst_str}'
$exe = '{exe_str}'

# Remove Zone.Identifier marks on downloaded files so Windows Defender does not stall relaunch
try {{
    Get-ChildItem -LiteralPath $src -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
}} catch {{}}

$copied = $false
for ($attempt = 1; $attempt -le 6; $attempt++) {{
    & robocopy.exe $src $dst /E /IS /IT /R:3 /W:1 /NFL /NDL /NJH /NJS | Out-Null
    $rc = $LASTEXITCODE
    Log "robocopy attempt $attempt exit=$rc"
    if ($rc -lt 8) {{
        $copied = $true
        break
    }}
    Start-Sleep -Milliseconds 700
}}

if (-not $copied) {{
    Log "Fallback to Copy-Item"
    try {{
        Copy-Item -Path (Join-Path $src '*') -Destination $dst -Recurse -Force -ErrorAction Stop
        $copied = $true
    }} catch {{
        Log ("Copy-Item failed: " + $_.Exception.Message)
    }}
}}

$launched = $false
for ($tryLaunch = 1; $tryLaunch -le 3; $tryLaunch++) {{
    if (Test-Path -LiteralPath $exe) {{
        try {{
            $started = {start_cmd}
            if ($started) {{
                Log "Relaunched $exe (PID $($started.Id))"
                $launched = $true
                break
            }}
        }} catch {{
            Log ("Relaunch attempt $tryLaunch failed: " + $_.Exception.Message)
        }}
    }} else {{
        Log "EXE missing at $exe on attempt $tryLaunch"
    }}
    Start-Sleep -Seconds 2
}}

if ($launched) {{
    Start-Sleep -Seconds 2
    Remove-Item -LiteralPath '{stage_parent}' -Recurse -Force -ErrorAction SilentlyContinue
}}
"""
    # UTF-8 with BOM is required so Windows PowerShell 5.1 reads Vietnamese/Unicode paths accurately
    script_path.write_text(script, encoding="utf-8-sig")

    flags = 0
    if sys.platform == "win32":
        # Never combine DETACHED_PROCESS with CREATE_NO_WINDOW (mutually exclusive on Win32)
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        str(script_path),
    ]
    launcher(cmd, creationflags=flags, close_fds=True)
    return script_path


class UpdateCheckWorker(QThread):
    finished_check = Signal(object, object)  # (ReleaseInfo | None, error_str | None)

    def __init__(self, repo: str = GITHUB_REPO, current_version: str = __version__, parent=None) -> None:
        super().__init__(parent)
        self._repo = repo
        self._current_version = current_version

    def run(self) -> None:
        info, err = check_latest_release(self._repo, self._current_version)
        self.finished_check.emit(info, err)


class UpdateDownloadWorker(QThread):
    progress = Signal(int, int)  # downloaded_bytes, total_bytes
    stage_changed = Signal(str)
    finished_download = Signal(object, object)  # (Path staged_app_dir | None, error_str | None)

    def __init__(self, release: ReleaseInfo, parent=None) -> None:
        super().__init__(parent)
        self._release = release
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        if not self._release.download_url:
            self.finished_download.emit(None, "Bản phát hành chưa có gói Windows (.zip).")
            return
        try:
            work_root = Path(tempfile.gettempdir()) / "GestureSwitch_update" / f"stage_{self._release.version}"
            zip_path = work_root / (self._release.asset_name or "update.zip")
            extract_dir = work_root / "extracted"

            self.stage_changed.emit(f"Đang tải phiên bản v{self._release.version}...")
            download_release_zip(
                url=self._release.download_url,
                dest_zip=zip_path,
                expected_size=self._release.asset_size,
                on_progress=lambda d, t: self.progress.emit(d, t),
                cancel_check=lambda: self._cancelled,
            )
            self.stage_changed.emit("Đang giải nén và kiểm tra gói cập nhật...")
            staged_root = extract_and_find_app_root(zip_path, extract_dir)
            try:
                zip_path.unlink()
            except OSError:
                pass
            self.finished_download.emit(staged_root, None)
        except Exception as exc:
            self.finished_download.emit(None, str(exc))
