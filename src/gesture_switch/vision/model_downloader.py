"""Download and cache MediaPipe hand_landmarker.task model locally."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import sys
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MIN_VALID_BYTES = 1_000_000
DEFAULT_TIMEOUT_SEC = 30.0


def bundled_model_path() -> Path | None:
    """Locate a hand_landmarker.task bundled inside a portable PyInstaller build, if present."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "models" / "hand_landmarker.task")
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "models" / "hand_landmarker.task")
    for c in candidates:
        if c.exists() and c.stat().st_size >= MIN_VALID_BYTES:
            return c
    return None


def default_model_path() -> Path:
    bundled = bundled_model_path()
    if bundled is not None:
        return bundled
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "GestureSwitch" / "models" / "hand_landmarker.task"
    return Path.home() / ".gesture_switch" / "models" / "hand_landmarker.task"


def is_model_cached(path: Path | None = None) -> bool:
    target = path or default_model_path()
    return target.exists() and target.stat().st_size >= MIN_VALID_BYTES


def ensure_hand_landmarker_model(
    path: Path | None = None,
    url: str = MODEL_URL,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Return path to cached hand_landmarker.task, streaming with timeout if missing."""
    target = path or default_model_path()
    if is_model_cached(target):
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".task.tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        on_progress(downloaded, total)
        if not tmp.exists() or tmp.stat().st_size < MIN_VALID_BYTES:
            raise RuntimeError("Downloaded hand_landmarker.task appears incomplete.")
        os.replace(tmp, target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return target
