"""Download and cache MediaPipe hand_landmarker.task model locally."""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MIN_VALID_BYTES = 1_000_000


def default_model_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "GestureSwitch" / "models" / "hand_landmarker.task"
    return Path.home() / ".gesture_switch" / "models" / "hand_landmarker.task"


def ensure_hand_landmarker_model(
    path: Path | None = None,
    url: str = MODEL_URL,
) -> Path:
    """Return path to cached hand_landmarker.task, downloading once if missing."""
    target = path or default_model_path()
    if target.exists() and target.stat().st_size >= MIN_VALID_BYTES:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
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
