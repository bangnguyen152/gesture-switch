"""Build a lean, fast-launching Portable Windows executable (dist/GestureSwitch/GestureSwitch.exe)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
ICON_PATH = ASSETS_DIR / "app_icon.ico"
BUNDLED_MODEL_DIR = ASSETS_DIR / "models"
BUNDLED_MODEL_PATH = BUNDLED_MODEL_DIR / "hand_landmarker.task"


def generate_app_icon(ico_path: Path) -> Path:
    """Create a sleek multi-resolution obsidian + cyan/emerald Windows .ico icon."""
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Obsidian rounded squircle base
    draw.rounded_rectangle([12, 12, 244, 244], radius=58, fill=(10, 14, 24, 255))
    draw.rounded_rectangle(
        [14, 14, 242, 242], radius=56, outline=(56, 189, 248, 175), width=5
    )

    # Soft inner glow ring
    draw.ellipse([48, 48, 208, 208], fill=(16, 40, 62, 180))
    draw.ellipse([66, 66, 190, 190], outline=(52, 211, 153, 220), width=8)

    # Dynamic Island pill + glowing dot emblem
    draw.rounded_rectangle([74, 108, 182, 148], radius=20, fill=(6, 8, 13, 255))
    draw.ellipse([88, 118, 108, 138], fill=(52, 211, 153, 255))
    draw.rounded_rectangle([118, 122, 166, 134], radius=6, fill=(56, 189, 248, 255))

    img.save(
        ico_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    return ico_path


def prepare_model_for_bundle() -> Path | None:
    """Copy cached hand_landmarker.task if present locally so portable EXE works offline."""
    if BUNDLED_MODEL_PATH.exists() and BUNDLED_MODEL_PATH.stat().st_size > 1_000_000:
        return BUNDLED_MODEL_PATH
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        cached = Path(local_app) / "GestureSwitch" / "models" / "hand_landmarker.task"
        try:
            if cached.exists() and cached.stat().st_size > 1_000_000:
                BUNDLED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, BUNDLED_MODEL_PATH)
                return BUNDLED_MODEL_PATH
        except OSError:
            pass
    return None


def _is_dist_locked(dist_dir: Path) -> bool:
    target = dist_dir / "GestureSwitch"
    if not target.exists():
        return False
    for probe in (
        target / "GestureSwitch.exe",
        target / "_internal" / "cv2" / "cv2.pyd",
        target / "_internal" / "python312.dll",
    ):
        if probe.exists():
            try:
                with open(probe, "r+b"):
                    pass
            except OSError:
                return True
    return False


def _pick_dist_dir() -> Path:
    override = os.environ.get("GESTURESWITCH_DIST_DIR", "").strip()
    if override:
        return Path(override).resolve()
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from gesture_switch import __version__ as ver
    except Exception:
        ver = "latest"
    for name in (f"dist-v{ver}", "dist", "dist-portable", f"dist-v{ver}-new"):
        cand = ROOT / name
        if not _is_dist_locked(cand):
            return cand
    return ROOT / f"dist-v{ver}-alt"


def main() -> int:
    icon = generate_app_icon(ICON_PATH)
    model = prepare_model_for_bundle()
    dist_dir = _pick_dist_dir()

    entry = ROOT / "src" / "gesture_switch" / "main.py"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(dist_dir),
        "--onedir",
        "--windowed",
        "--name",
        "GestureSwitch",
        "--icon",
        str(icon),
        "--paths",
        str(ROOT / "src"),
        "--collect-all",
        "mediapipe",
        "--hidden-import",
        "win32com.propsys.propsys",
        "--hidden-import",
        "win32com.propsys.pscon",
        "--hidden-import",
        "win32com.client",
        "--hidden-import",
        "pythoncom",
        "--hidden-import",
        "PySide6.QtMultimedia",
        # Strip massive unused optional Qt / plotting modules to keep portable build lean & fast
        "--exclude-module",
        "PySide6.QtWebEngineCore",
        "--exclude-module",
        "PySide6.QtWebEngineWidgets",
        "--exclude-module",
        "PySide6.QtWebEngineQuick",
        "--exclude-module",
        "PySide6.QtPdf",
        "--exclude-module",
        "PySide6.QtPdfWidgets",
        "--exclude-module",
        "PySide6.Qt3DCore",
        "--exclude-module",
        "PySide6.Qt3DRender",
        "--exclude-module",
        "PySide6.QtQuick",
        "--exclude-module",
        "PySide6.QtQml",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "pytest",
    ]
    if model is not None:
        cmd.extend(["--add-data", f"{model};models"])
        print(f"[build] Bundling offline model: {model}")
    else:
        print("[build] Note: hand_landmarker.task not cached locally; EXE will auto-download once on first run.")

    cmd.append(str(entry))
    print("[build] Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        return res.returncode

    out_exe = dist_dir / "GestureSwitch" / "GestureSwitch.exe"
    print(f"[build] SUCCESS -> {out_exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
