"""Application entrypoint with single-instance Windows mutex and model readiness."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

from gesture_switch.app import GestureSwitchApp
from gesture_switch.vision.model_downloader import (
    ensure_hand_landmarker_model,
    is_model_cached,
)

ERROR_ALREADY_EXISTS = 183
MUTEX_NAME = "Local\\GestureSwitchSingleInstanceMutex"

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None
if _kernel32 is not None:
    _kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel32.CreateMutexW.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


def _configure_env() -> None:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app and "MPLCONFIGDIR" not in os.environ:
        mpl_dir = Path(local_app) / "GestureSwitch" / "mpl"
        try:
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)
        except OSError:
            pass


def _acquire_single_instance_mutex() -> int | None:
    if sys.platform != "win32" or _kernel32 is None:
        return 1
    handle = _kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return None
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        _kernel32.CloseHandle(handle)
        return None
    return int(handle)


def _ensure_model_with_progress(qt_app: QApplication) -> bool:
    if is_model_cached():
        return True
    progress = QProgressDialog(
        "Đang tải model nhận diện 2 tay (~7.8 MB) cho lần chạy đầu tiên...",
        None,
        0,
        100,
    )
    progress.setWindowTitle("GestureSwitch")
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setCancelButton(None)
    progress.setMinimumDuration(0)
    progress.setValue(0)
    progress.show()
    qt_app.processEvents()

    def _on_progress(downloaded: int, total: int) -> None:
        if total > 0:
            progress.setValue(min(100, int(downloaded * 100 / total)))
        qt_app.processEvents()

    try:
        ensure_hand_landmarker_model(on_progress=_on_progress)
        progress.setValue(100)
        return True
    except Exception as exc:
        QMessageBox.critical(
            None,
            "Không tải được model nhận diện tay",
            f"Cần kết nối mạng lần đầu để tải tệp hand_landmarker.task (~7.8 MB).\n\nChi tiết: {exc}",
        )
        return False
    finally:
        progress.close()


def main() -> int:
    _configure_env()
    qt_app = QApplication(sys.argv)
    qt_app.setQuitOnLastWindowClosed(False)
    qt_app.setApplicationName("GestureSwitch")

    mutex = _acquire_single_instance_mutex()
    if mutex is None:
        QMessageBox.information(
            None,
            "GestureSwitch đang chạy",
            "GestureSwitch đã đang chạy dưới khay hệ thống (System Tray).",
        )
        return 0

    mutex_holder: list[int | None] = [mutex]

    def _release_mutex() -> None:
        h = mutex_holder[0]
        if h is not None:
            mutex_holder[0] = None
            if sys.platform == "win32" and _kernel32 is not None:
                _kernel32.CloseHandle(wintypes.HANDLE(h))

    try:
        if not _ensure_model_with_progress(qt_app):
            return 1

        start_minimized = "--minimized" in sys.argv
        controller = GestureSwitchApp(on_release_mutex=_release_mutex)
        controller.start(show_settings=not start_minimized)
        return qt_app.exec()
    finally:
        _release_mutex()


if __name__ == "__main__":
    raise SystemExit(main())
