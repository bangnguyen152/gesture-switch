"""Application entrypoint with single-instance Windows mutex and model readiness."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from gesture_switch.app import GestureSwitchApp
from gesture_switch.vision.model_downloader import ensure_hand_landmarker_model

ERROR_ALREADY_EXISTS = 183
MUTEX_NAME = "Local\\GestureSwitchSingleInstanceMutex"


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
    if sys.platform != "win32":
        return 1
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return None
    if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return int(handle)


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

    try:
        try:
            ensure_hand_landmarker_model()
        except Exception as exc:
            QMessageBox.critical(
                None,
                "Không tải được model nhận diện tay",
                f"Cần kết nối mạng lần đầu để tải tệp hand_landmarker.task (~7.8 MB).\n\nChi tiết: {exc}",
            )
            return 1

        start_minimized = "--minimized" in sys.argv
        controller = GestureSwitchApp()
        controller.start(show_settings=not start_minimized)
        return qt_app.exec()
    finally:
        if sys.platform == "win32" and mutex:
            ctypes.windll.kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
