"""In-app GitHub Releases online update dialog with live download progress."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sys
import webbrowser

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from gesture_switch import GITHUB_REPO, __version__
from gesture_switch.updater import (
    ReleaseInfo,
    UpdateCheckWorker,
    UpdateDownloadWorker,
    is_dir_writable,
)

UPDATE_DIALOG_QSS = """
QDialog { background-color: #0f1524; color: #e2e8f0; font-family: 'Segoe UI'; }
QLabel { color: #e2e8f0; }
QPlainTextEdit {
    background-color: #161e31; color: #cbd5e1; border: 1px solid #2b3650;
    border-radius: 9px; padding: 8px; font-size: 9.5pt;
}
QProgressBar {
    background-color: #161e31; border: 1px solid #2b3650; border-radius: 7px;
    text-align: center; color: #f8fafc; height: 22px; font-weight: 600;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0ea5e9, stop:1 #10b981);
    border-radius: 6px;
}
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563eb, stop:1 #0284c7);
    color: #ffffff; border: none; border-radius: 8px; padding: 8px 16px; font-weight: 600;
}
QPushButton:hover { background: #38bdf8; }
QPushButton:disabled { background: #334155; color: #94a3b8; }
QPushButton[secondary="true"] {
    background-color: #222c44; color: #e2e8f0; border: 1px solid #334155;
}
QPushButton[secondary="true"]:hover { background-color: #31405f; }
"""


class UpdateDialog(QDialog):
    def __init__(
        self,
        on_apply_update: Callable[[Path], None] | None = None,
        cached_release: ReleaseInfo | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cập nhật phần mềm Online — GestureSwitch")
        self.setMinimumSize(520, 380)
        self.setStyleSheet(UPDATE_DIALOG_QSS)

        self._on_apply_update = on_apply_update
        self.staged_update_dir: Path | None = None
        self._release: ReleaseInfo | None = cached_release
        self._check_worker: UpdateCheckWorker | None = None
        self._dl_worker: UpdateDownloadWorker | None = None

        self._build_ui()
        if cached_release is not None:
            self._show_release(cached_release)
        else:
            self._start_check()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel(f"⬆️  Cập nhật GestureSwitch Online")
        title.setStyleSheet("font-size: 13pt; font-weight: 800; color: #f8fafc;")
        layout.addWidget(title)

        self._ver_label = QLabel(
            f"Phiên bản hiện tại: <b>v{__version__}</b>  •  Kho: <code>{GITHUB_REPO}</code>"
        )
        self._ver_label.setStyleSheet("color: #94a3b8; font-size: 9.5pt;")
        layout.addWidget(self._ver_label)

        self._status_label = QLabel("Đang kiểm tra bản phát hành mới nhất trên GitHub...")
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet("font-weight: 600; color: #7dd3fc;")
        layout.addWidget(self._status_label)

        self._notes_box = QPlainTextEdit()
        self._notes_box.setReadOnly(True)
        self._notes_box.setPlaceholderText("Thông tin thay đổi của phiên bản mới sẽ hiển thị tại đây.")
        layout.addWidget(self._notes_box, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._open_web_btn = QPushButton("🌐 Xem trên GitHub")
        self._open_web_btn.setProperty("secondary", True)
        self._open_web_btn.clicked.connect(self._open_release_page)
        btn_row.addWidget(self._open_web_btn)

        self._recheck_btn = QPushButton("🔄 Kiểm tra lại")
        self._recheck_btn.setProperty("secondary", True)
        self._recheck_btn.clicked.connect(self._start_check)
        btn_row.addWidget(self._recheck_btn)

        btn_row.addStretch(1)

        self._update_btn = QPushButton("⬇️ Tải & Cập nhật tự động")
        self._update_btn.setEnabled(False)
        self._update_btn.clicked.connect(self._start_download)
        btn_row.addWidget(self._update_btn)

        self._close_btn = QPushButton("Đóng")
        self._close_btn.setProperty("secondary", True)
        self._close_btn.clicked.connect(self._on_close_clicked)
        btn_row.addWidget(self._close_btn)
        layout.addLayout(btn_row)

    def _start_check(self) -> None:
        if self._check_worker is not None and self._check_worker.isRunning():
            return
        self._recheck_btn.setEnabled(False)
        self._update_btn.setEnabled(False)
        self._status_label.setStyleSheet("font-weight: 600; color: #7dd3fc;")
        self._status_label.setText("⏳ Đang kết nối GitHub để kiểm tra phiên bản mới...")

        self._check_worker = UpdateCheckWorker(parent=self)
        self._check_worker.finished_check.connect(self._on_check_finished)
        self._check_worker.start()

    def _on_check_finished(self, info: ReleaseInfo | None, err: str | None) -> None:
        self._recheck_btn.setEnabled(True)
        if err is not None or info is None:
            self._status_label.setStyleSheet("font-weight: 600; color: #fbbf24;")
            self._status_label.setText(f"⚠️ {err or 'Không kiểm tra được phiên bản mới.'}")
            return
        self._release = info
        self._show_release(info)

    def _show_release(self, info: ReleaseInfo) -> None:
        size_mb = f" ({info.asset_size / (1024 * 1024):.1f} MB)" if info.asset_size > 0 else ""
        if info.is_newer:
            self._status_label.setStyleSheet("font-weight: 700; color: #34d399;")
            self._status_label.setText(
                f"✨ Đã có bản mới v{info.version}{size_mb}! Cấu hình cử chỉ của bạn sẽ được giữ nguyên."
            )
            self._update_btn.setEnabled(bool(info.download_url))
            if not info.download_url:
                self._status_label.setText(
                    f"✨ Đã có bản v{info.version} (GitHub đang đóng gói file Windows, đợi ~2 phút rồi bấm Kiểm tra lại)."
                )
        else:
            self._status_label.setStyleSheet("font-weight: 600; color: #6ee7b7;")
            self._status_label.setText(
                f"✅ Bạn đang dùng phiên bản mới nhất (v{__version__} — mới nhất trên GitHub: v{info.version})."
            )
            self._update_btn.setEnabled(False)

        self._notes_box.setPlainText(
            info.notes or f"Phiên bản {info.tag}\nGói tải về: {info.asset_name or 'Đang chuẩn bị...'}"
        )

    def _start_download(self) -> None:
        if self._release is None or not self._release.download_url:
            return
        if not getattr(sys, "frozen", False):
            answer = QMessageBox.information(
                self,
                "Đang chạy từ mã nguồn",
                "Bạn đang chạy GestureSwitch trực tiếp từ mã nguồn Python (không phải bản Portable .exe).\n\n"
                "Bấm OK để mở trang GitHub Releases tải bản Portable mới nhất, hoặc chạy 'git pull' trong thư mục dự án.",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Ok:
                self._open_release_page()
            return

        install_dir = Path(sys.executable).resolve().parent
        if not is_dir_writable(install_dir):
            QMessageBox.warning(
                self,
                "Thư mục không có quyền ghi",
                f"Không thể tự ghi đè file trong thư mục:\n{install_dir}\n\n"
                "Hãy di chuyển thư mục GestureSwitch ra ngoài Desktop/Documents (hoặc chạy bằng quyền Administrator), "
                "hoặc tải bản mới trực tiếp từ GitHub.",
            )
            return

        self._update_btn.setEnabled(False)
        self._recheck_btn.setEnabled(False)
        self._close_btn.setText("Hủy tải")
        self._progress.setVisible(True)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)

        self._dl_worker = UpdateDownloadWorker(self._release, parent=self)
        self._dl_worker.stage_changed.connect(self._status_label.setText)
        self._dl_worker.progress.connect(self._on_download_progress)
        self._dl_worker.finished_download.connect(self._on_download_finished)
        self._dl_worker.start()

    def _on_download_progress(self, downloaded: int, total: int) -> None:
        if total > 0:
            pct = min(100, int(downloaded * 100 / total))
            self._progress.setRange(0, 100)
            self._progress.setValue(pct)
            self._progress.setFormat(
                f"{pct}%  ({downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB)"
            )
        else:
            self._progress.setRange(0, 0)

    def _on_download_finished(self, staged_dir: Path | None, err: str | None) -> None:
        self._close_btn.setText("Đóng")
        if err is not None or staged_dir is None:
            self._recheck_btn.setEnabled(True)
            self._update_btn.setEnabled(self._release is not None and self._release.is_newer)
            self._progress.setVisible(False)
            self._status_label.setStyleSheet("font-weight: 600; color: #f87171;")
            self._status_label.setText(f"❌ Tải cập nhật thất bại: {err}")
            return

        self._progress.setValue(100)
        self._status_label.setStyleSheet("font-weight: 700; color: #34d399;")
        self._status_label.setText("🚀 Đã tải xong! Đang áp dụng bản mới và tự khởi động lại...")
        self.staged_update_dir = staged_dir
        self.accept()

    def _open_release_page(self) -> None:
        url = (
            self._release.html_url
            if self._release is not None
            else f"https://github.com/{GITHUB_REPO}/releases"
        )
        webbrowser.open(url)

    def _on_close_clicked(self) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            return
        self.reject()

    def closeEvent(self, event) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            self._dl_worker.wait(2000)
        super().closeEvent(event)
