"""Modal dialogs for recording custom 1-hand/2-hand static poses and custom swipe motions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import uuid

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
)

from gesture_switch.gestures.features import palm_center
from gesture_switch.gestures.motion_matcher import build_motion_template
from gesture_switch.gestures.pose_matcher import build_pose_template
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    DetectedHand,
    HandFrame,
    HandMode,
    MotionTemplate,
    PoseTemplate,
    SwitchAction,
)
from gesture_switch.ui.preview_widget import CameraPreviewWidget
from gesture_switch.windows.window_manager import target_from_file_path


def _matching_hands_for_mode(
    hand_frame: HandFrame, mode: HandMode
) -> list[DetectedHand]:
    if mode == HandMode.BOTH:
        left = next((h for h in hand_frame.hands if h.handedness == "Left"), None)
        right = next((h for h in hand_frame.hands if h.handedness == "Right"), None)
        return [left, right] if left is not None and right is not None else []
    if mode == HandMode.LEFT:
        return [h for h in hand_frame.hands if h.handedness == "Left"]
    if mode == HandMode.RIGHT:
        return [h for h in hand_frame.hands if h.handedness == "Right"]
    return list(hand_frame.hands)

HAND_MODE_CHOICES = [
    ("1 tay bất kỳ (trái hoặc phải)", HandMode.EITHER),
    ("Chỉ tay trái", HandMode.LEFT),
    ("Chỉ tay phải", HandMode.RIGHT),
    ("Phối hợp cả 2 tay cùng lúc", HandMode.BOTH),
]

DIALOG_DARK_QSS = """
QDialog { background-color: #131722; color: #e2e8f0; font-family: 'Segoe UI'; }
QLabel { color: #e2e8f0; }
QLineEdit, QComboBox, QListWidget {
    background-color: #1c2233; color: #f8fafc; border: 1px solid #2e3852;
    border-radius: 6px; padding: 6px;
}
QTabWidget::pane { border: 1px solid #2e3852; border-radius: 6px; background: #181d2c; }
QTabBar::tab { background: #1c2233; color: #94a3b8; padding: 6px 12px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background: #26314a; color: #f8fafc; }
QPushButton {
    background-color: #2563eb; color: #ffffff; border: none;
    border-radius: 7px; padding: 7px 14px; font-weight: 600;
}
QPushButton:hover { background-color: #3b82f6; }
QPushButton:disabled { background-color: #334155; color: #94a3b8; }
QPushButton[secondary="true"] { background-color: #273045; color: #e2e8f0; }
QPushButton[secondary="true"]:hover { background-color: #33415c; }
QProgressBar {
    background-color: #1c2233; border: 1px solid #2e3852; border-radius: 6px;
    text-align: center; color: #f8fafc; height: 18px;
}
QProgressBar::chunk { background-color: #34d399; border-radius: 5px; }
"""


class PoseRecorderDialog(QDialog):
    """Record a 1-hand or 2-hand static pose and bind it to a classic Win32 app."""

    def __init__(
        self,
        running_apps: list[AppTarget],
        start_menu_apps: list[AppTarget],
        existing_bindings: list[AppBinding],
        on_live_trigger_pause: Callable[[bool], None],
        initial_binding: AppBinding | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ghi nhớ cử chỉ mở ứng dụng")
        self.setMinimumSize(780, 520)
        self.setStyleSheet(DIALOG_DARK_QSS)

        self._existing_bindings = [
            b
            for b in existing_bindings
            if initial_binding is None or b.id != initial_binding.id
        ]
        self._on_live_trigger_pause = on_live_trigger_pause
        self._paused_live = False
        self._initial_binding = initial_binding
        self._selected_target: AppTarget | None = (
            initial_binding.target if initial_binding else None
        )
        self._recorded_pose: PoseTemplate | None = (
            initial_binding.pose if initial_binding else None
        )

        self._phase: str = "idle"  # "idle" | "countdown" | "capturing"
        self._countdown_left = 0
        self._captured_frames: list[HandFrame] = []
        self._target_frames = 25

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_countdown_tick)

        self._build_ui(running_apps, start_menu_apps, initial_binding)

    def _build_ui(
        self,
        running_apps: list[AppTarget],
        start_menu_apps: list[AppTarget],
        initial: AppBinding | None,
    ) -> None:
        root = QHBoxLayout(self)
        root.setSpacing(14)

        # Left column: App picker + metadata
        left = QVBoxLayout()
        left.addWidget(QLabel("1. Chọn ứng dụng Win32 (.exe / .lnk):"))

        tabs = QTabWidget()
        self._running_list = QListWidget()
        for app in running_apps:
            item = QListWidgetItem(f"{app.display_name}  ({app.process_name})")
            item.setData(Qt.ItemDataRole.UserRole, app)
            self._running_list.addItem(item)
        self._running_list.itemClicked.connect(self._on_app_item_clicked)
        tabs.addTab(self._running_list, "Đang mở")

        self._start_list = QListWidget()
        for app in start_menu_apps:
            item = QListWidgetItem(f"{app.display_name}  ({app.process_name})")
            item.setData(Qt.ItemDataRole.UserRole, app)
            self._start_list.addItem(item)
        self._start_list.itemClicked.connect(self._on_app_item_clicked)
        tabs.addTab(self._start_list, "Start Menu")

        browse_btn = QPushButton("Duyệt file .exe / .lnk...")
        browse_btn.setProperty("secondary", True)
        browse_btn.clicked.connect(self._browse_exe)

        left.addWidget(tabs, 1)
        left.addWidget(browse_btn)

        self._selected_app_label = QLabel(
            f"Đã chọn: {self._selected_target.display_name} ({self._selected_target.exe_path})"
            if self._selected_target
            else "Chưa chọn ứng dụng"
        )
        self._selected_app_label.setWordWrap(True)
        left.addWidget(self._selected_app_label)

        left.addWidget(QLabel("2. Tên cử chỉ:"))
        self._name_edit = QLineEdit(initial.name if initial else "")
        self._name_edit.setPlaceholderText("Ví dụ: Chữ V mở Chrome")
        left.addWidget(self._name_edit)

        left.addWidget(QLabel("3. Chế độ tay:"))
        self._hand_mode_combo = QComboBox()
        for label, mode in HAND_MODE_CHOICES:
            self._hand_mode_combo.addItem(label, mode.value)
        if initial:
            idx = next(
                (i for i, (_, m) in enumerate(HAND_MODE_CHOICES) if m == initial.pose.hand_mode),
                0,
            )
            self._hand_mode_combo.setCurrentIndex(idx)
        left.addWidget(self._hand_mode_combo)

        root.addLayout(left, 1)

        # Right column: Live camera + pose recorder
        right = QVBoxLayout()
        right.addWidget(QLabel("4. Giơ dáng tay trước camera và giữ yên ~1.5 giây:"))
        self._preview = CameraPreviewWidget()
        right.addWidget(self._preview, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, self._target_frames)
        self._progress.setValue(0)
        right.addWidget(self._progress)

        self._status_label = QLabel(
            "Đã có mẫu cử chỉ — bạn có thể bấm Ghi lại để thay đổi."
            if self._recorded_pose
            else "Bấm 'Bắt đầu ghi mẫu', giữ yên dáng tay bạn muốn."
        )
        self._status_label.setWordWrap(True)
        right.addWidget(self._status_label)

        rec_row = QHBoxLayout()
        self._record_btn = QPushButton("Bắt đầu ghi mẫu")
        self._record_btn.clicked.connect(self._start_recording)
        rec_row.addWidget(self._record_btn)
        right.addLayout(rec_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Hủy")
        cancel_btn.setProperty("secondary", True)
        cancel_btn.clicked.connect(self.reject)
        self._save_btn = QPushButton("Lưu cử chỉ")
        self._save_btn.setEnabled(self._recorded_pose is not None and self._selected_target is not None)
        self._save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._save_btn)
        right.addLayout(btn_row)

        root.addLayout(right, 1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._paused_live:
            self._paused_live = True
            self._on_live_trigger_pause(False)

    def _restore_live(self) -> None:
        self._timer.stop()
        if self._paused_live:
            self._paused_live = False
            self._on_live_trigger_pause(True)

    def done(self, result: int) -> None:
        self._restore_live()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._restore_live()
        super().closeEvent(event)

    def _on_app_item_clicked(self, item: QListWidgetItem) -> None:
        target = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(target, AppTarget):
            self._set_target(target)

    def _browse_exe(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ứng dụng (.exe hoặc .lnk)",
            "",
            "Ứng dụng Windows (*.exe *.lnk)",
        )
        if not file_path:
            return
        self._set_target(target_from_file_path(file_path))

    def _set_target(self, target: AppTarget) -> None:
        self._selected_target = target
        self._selected_app_label.setText(
            f"Đã chọn: {target.display_name} ({target.exe_path})"
        )
        if not self._name_edit.text().strip():
            self._name_edit.setText(f"Mở {target.display_name}")
        self._refresh_save_enabled()

    def _refresh_save_enabled(self) -> None:
        self._save_btn.setEnabled(
            self._recorded_pose is not None and self._selected_target is not None
        )

    def _start_recording(self) -> None:
        self._captured_frames.clear()
        self._progress.setValue(0)
        self._phase = "countdown"
        self._countdown_left = 3
        self._record_btn.setEnabled(False)
        self._status_label.setText("Chuẩn bị giữ dáng tay trong 3...")
        self._timer.start(700)

    def _on_countdown_tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self._status_label.setText(f"Chuẩn bị giữ dáng tay trong {self._countdown_left}...")
        else:
            self._timer.stop()
            self._phase = "capturing"
            self._status_label.setText("Đang ghi mẫu — hãy giữ yên dáng tay!")

    def on_camera_frame(self, bgr: np.ndarray, hand_frame: HandFrame) -> None:
        status = self._status_label.text()
        self._preview.update_frame(bgr, hand_frame, status_text=status)
        if self._phase != "capturing":
            return

        mode = HandMode(self._hand_mode_combo.currentData())
        if not _matching_hands_for_mode(hand_frame, mode):
            return

        self._captured_frames.append(hand_frame)
        self._progress.setValue(min(len(self._captured_frames), self._target_frames))
        if len(self._captured_frames) >= self._target_frames:
            self._finish_capture()

    def _finish_capture(self) -> None:
        self._phase = "idle"
        self._record_btn.setEnabled(True)
        mode = HandMode(self._hand_mode_combo.currentData())
        res = build_pose_template(self._captured_frames, mode, self._existing_bindings)
        if not res.stable or res.template is None:
            self._status_label.setText(res.error or "Ghi mẫu thất bại, hãy thử lại.")
            return

        if res.collisions:
            top = res.collisions[0]
            answer = QMessageBox.warning(
                self,
                "Cảnh báo cử chỉ gần giống",
                f"Dáng tay này khá giống cử chỉ '{top.existing_name}' ({top.similarity * 100:.0f}%), "
                "có thể bị nhận nhầm.\n\nBạn vẫn muốn giữ mẫu này chứ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._status_label.setText("Hãy thử ghi một dáng tay khác biệt hơn.")
                return

        self._recorded_pose = res.template
        self._status_label.setText("Đã ghi nhớ dáng tay thành công! Bấm 'Lưu cử chỉ' để hoàn tất.")
        self._refresh_save_enabled()

    def _on_save(self) -> None:
        if self._selected_target is None or self._recorded_pose is None:
            return
        self.accept()

    def result_binding(self) -> AppBinding | None:
        if self.result() != QDialog.DialogCode.Accepted:
            return None
        if self._selected_target is None or self._recorded_pose is None:
            return None
        name = self._name_edit.text().strip() or f"Mở {self._selected_target.display_name}"
        bid = self._initial_binding.id if self._initial_binding else uuid.uuid4().hex[:10]
        enabled = self._initial_binding.enabled if self._initial_binding else True
        return AppBinding(
            id=bid,
            name=name,
            enabled=enabled,
            target=self._selected_target,
            pose=self._recorded_pose,
        )


class MotionRecorderDialog(QDialog):
    """Record 3 demos of a custom dynamic swipe motion for switch_left or switch_right."""

    def __init__(
        self,
        action: SwitchAction,
        opposite_template: MotionTemplate | None,
        on_live_trigger_pause: Callable[[bool], None],
        initial_mode: HandMode = HandMode.EITHER,
        parent=None,
    ) -> None:
        super().__init__(parent)
        title_action = (
            "Sang app bên trái"
            if action == SwitchAction.SWITCH_LEFT
            else "Sang app bên phải"
        )
        self.setWindowTitle(f"Ghi động tác gạt tùy chỉnh — {title_action}")
        self.setMinimumSize(540, 480)
        self.setStyleSheet(DIALOG_DARK_QSS)

        self._action = action
        self._opposite = opposite_template
        self._on_live_trigger_pause = on_live_trigger_pause
        self._paused_live = False

        self._phase: str = "idle"  # "idle" | "countdown" | "capturing"
        self._countdown_left = 0
        self._demo_index = 0
        self._total_demos = 3
        self._current_clip: list[HandFrame] = []
        self._trail: list[tuple[float, float]] = []
        self._demo_clips: list[list[HandFrame]] = []
        self._result_template: MotionTemplate | None = None
        self._capture_frames_target = 22

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_countdown_tick)

        self._build_ui(title_action, initial_mode)

    def _build_ui(self, title_action: str, initial_mode: HandMode) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        layout.addWidget(
            QLabel(
                f"Động tác cho hành động: <b>{title_action}</b> (ghi 3 lần gạt ngắn liên tiếp)"
            )
        )

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Chế độ tay:"))
        self._hand_mode_combo = QComboBox()
        for label, mode in HAND_MODE_CHOICES:
            self._hand_mode_combo.addItem(label, mode.value)
        idx = next(
            (i for i, (_, m) in enumerate(HAND_MODE_CHOICES) if m == initial_mode), 0
        )
        self._hand_mode_combo.setCurrentIndex(idx)
        mode_row.addWidget(self._hand_mode_combo, 1)
        layout.addLayout(mode_row)

        self._preview = CameraPreviewWidget()
        layout.addWidget(self._preview, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, self._total_demos)
        self._progress.setValue(0)
        self._progress.setFormat("Đã ghi %v / 3 lần")
        layout.addWidget(self._progress)

        self._status_label = QLabel(
            "Bấm 'Ghi 3 lần động tác' rồi thực hiện động tác gạt tay của bạn khi có tín hiệu."
        )
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        row = QHBoxLayout()
        self._record_btn = QPushButton("Ghi 3 lần động tác")
        self._record_btn.clicked.connect(self._start_sequence)
        row.addWidget(self._record_btn)
        row.addStretch(1)

        cancel_btn = QPushButton("Hủy")
        cancel_btn.setProperty("secondary", True)
        cancel_btn.clicked.connect(self.reject)
        self._save_btn = QPushButton("Lưu động tác")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self.accept)
        row.addWidget(cancel_btn)
        row.addWidget(self._save_btn)
        layout.addLayout(row)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._paused_live:
            self._paused_live = True
            self._on_live_trigger_pause(False)

    def _restore_live(self) -> None:
        self._timer.stop()
        if self._paused_live:
            self._paused_live = False
            self._on_live_trigger_pause(True)

    def done(self, result: int) -> None:
        self._restore_live()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._restore_live()
        super().closeEvent(event)

    def _start_sequence(self) -> None:
        self._demo_clips.clear()
        self._result_template = None
        self._save_btn.setEnabled(False)
        self._demo_index = 0
        self._progress.setValue(0)
        self._record_btn.setEnabled(False)
        self._begin_demo_countdown()

    def _begin_demo_countdown(self) -> None:
        self._current_clip = []
        self._trail = []
        self._phase = "countdown"
        self._countdown_left = 2
        self._status_label.setText(
            f"Lần {self._demo_index + 1}/{self._total_demos} — chuẩn bị trong 2..."
        )
        self._timer.start(650)

    def _on_countdown_tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self._status_label.setText(
                f"Lần {self._demo_index + 1}/{self._total_demos} — chuẩn bị trong {self._countdown_left}..."
            )
        else:
            self._timer.stop()
            self._phase = "capturing"
            self._status_label.setText(
                f"Lần {self._demo_index + 1}/{self._total_demos} — GẠT NGAY!"
            )

    def on_camera_frame(self, bgr: np.ndarray, hand_frame: HandFrame) -> None:
        self._preview.update_frame(
            bgr,
            hand_frame,
            status_text=self._status_label.text(),
            trail_points=self._trail if self._phase == "capturing" else None,
        )
        if self._phase != "capturing":
            return

        mode = HandMode(self._hand_mode_combo.currentData())
        matched = _matching_hands_for_mode(hand_frame, mode)
        if matched:
            self._current_clip.append(hand_frame)
            if mode == HandMode.BOTH and len(matched) == 2:
                lx, ly = palm_center(matched[0].landmarks)
                rx, ry = palm_center(matched[1].landmarks)
                self._trail.append((0.5 * (lx + rx), 0.5 * (ly + ry)))
            else:
                cx, cy = palm_center(matched[0].landmarks)
                self._trail.append((cx, cy))

        if len(self._current_clip) >= self._capture_frames_target:
            self._demo_clips.append(list(self._current_clip))
            self._demo_index += 1
            self._progress.setValue(self._demo_index)
            if self._demo_index < self._total_demos:
                self._begin_demo_countdown()
            else:
                self._finish_sequence()

    def _finish_sequence(self) -> None:
        self._phase = "idle"
        self._record_btn.setEnabled(True)
        mode = HandMode(self._hand_mode_combo.currentData())
        res = build_motion_template(
            self._action, mode, self._demo_clips, opposite_template=self._opposite
        )
        if res.template is None:
            self._status_label.setText(res.error or "Chưa ghi được động tác rõ ràng, hãy thử lại.")
            return

        if res.collision_warning:
            answer = QMessageBox.warning(
                self,
                "Cảnh báo động tác giống nhau",
                f"{res.collision_warning}\n\nBạn vẫn muốn giữ động tác này chứ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._status_label.setText("Hãy bấm 'Ghi 3 lần động tác' để ghi lại rõ hơn.")
                return

        self._result_template = res.template
        self._save_btn.setEnabled(True)
        self._status_label.setText("Đã ghi xong động tác gạt tùy chỉnh! Bấm 'Lưu động tác' để áp dụng.")

    def result_template(self) -> MotionTemplate | None:
        if self.result() != QDialog.DialogCode.Accepted:
            return None
        return self._result_template
