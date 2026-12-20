"""Modal dialogs with 1-click 3D Preset Gesture picker (live highlighted) and custom 3D recorder."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import uuid

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gesture_switch.gestures.pose_matcher import (
    build_pose_template,
    compare_pose_templates,
)
from gesture_switch.gestures.preset_gestures import (
    PRESET_META,
    classify_preset_gesture,
    preset_display_label,
)
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    DetectedHand,
    HandFrame,
    HandMode,
    PoseTemplate,
    PresetGesture,
    SwitchAction,
    SwitchPoseBinding,
    SystemActionKind,
)
from gesture_switch.ui.preview_widget import CameraPreviewWidget
from gesture_switch.windows.system_actions import (
    SYSTEM_ACTION_META,
    parse_shortcut_combo,
    system_action_display_label,
)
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
QTabBar::tab { background: #1c2233; color: #94a3b8; padding: 7px 12px; border-top-left-radius: 6px; border-top-right-radius: 6px; font-weight: 600; }
QTabBar::tab:selected { background: #26314a; color: #f8fafc; }
QPushButton {
    background-color: #2563eb; color: #ffffff; border: none;
    border-radius: 7px; padding: 7px 14px; font-weight: 600;
}
QPushButton:hover { background-color: #3b82f6; }
QPushButton:disabled { background-color: #334155; color: #94a3b8; }
QPushButton[secondary="true"] { background-color: #273045; color: #e2e8f0; }
QPushButton[secondary="true"]:hover { background-color: #33415c; }
QPushButton[presetTile="true"] {
    background-color: #1c2336; color: #e2e8f0; border: 1.5px solid #2d3752;
    border-radius: 9px; padding: 8px 10px; text-align: left; font-weight: 600;
}
QPushButton[presetTile="true"]:hover { background-color: #25304a; border-color: #3b82f6; }
QPushButton[presetSelected="true"] {
    background-color: #1e3a8a; color: #ffffff; border: 2px solid #38bdf8;
}
QPushButton[presetLive="true"] {
    border: 2px solid #34d399; background-color: #13382e;
}
QPushButton[presetUsed="true"] {
    border: 1.5px solid #b45309; background-color: #241e18; color: #fde68a;
}
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { width: 8px; background: transparent; }
QScrollBar::handle:vertical { background: #334155; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QProgressBar {
    background-color: #1c2233; border: 1px solid #2e3852; border-radius: 6px;
    text-align: center; color: #f8fafc; height: 18px;
}
QProgressBar::chunk { background-color: #34d399; border-radius: 5px; }
"""


def _collect_used_presets(
    existing_bindings: Sequence[AppBinding],
    extra_named_poses: Sequence[tuple[str, PoseTemplate | None]],
) -> dict[PresetGesture, str]:
    used: dict[PresetGesture, str] = {}
    for label, pose in extra_named_poses:
        if pose is not None and pose.preset is not None and pose.preset not in used:
            used[pose.preset] = label
    for b in existing_bindings:
        if b.pose.preset is not None and b.pose.preset not in used:
            used[b.pose.preset] = b.name
    return used


class PresetGridWidget(QWidget):
    """Scrollable 2x10 clickable grid of 20 iconic 3D gestures with live highlight & used badges."""

    def __init__(
        self,
        on_selected: Callable[[PresetGesture], None],
        initial_preset: PresetGesture | None = None,
        used_presets: dict[PresetGesture, str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._on_selected = on_selected
        self._selected: PresetGesture | None = initial_preset
        self._live_detected: PresetGesture | None = None
        self._used_presets: dict[PresetGesture, str] = dict(used_presets or {})
        self._buttons: dict[PresetGesture, QPushButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(4, 4, 6, 4)
        grid.setSpacing(7)

        for idx, meta in enumerate(PRESET_META):
            used_by = self._used_presets.get(meta.preset)
            if used_by:
                short_used = used_by if len(used_by) <= 22 else f"{used_by[:20]}…"
                text = f"{meta.emoji}  {meta.name}\n     {meta.hint}\n     • Đang dùng: {short_used}"
            else:
                text = f"{meta.emoji}  {meta.name}\n     {meta.hint}"
            btn = QPushButton(text)
            btn.setProperty("presetTile", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, p=meta.preset: self.select_preset(p))
            self._buttons[meta.preset] = btn
            grid.addWidget(btn, idx // 2, idx % 2)

        scroll.setWidget(content)
        outer.addWidget(scroll)
        self._refresh_styles()

    @property
    def selected_preset(self) -> PresetGesture | None:
        return self._selected

    def select_preset(self, preset: PresetGesture) -> None:
        self._selected = preset
        self._refresh_styles()
        self._on_selected(preset)

    def set_live_detected(self, preset: PresetGesture | None) -> None:
        if preset == self._live_detected:
            return
        self._live_detected = preset
        self._refresh_styles()

    def _refresh_styles(self) -> None:
        for preset, btn in self._buttons.items():
            is_sel = preset == self._selected
            is_live = preset == self._live_detected and not is_sel
            is_used = preset in self._used_presets and not is_sel and not is_live
            btn.setProperty("presetSelected", is_sel)
            btn.setProperty("presetLive", is_live)
            btn.setProperty("presetUsed", is_used)
            btn.style().unpolish(btn)
            btn.style().polish(btn)


def _check_preset_collision(
    candidate: PoseTemplate,
    existing_bindings: Sequence[AppBinding],
    extra_named_poses: Sequence[tuple[str, PoseTemplate | None]],
) -> str | None:
    for b in existing_bindings:
        if compare_pose_templates(candidate, b.pose) >= 0.86:
            return b.name
    for label, pose in extra_named_poses:
        if pose is not None and compare_pose_templates(candidate, pose) >= 0.86:
            return label
    return None


class PoseRecorderDialog(QDialog):
    """Assign a 1-click 3D preset gesture OR record a custom 3D pose for a Win32 app."""

    def __init__(
        self,
        running_apps: list[AppTarget],
        start_menu_apps: list[AppTarget],
        existing_bindings: list[AppBinding],
        on_live_trigger_pause: Callable[[bool], None],
        initial_binding: AppBinding | None = None,
        extra_named_poses: Sequence[tuple[str, PoseTemplate | None]] = (),
        browser_profiles: list[AppTarget] | None = None,
        roi_enabled: bool = False,
        detection_roi: Sequence[float] = (0.15, 0.10, 0.85, 0.85),
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Gán cử chỉ mở ứng dụng / Lệnh nhanh")
        self.setMinimumSize(920, 600)
        self.setStyleSheet(DIALOG_DARK_QSS)

        self._existing_bindings = [
            b
            for b in existing_bindings
            if initial_binding is None or b.id != initial_binding.id
        ]
        self._extra_named_poses = list(extra_named_poses)
        self._roi_enabled = bool(roi_enabled)
        self._detection_roi = list(detection_roi)
        self._on_live_trigger_pause = on_live_trigger_pause
        self._paused_live = False
        self._initial_binding = initial_binding
        self._selected_target: AppTarget | None = (
            initial_binding.target if initial_binding else None
        )
        self._recorded_pose: PoseTemplate | None = (
            initial_binding.pose
            if (initial_binding and initial_binding.pose.preset is None)
            else None
        )
        self._initial_preset: PresetGesture | None = (
            initial_binding.pose.preset if initial_binding else None
        )

        self._phase: str = "idle"
        self._countdown_left = 0
        self._captured_frames: list[HandFrame] = []
        self._target_frames = 22

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_countdown_tick)

        self._build_ui(
            running_apps,
            start_menu_apps,
            list(browser_profiles or []),
            initial_binding,
        )

    def _build_ui(
        self,
        running_apps: list[AppTarget],
        start_menu_apps: list[AppTarget],
        browser_profiles: list[AppTarget],
        initial: AppBinding | None,
    ) -> None:
        root = QHBoxLayout(self)
        root.setSpacing(14)

        # Left column: App picker + Name + Hand Mode
        left = QVBoxLayout()
        left.addWidget(QLabel("1. Chọn Ứng dụng, Profile trình duyệt hoặc Lệnh nhanh:"))

        tabs = QTabWidget()
        self._running_list = QListWidget()
        for app in running_apps:
            item = QListWidgetItem(f"{app.display_name}  ({app.process_name})")
            item.setData(Qt.ItemDataRole.UserRole, app)
            self._running_list.addItem(item)
        self._running_list.itemClicked.connect(self._on_app_item_clicked)
        tabs.addTab(self._running_list, "Đang mở")

        self._profiles_list = QListWidget()
        if browser_profiles:
            for prof in browser_profiles:
                suffix = f" ({prof.profile_dir})" if prof.profile_dir else ""
                item = QListWidgetItem(f"🌐 {prof.display_name}{suffix}")
                item.setData(Qt.ItemDataRole.UserRole, prof)
                self._profiles_list.addItem(item)
        else:
            empty_item = QListWidgetItem("Không tìm thấy profile Chrome / Edge / Brave / Cốc Cốc / Firefox")
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            self._profiles_list.addItem(empty_item)
        self._profiles_list.itemClicked.connect(self._on_app_item_clicked)
        tabs.addTab(self._profiles_list, "🌐 Profile")

        # Tab 2: System Commands & Custom Hotkeys
        sys_page = QWidget()
        sys_layout = QVBoxLayout(sys_page)
        sys_layout.setContentsMargins(6, 6, 6, 6)
        sys_layout.setSpacing(6)
        self._sys_list = QListWidget()
        for meta in SYSTEM_ACTION_META:
            target = AppTarget(
                display_name=f"{meta.emoji} {meta.label}",
                exe_path="",
                process_name="Lệnh hệ thống",
                system_action=meta.kind,
            )
            item = QListWidgetItem(f"{meta.emoji}  {meta.label}  —  {meta.hint}")
            item.setData(Qt.ItemDataRole.UserRole, target)
            self._sys_list.addItem(item)
        self._sys_list.itemClicked.connect(self._on_app_item_clicked)
        sys_layout.addWidget(self._sys_list, 1)

        hk_row = QHBoxLayout()
        self._custom_hotkey_edit = QLineEdit()
        self._custom_hotkey_edit.setPlaceholderText("Phím tắt tùy chọn (vd: Ctrl+Shift+M, Win+V)")
        if (
            self._selected_target
            and self._selected_target.system_action == SystemActionKind.CUSTOM_HOTKEY
        ):
            self._custom_hotkey_edit.setText(self._selected_target.custom_hotkey)
        hk_btn = QPushButton("Gán phím tắt")
        hk_btn.setProperty("secondary", True)
        hk_btn.clicked.connect(self._apply_custom_hotkey)
        hk_row.addWidget(self._custom_hotkey_edit, 1)
        hk_row.addWidget(hk_btn)
        sys_layout.addLayout(hk_row)
        tabs.addTab(sys_page, "⚡ Lệnh nhanh")

        self._start_list = QListWidget()
        for app in start_menu_apps:
            item = QListWidgetItem(f"{app.display_name}  ({app.process_name})")
            item.setData(Qt.ItemDataRole.UserRole, app)
            self._start_list.addItem(item)
        self._start_list.itemClicked.connect(self._on_app_item_clicked)
        tabs.addTab(self._start_list, "Start Menu")

        if self._selected_target and self._selected_target.system_action is not None:
            tabs.setCurrentIndex(2)

        browse_btn = QPushButton("Duyệt file .exe / .lnk...")
        browse_btn.setProperty("secondary", True)
        browse_btn.clicked.connect(self._browse_exe)

        left.addWidget(tabs, 1)
        left.addWidget(browse_btn)

        self._selected_app_label = QLabel(
            self._format_selected_target(self._selected_target)
            if self._selected_target
            else "Chưa chọn ứng dụng hoặc lệnh"
        )
        self._selected_app_label.setWordWrap(True)
        left.addWidget(self._selected_app_label)

        left.addWidget(QLabel("2. Tên cử chỉ:"))
        self._name_edit = QLineEdit(initial.name if initial else "")
        self._name_edit.setPlaceholderText("Ví dụ: Rock mở Chrome")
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

        root.addLayout(left, 5)

        # Right column: 2-tab gesture selector (1-Click Preset vs Custom 3D)
        right = QVBoxLayout()
        right.addWidget(QLabel("4. Chọn cử chỉ chuẩn (dễ nhận nhất) hoặc tự ghi dáng 3D:"))

        self._mode_tabs = QTabWidget()

        # Tab 0: 1-Click 3D Presets
        preset_page = QWidget()
        preset_layout = QVBoxLayout(preset_page)
        preset_layout.setSpacing(6)
        hint_lbl = QLabel("Giơ tay trước camera để xem ô sáng xanh trực tiếp, rồi bấm chọn 1 cử chỉ:")
        hint_lbl.setStyleSheet("color: #94a3b8; font-size: 9pt;")
        hint_lbl.setWordWrap(True)
        preset_layout.addWidget(hint_lbl)

        used_presets = _collect_used_presets(self._existing_bindings, self._extra_named_poses)
        self._preset_grid = PresetGridWidget(
            on_selected=self._on_preset_selected,
            initial_preset=self._initial_preset,
            used_presets=used_presets,
        )
        preset_layout.addWidget(self._preset_grid, 1)

        self._live_preset_label = QLabel("Camera đang thấy: —")
        self._live_preset_label.setStyleSheet("color: #34d399; font-weight: 600;")
        preset_layout.addWidget(self._live_preset_label)

        self._mode_tabs.addTab(preset_page, "⚡ 20 Cử chỉ chuẩn (Nhạy nhất)")

        # Tab 1: Custom 3D Pose Recorder
        custom_page = QWidget()
        custom_layout = QVBoxLayout(custom_page)
        self._preview = CameraPreviewWidget()
        self._preview.set_roi(self._roi_enabled, self._detection_roi, editable=False)
        custom_layout.addWidget(self._preview, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, self._target_frames)
        self._progress.setValue(0)
        custom_layout.addWidget(self._progress)

        self._status_label = QLabel(
            "Đã có mẫu 3D riêng — bấm Ghi lại nếu muốn thay đổi."
            if self._recorded_pose
            else "Bấm 'Bắt đầu ghi mẫu 3D', giữ dáng tay (có thể xoay nhẹ cổ tay trái–phải)."
        )
        self._status_label.setWordWrap(True)
        custom_layout.addWidget(self._status_label)

        self._record_btn = QPushButton("Bắt đầu ghi mẫu 3D")
        self._record_btn.clicked.connect(self._start_recording)
        custom_layout.addWidget(self._record_btn)

        self._mode_tabs.addTab(custom_page, "🎯 Tự ghi dáng 3D riêng")
        if self._recorded_pose is not None and self._initial_preset is None:
            self._mode_tabs.setCurrentIndex(1)
        self._mode_tabs.currentChanged.connect(lambda _i: self._refresh_save_enabled())

        right.addWidget(self._mode_tabs, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Hủy")
        cancel_btn.setProperty("secondary", True)
        cancel_btn.clicked.connect(self.reject)
        self._save_btn = QPushButton("Lưu cử chỉ")
        self._save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._save_btn)
        right.addLayout(btn_row)

        root.addLayout(right, 6)
        self._refresh_save_enabled()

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

    @staticmethod
    def _format_selected_target(target: AppTarget) -> str:
        if target.system_action is not None:
            return f"Đã chọn lệnh: {system_action_display_label(target.system_action, target.custom_hotkey)}"
        extra = f"  [Profile: {target.profile_name}]" if target.profile_name else ""
        return f"Đã chọn: {target.display_name}{extra}\n{target.exe_path}"

    def _apply_custom_hotkey(self) -> None:
        raw = self._custom_hotkey_edit.text().strip()
        if not raw or parse_shortcut_combo(raw) is None:
            QMessageBox.warning(
                self,
                "Phím tắt chưa hợp lệ",
                "Hãy nhập tổ hợp phím hợp lệ, ví dụ: Ctrl+Shift+M, Alt+F4, Win+V hoặc F11.",
            )
            return
        self._set_target(
            AppTarget(
                display_name=f"⌨️ Phím tắt: {raw}",
                exe_path="",
                process_name="Phím tắt",
                system_action=SystemActionKind.CUSTOM_HOTKEY,
                custom_hotkey=raw,
            )
        )

    def _set_target(self, target: AppTarget) -> None:
        self._selected_target = target
        self._selected_app_label.setText(self._format_selected_target(target))
        if not self._name_edit.text().strip():
            default_name = (
                target.display_name
                if target.system_action is not None
                else f"Mở {target.display_name}"
            )
            self._name_edit.setText(default_name)
        self._refresh_save_enabled()

    def _on_preset_selected(self, preset: PresetGesture) -> None:
        if self._selected_target and not self._name_edit.text().strip():
            self._name_edit.setText(f"{preset_display_label(preset)} → {self._selected_target.display_name}")
        self._refresh_save_enabled()

    def _active_pose(self) -> PoseTemplate | None:
        if self._mode_tabs.currentIndex() == 0:
            p = self._preset_grid.selected_preset
            if p is None:
                return None
            return PoseTemplate(
                hand_mode=HandMode(self._hand_mode_combo.currentData()),
                space="world_3d",
                preset=p,
            )
        return self._recorded_pose

    def _refresh_save_enabled(self) -> None:
        self._save_btn.setEnabled(
            self._active_pose() is not None and self._selected_target is not None
        )

    def _start_recording(self) -> None:
        self._captured_frames.clear()
        self._progress.setValue(0)
        self._phase = "countdown"
        self._countdown_left = 3
        self._record_btn.setEnabled(False)
        self._status_label.setText("Chuẩn bị giữ dáng tay trong 3...")
        self._timer.start(650)

    def _on_countdown_tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self._status_label.setText(f"Chuẩn bị giữ dáng tay trong {self._countdown_left}...")
        else:
            self._timer.stop()
            self._phase = "capturing"
            self._status_label.setText("Đang ghi mẫu 3D — giữ dáng tay ổn định!")

    def on_camera_frame(self, rgb: np.ndarray, hand_frame: HandFrame) -> None:
        self._preview.update_frame(rgb, hand_frame, status_text=self._status_label.text())

        # Live preset feedback on Tab 0
        mode = HandMode(self._hand_mode_combo.currentData())
        matched_hands = _matching_hands_for_mode(hand_frame, mode)
        detected: PresetGesture | None = None
        if mode == HandMode.BOTH and len(matched_hands) == 2:
            p_l, _ = classify_preset_gesture(matched_hands[0])
            p_r, _ = classify_preset_gesture(matched_hands[1])
            detected = p_l if (p_l is not None and p_l == p_r) else None
        elif matched_hands:
            detected, _ = classify_preset_gesture(matched_hands[0])

        self._preset_grid.set_live_detected(detected)
        self._live_preset_label.setText(
            f"Camera đang thấy: {preset_display_label(detected)}"
            if detected is not None
            else "Camera đang thấy: —"
        )

        if self._phase != "capturing" or not matched_hands:
            return

        self._captured_frames.append(hand_frame)
        self._progress.setValue(min(len(self._captured_frames), self._target_frames))
        if len(self._captured_frames) >= self._target_frames:
            self._finish_capture()

    def _finish_capture(self) -> None:
        self._phase = "idle"
        self._record_btn.setEnabled(True)
        mode = HandMode(self._hand_mode_combo.currentData())
        res = build_pose_template(
            self._captured_frames,
            mode,
            self._existing_bindings,
            extra_named_poses=self._extra_named_poses,
        )
        if not res.stable or res.template is None:
            self._status_label.setText(res.error or "Ghi mẫu thất bại, hãy thử lại.")
            return

        if res.collisions:
            top = res.collisions[0]
            answer = QMessageBox.warning(
                self,
                "Cảnh báo cử chỉ gần giống",
                f"Dáng tay này khá giống '{top.existing_name}' ({top.similarity * 100:.0f}%), "
                "có thể bị nhận nhầm.\n\nBạn vẫn muốn giữ mẫu này chứ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._status_label.setText("Hãy thử ghi một dáng tay khác biệt hơn.")
                return

        self._recorded_pose = res.template
        self._status_label.setText("Đã ghi nhớ dáng tay 3D thành công! Bấm 'Lưu cử chỉ' để hoàn tất.")
        self._refresh_save_enabled()

    def _on_save(self) -> None:
        pose = self._active_pose()
        if self._selected_target is None or pose is None:
            return
        if pose.preset is not None:
            conflict = _check_preset_collision(
                pose, self._existing_bindings, self._extra_named_poses
            )
            if conflict is not None:
                answer = QMessageBox.warning(
                    self,
                    "Trùng cử chỉ chuẩn",
                    f"Cử chỉ {preset_display_label(pose.preset)} (cùng chế độ tay) đã được gán cho '{conflict}'.\n\n"
                    "Bạn có muốn đổi sang tay khác (Trái/Phải) hoặc chọn cử chỉ khác không?\n"
                    "(Bấm Yes để vẫn lưu trùng)",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
        self.accept()

    def result_binding(self) -> AppBinding | None:
        if self.result() != QDialog.DialogCode.Accepted:
            return None
        pose = self._active_pose()
        if self._selected_target is None or pose is None:
            return None
        name = self._name_edit.text().strip() or f"Mở {self._selected_target.display_name}"
        bid = self._initial_binding.id if self._initial_binding else uuid.uuid4().hex[:10]
        enabled = self._initial_binding.enabled if self._initial_binding else True
        return AppBinding(
            id=bid,
            name=name,
            enabled=enabled,
            target=self._selected_target,
            pose=pose,
        )


class SwitchPoseRecorderDialog(QDialog):
    """Choose a 1-click 3D preset OR record a custom 3D pose for Switch Left / Switch Right."""

    def __init__(
        self,
        action: SwitchAction,
        existing_bindings: list[AppBinding],
        extra_named_poses: Sequence[tuple[str, PoseTemplate | None]],
        on_live_trigger_pause: Callable[[bool], None],
        initial_pose: SwitchPoseBinding | None = None,
        roi_enabled: bool = False,
        detection_roi: Sequence[float] = (0.15, 0.10, 0.85, 0.85),
        parent=None,
    ) -> None:
        super().__init__(parent)
        title_action = (
            "Sang app bên trái (←)"
            if action == SwitchAction.SWITCH_LEFT
            else "Sang app bên phải (→)"
        )
        self.setWindowTitle(f"Cử chỉ chuyển app — {title_action}")
        self.setMinimumSize(620, 560)
        self.setStyleSheet(DIALOG_DARK_QSS)

        self._action = action
        self._existing_bindings = list(existing_bindings)
        self._extra_named_poses = list(extra_named_poses)
        self._roi_enabled = bool(roi_enabled)
        self._detection_roi = list(detection_roi)
        self._on_live_trigger_pause = on_live_trigger_pause
        self._paused_live = False
        self._recorded_pose: PoseTemplate | None = (
            initial_pose.pose
            if (initial_pose and initial_pose.pose and initial_pose.pose.preset is None)
            else None
        )
        self._initial_preset: PresetGesture | None = (
            initial_pose.pose.preset if (initial_pose and initial_pose.pose) else None
        )

        self._phase: str = "idle"
        self._countdown_left = 0
        self._captured_frames: list[HandFrame] = []
        self._target_frames = 22

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_countdown_tick)

        default_mode = (
            HandMode.LEFT if action == SwitchAction.SWITCH_LEFT else HandMode.RIGHT
        )
        initial_mode = (
            initial_pose.pose.hand_mode
            if initial_pose and initial_pose.pose
            else default_mode
        )
        self._build_ui(title_action, initial_mode)

    def _build_ui(self, title_action: str, initial_mode: HandMode) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        layout.addWidget(
            QLabel(
                f"Cử chỉ cho: <b>{title_action}</b> — chọn cử chỉ chuẩn nhận tức thì hoặc tự ghi dáng 3D."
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

        self._mode_tabs = QTabWidget()

        # Tab 0: 1-click presets
        preset_page = QWidget()
        p_layout = QVBoxLayout(preset_page)
        used_presets = _collect_used_presets(self._existing_bindings, self._extra_named_poses)
        self._preset_grid = PresetGridWidget(
            on_selected=lambda _p: self._refresh_save_enabled(),
            initial_preset=self._initial_preset,
            used_presets=used_presets,
        )
        p_layout.addWidget(self._preset_grid, 1)
        self._live_preset_label = QLabel("Camera đang thấy: —")
        self._live_preset_label.setStyleSheet("color: #34d399; font-weight: 600;")
        p_layout.addWidget(self._live_preset_label)
        self._mode_tabs.addTab(preset_page, "⚡ 20 Cử chỉ chuẩn (Nhạy nhất)")

        # Tab 1: Custom 3D
        custom_page = QWidget()
        c_layout = QVBoxLayout(custom_page)
        self._preview = CameraPreviewWidget()
        self._preview.set_roi(self._roi_enabled, self._detection_roi, editable=False)
        c_layout.addWidget(self._preview, 1)

        self._progress = QProgressBar()
        self._progress.setRange(0, self._target_frames)
        self._progress.setValue(0)
        c_layout.addWidget(self._progress)

        self._status_label = QLabel(
            "Bấm 'Bắt đầu ghi cử chỉ 3D' rồi giữ yên dáng tay bạn thích trong ~1.2 giây."
        )
        self._status_label.setWordWrap(True)
        c_layout.addWidget(self._status_label)

        self._record_btn = QPushButton("Bắt đầu ghi cử chỉ 3D")
        self._record_btn.clicked.connect(self._start_recording)
        c_layout.addWidget(self._record_btn)
        self._mode_tabs.addTab(custom_page, "🎯 Tự ghi dáng 3D riêng")

        if self._recorded_pose is not None and self._initial_preset is None:
            self._mode_tabs.setCurrentIndex(1)
        self._mode_tabs.currentChanged.connect(lambda _i: self._refresh_save_enabled())
        layout.addWidget(self._mode_tabs, 1)

        row = QHBoxLayout()
        row.addStretch(1)
        cancel_btn = QPushButton("Hủy")
        cancel_btn.setProperty("secondary", True)
        cancel_btn.clicked.connect(self.reject)
        self._save_btn = QPushButton("Lưu cử chỉ")
        self._save_btn.clicked.connect(self._on_save)
        row.addWidget(cancel_btn)
        row.addWidget(self._save_btn)
        layout.addLayout(row)
        self._refresh_save_enabled()

    def _active_pose(self) -> PoseTemplate | None:
        if self._mode_tabs.currentIndex() == 0:
            p = self._preset_grid.selected_preset
            if p is None:
                return None
            return PoseTemplate(
                hand_mode=HandMode(self._hand_mode_combo.currentData()),
                space="world_3d",
                preset=p,
            )
        return self._recorded_pose

    def _refresh_save_enabled(self) -> None:
        self._save_btn.setEnabled(self._active_pose() is not None)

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

    def _start_recording(self) -> None:
        self._captured_frames.clear()
        self._progress.setValue(0)
        self._phase = "countdown"
        self._countdown_left = 3
        self._record_btn.setEnabled(False)
        self._status_label.setText("Chuẩn bị giữ dáng tay trong 3...")
        self._timer.start(650)

    def _on_countdown_tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self._status_label.setText(f"Chuẩn bị giữ dáng tay trong {self._countdown_left}...")
        else:
            self._timer.stop()
            self._phase = "capturing"
            self._status_label.setText("Đang ghi mẫu 3D — giữ yên dáng tay!")

    def on_camera_frame(self, rgb: np.ndarray, hand_frame: HandFrame) -> None:
        self._preview.update_frame(rgb, hand_frame, status_text=self._status_label.text())

        mode = HandMode(self._hand_mode_combo.currentData())
        matched_hands = _matching_hands_for_mode(hand_frame, mode)
        detected: PresetGesture | None = None
        if mode == HandMode.BOTH and len(matched_hands) == 2:
            p_l, _ = classify_preset_gesture(matched_hands[0])
            p_r, _ = classify_preset_gesture(matched_hands[1])
            detected = p_l if (p_l is not None and p_l == p_r) else None
        elif matched_hands:
            detected, _ = classify_preset_gesture(matched_hands[0])

        self._preset_grid.set_live_detected(detected)
        self._live_preset_label.setText(
            f"Camera đang thấy: {preset_display_label(detected)}"
            if detected is not None
            else "Camera đang thấy: —"
        )

        if self._phase != "capturing" or not matched_hands:
            return

        self._captured_frames.append(hand_frame)
        self._progress.setValue(min(len(self._captured_frames), self._target_frames))
        if len(self._captured_frames) >= self._target_frames:
            self._finish_capture()

    def _finish_capture(self) -> None:
        self._phase = "idle"
        self._record_btn.setEnabled(True)
        mode = HandMode(self._hand_mode_combo.currentData())
        res = build_pose_template(
            self._captured_frames,
            mode,
            self._existing_bindings,
            extra_named_poses=self._extra_named_poses,
        )
        if not res.stable or res.template is None:
            self._status_label.setText(res.error or "Ghi mẫu thất bại, hãy thử lại.")
            return

        if res.collisions:
            top = res.collisions[0]
            answer = QMessageBox.warning(
                self,
                "Cảnh báo cử chỉ gần giống",
                f"Dáng tay này khá giống '{top.existing_name}' ({top.similarity * 100:.0f}%), "
                "có thể bị nhận nhầm.\n\nBạn vẫn muốn giữ mẫu này chứ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._status_label.setText("Hãy thử ghi một dáng tay khác biệt hơn.")
                return

        self._recorded_pose = res.template
        self._status_label.setText("Đã ghi cử chỉ 3D thành công! Bấm 'Lưu cử chỉ' để áp dụng.")
        self._refresh_save_enabled()

    def _on_save(self) -> None:
        pose = self._active_pose()
        if pose is None:
            return
        if pose.preset is not None:
            conflict = _check_preset_collision(
                pose, self._existing_bindings, self._extra_named_poses
            )
            if conflict is not None:
                answer = QMessageBox.warning(
                    self,
                    "Trùng cử chỉ chuẩn",
                    f"Cử chỉ {preset_display_label(pose.preset)} (cùng chế độ tay) đã được gán cho '{conflict}'.\n\n"
                    "Bạn có muốn vẫn lưu trùng không?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
        self.accept()

    def result_switch_binding(self) -> SwitchPoseBinding | None:
        pose = self._active_pose()
        if self.result() != QDialog.DialogCode.Accepted or pose is None:
            return None
        return SwitchPoseBinding(
            action=self._action,
            enabled=True,
            pose=pose,
        )
