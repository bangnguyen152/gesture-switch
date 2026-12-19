"""Gesture Studio dark-mode Settings Window."""

from __future__ import annotations

from collections.abc import Callable
import html

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gesture_switch.gestures.preset_gestures import preset_display_label
from gesture_switch.models import (
    AppBinding,
    AppConfig,
    BoundaryMode,
    HandFrame,
    HandMode,
    HudEffectStyle,
    SwitchAction,
    SwitchPoseBinding,
)
from gesture_switch.ui.preview_widget import CameraPreviewWidget
from gesture_switch.vision.camera_worker import CameraDevice

STUDIO_DARK_QSS = """
QMainWindow, QWidget { background-color: #111520; color: #e2e8f0; font-family: 'Segoe UI'; font-size: 10pt; }
QFrame[card="true"] {
    background-color: #181e2e; border: 1px solid #28324a; border-radius: 10px;
}
QTabWidget::pane { border: 1px solid #28324a; border-radius: 8px; background-color: #151a28; padding: 6px; }
QTabBar::tab {
    background: #1a2133; color: #94a3b8; padding: 8px 16px; margin-right: 4px;
    border-top-left-radius: 8px; border-top-right-radius: 8px; font-weight: 600;
}
QTabBar::tab:selected { background: #2563eb; color: #ffffff; }
QPushButton {
    background-color: #2563eb; color: #ffffff; border: none;
    border-radius: 7px; padding: 8px 14px; font-weight: 600;
}
QPushButton:hover { background-color: #3b82f6; }
QPushButton[secondary="true"] { background-color: #263047; color: #e2e8f0; }
QPushButton[secondary="true"]:hover { background-color: #33405e; }
QPushButton[pauseActive="true"] { background-color: #b45309; color: #fef3c7; }
QPushButton[pauseActive="true"]:hover { background-color: #d97706; }
QPushButton[resumeActive="true"] { background-color: #059669; color: #ecfdf5; }
QPushButton[resumeActive="true"]:hover { background-color: #10b981; }
QPushButton[danger="true"] { background-color: #7f1d1d; color: #fecaca; }
QPushButton[danger="true"]:hover { background-color: #991b1b; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #1d2438; color: #f8fafc; border: 1px solid #303d5c;
    border-radius: 6px; padding: 5px 8px;
}
QCheckBox { spacing: 8px; }
QSlider::groove:horizontal { height: 6px; background: #27324b; border-radius: 3px; }
QSlider::handle:horizontal { width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; background: #38bdf8; }
"""


def _hand_mode_label(mode: HandMode) -> str:
    return {
        HandMode.EITHER: "1 tay bất kỳ",
        HandMode.LEFT: "Chỉ tay trái",
        HandMode.RIGHT: "Chỉ tay phải",
        HandMode.BOTH: "Phối hợp 2 tay",
    }[mode]


class SettingsWindow(QMainWindow):
    def __init__(
        self,
        config: AppConfig,
        on_config_changed: Callable[[AppConfig], None],
        on_toggle_pause: Callable[[], None],
        on_visibility_changed: Callable[[bool], None],
        on_record_switch_pose: Callable[[SwitchAction], None],
        on_clear_switch_pose: Callable[[SwitchAction], None],
        on_add_binding: Callable[[], None],
        on_edit_binding: Callable[[AppBinding], None],
        on_preview_hud: Callable[[], None] | None = None,
        on_refresh_cameras: Callable[[], None] | None = None,
        on_reboot_app: Callable[[], None] | None = None,
        available_cameras: list[CameraDevice] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("GestureSwitch — Cài đặt cử chỉ tay")
        self.setMinimumSize(940, 580)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._config = config
        self._on_config_changed = on_config_changed
        self._on_toggle_pause = on_toggle_pause
        self._on_visibility_changed = on_visibility_changed
        self._on_record_switch_pose = on_record_switch_pose
        self._on_clear_switch_pose = on_clear_switch_pose
        self._on_add_binding = on_add_binding
        self._on_edit_binding = on_edit_binding
        self._on_preview_hud = on_preview_hud
        self._on_refresh_cameras = on_refresh_cameras
        self._on_reboot_app = on_reboot_app
        self._available_cameras: list[CameraDevice] = list(available_cameras) if available_cameras else [
            CameraDevice(0, "Camera 0 (Mặc định)")
        ]
        self._allow_real_close = False
        self._syncing_ui = False

        self._build_ui()
        self.refresh_from_config(config)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        left_card = QFrame()
        left_card.setProperty("card", True)
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(10)

        top_bar = QHBoxLayout()
        header = QLabel("Camera trực tiếp (2 tay)")
        header.setStyleSheet("font-size: 12pt; font-weight: 700; color: #f8fafc;")
        top_bar.addWidget(header, 1)
        left_layout.addLayout(top_bar)

        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Nguồn cam:"))
        self._camera_combo = QComboBox()
        self._camera_combo.currentIndexChanged.connect(self._emit_settings_update)
        cam_row.addWidget(self._camera_combo, 1)
        refresh_cam_btn = QPushButton("🔄 Quét / Thử lại")
        refresh_cam_btn.setProperty("secondary", True)
        refresh_cam_btn.clicked.connect(
            lambda: self._on_refresh_cameras() if self._on_refresh_cameras else None
        )
        cam_row.addWidget(refresh_cam_btn)
        left_layout.addLayout(cam_row)

        self._preview = CameraPreviewWidget()
        left_layout.addWidget(self._preview, 1)

        self._cam_status_label = QLabel("Đang khởi động camera...")
        self._cam_status_label.setStyleSheet("color: #94a3b8;")
        self._cam_status_label.setWordWrap(True)
        left_layout.addWidget(self._cam_status_label)

        action_row = QHBoxLayout()
        self._pause_btn = QPushButton("⏸ Tạm dừng Camera")
        self._pause_btn.setProperty("pauseActive", True)
        self._pause_btn.clicked.connect(self._on_toggle_pause)
        action_row.addWidget(self._pause_btn, 1)

        reboot_btn = QPushButton("🔁 Reboot app")
        reboot_btn.setProperty("secondary", True)
        reboot_btn.setToolTip("Khởi động lại toàn bộ ứng dụng GestureSwitch")
        reboot_btn.clicked.connect(
            lambda: self._on_reboot_app() if self._on_reboot_app else None
        )
        action_row.addWidget(reboot_btn)
        left_layout.addLayout(action_row)

        tip = QLabel("Đóng cửa sổ sẽ thu gọn xuống khay hệ thống. Dùng phím tắt Ctrl+Alt+G hoặc nút trên để tạm dừng/bật camera bất cứ lúc nào.")
        tip.setStyleSheet("color: #64748b; font-size: 9pt;")
        tip.setWordWrap(True)
        left_layout.addWidget(tip)

        root.addWidget(left_card, 5)

        tabs = QTabWidget()
        tabs.addTab(self._build_switch_tab(), "Chuyển app Trái / Phải")
        tabs.addTab(self._build_bindings_tab(), "Cử chỉ mở app")
        tabs.addTab(self._build_general_tab(), "Cài đặt chung")
        root.addWidget(tabs, 6)

    def _build_switch_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        desc = QLabel(
            "Chỉ cần ghi một dáng tay nhẹ nhàng (1 tay hoặc 2 tay) cho Sang trái / Sang phải — giữ ~0.35s để chuyển app, giữ tiếp để lướt sang app kế tiếp mà không cần vẫy tay."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #94a3b8;")
        layout.addWidget(desc)

        self._left_card_info = QLabel()
        self._right_card_info = QLabel()
        self._left_enable_cb = QCheckBox("Bật")
        self._right_enable_cb = QCheckBox("Bật")
        self._left_enable_cb.stateChanged.connect(
            lambda st: self._toggle_switch_enabled(SwitchAction.SWITCH_LEFT, st == Qt.CheckState.Checked.value)
        )
        self._right_enable_cb.stateChanged.connect(
            lambda st: self._toggle_switch_enabled(SwitchAction.SWITCH_RIGHT, st == Qt.CheckState.Checked.value)
        )

        layout.addWidget(
            self._make_switch_card(
                "Sang app bên trái (Alt+Tab ←)",
                SwitchAction.SWITCH_LEFT,
                self._left_card_info,
                self._left_enable_cb,
            )
        )
        layout.addWidget(
            self._make_switch_card(
                "Sang app bên phải (Alt+Tab →)",
                SwitchAction.SWITCH_RIGHT,
                self._right_card_info,
                self._right_enable_cb,
            )
        )
        layout.addStretch(1)
        return page

    def _make_switch_card(
        self,
        title: str,
        action: SwitchAction,
        info_label: QLabel,
        enable_cb: QCheckBox,
    ) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(8)

        head = QHBoxLayout()
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("font-size: 11pt; font-weight: 700; color: #f8fafc;")
        head.addWidget(t_lbl, 1)
        head.addWidget(enable_cb)
        v.addLayout(head)

        info_label.setStyleSheet("color: #94a3b8;")
        info_label.setWordWrap(True)
        v.addWidget(info_label)

        btn_row = QHBoxLayout()
        rec_btn = QPushButton("Chọn / Ghi cử chỉ")
        rec_btn.clicked.connect(lambda: self._on_record_switch_pose(action))
        clear_btn = QPushButton("Xóa cử chỉ")
        clear_btn.setProperty("secondary", True)
        clear_btn.clicked.connect(lambda: self._on_clear_switch_pose(action))
        btn_row.addWidget(rec_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)
        v.addLayout(btn_row)
        return card

    def _build_bindings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        top = QHBoxLayout()
        info = QLabel("Giơ dáng tay đã lưu (~0.5s) để focus hoặc tự mở ứng dụng tương ứng.")
        info.setStyleSheet("color: #94a3b8;")
        info.setWordWrap(True)
        add_btn = QPushButton("+ Thêm cử chỉ mới")
        add_btn.clicked.connect(self._on_add_binding)
        top.addWidget(info, 1)
        top.addWidget(add_btn)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._bindings_container = QWidget()
        self._bindings_layout = QVBoxLayout(self._bindings_container)
        self._bindings_layout.setSpacing(8)
        self._bindings_layout.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(self._bindings_container)
        layout.addWidget(scroll, 1)
        return page

    def _build_general_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Khi chạm app đầu / cuối danh sách:"))
        self._boundary_combo = QComboBox()
        self._boundary_combo.addItem("Xoay vòng (Wrap-around)", BoundaryMode.WRAP.value)
        self._boundary_combo.addItem("Dừng ở mép (Stop)", BoundaryMode.STOP.value)
        self._boundary_combo.currentIndexChanged.connect(self._emit_settings_update)
        r2.addWidget(self._boundary_combo, 1)
        layout.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Độ nhạy nhận diện cử chỉ:"))
        self._pose_slider = QSlider(Qt.Orientation.Horizontal)
        self._pose_slider.setRange(50, 95)
        self._pose_slider.valueChanged.connect(self._emit_settings_update)
        r3.addWidget(self._pose_slider, 1)
        layout.addLayout(r3)

        r4 = QHBoxLayout()
        r4.addWidget(QLabel("Thời gian giữ chuyển Trái/Phải (giây):"))
        self._switch_hold_spin = QDoubleSpinBox()
        self._switch_hold_spin.setRange(0.15, 1.0)
        self._switch_hold_spin.setSingleStep(0.05)
        self._switch_hold_spin.setDecimals(2)
        self._switch_hold_spin.valueChanged.connect(self._emit_settings_update)
        r4.addWidget(self._switch_hold_spin)
        r4.addStretch(1)
        layout.addLayout(r4)

        r5 = QHBoxLayout()
        r5.addWidget(QLabel("Thời gian giữ mở app riêng (giây):"))
        self._hold_spin = QDoubleSpinBox()
        self._hold_spin.setRange(0.2, 1.5)
        self._hold_spin.setSingleStep(0.1)
        self._hold_spin.setDecimals(1)
        self._hold_spin.valueChanged.connect(self._emit_settings_update)
        r5.addWidget(self._hold_spin)
        r5.addStretch(1)
        layout.addLayout(r5)

        r6 = QHBoxLayout()
        r6.addWidget(QLabel("Phím tắt Tạm dừng / Bật lại Camera:"))
        self._hotkey_edit = QLineEdit()
        self._hotkey_edit.editingFinished.connect(self._emit_settings_update)
        r6.addWidget(self._hotkey_edit, 1)
        layout.addLayout(r6)

        self._hud_check = QCheckBox("Hiển thị thông báo Dynamic Island ở mép trên màn hình")
        self._hud_check.stateChanged.connect(self._emit_settings_update)
        layout.addWidget(self._hud_check)

        r_fx = QHBoxLayout()
        r_fx.addWidget(QLabel("Hiệu ứng Dynamic Island:"))
        self._effect_combo = QComboBox()
        self._effect_combo.addItem("Apple Glow (Mượt & Đàn hồi)", HudEffectStyle.APPLE_GLOW.value)
        self._effect_combo.addItem("Cực quang Aurora (Viền 7 sắc + Hạt sáng)", HudEffectStyle.AURORA_WAVE.value)
        self._effect_combo.addItem("Xung năng lượng Cyber (Quét sáng + Sóng đôi)", HudEffectStyle.CYBER_PULSE.value)
        self._effect_combo.addItem("Kính tối giản (Gọn nhẹ, ít hiệu ứng)", HudEffectStyle.MINIMAL_GLASS.value)
        self._effect_combo.currentIndexChanged.connect(self._emit_settings_update)
        r_fx.addWidget(self._effect_combo, 1)
        preview_fx_btn = QPushButton("✨ Xem thử")
        preview_fx_btn.setProperty("secondary", True)
        preview_fx_btn.clicked.connect(lambda: self._on_preview_hud() if self._on_preview_hud else None)
        r_fx.addWidget(preview_fx_btn)
        layout.addLayout(r_fx)

        self._autostart_check = QCheckBox("Tự khởi động cùng Windows")
        self._autostart_check.stateChanged.connect(self._emit_settings_update)
        layout.addWidget(self._autostart_check)

        layout.addStretch(1)
        return page

    def set_boundary_mode_ui(self, mode: BoundaryMode) -> None:
        idx = self._boundary_combo.findData(mode.value)
        if idx >= 0:
            self._boundary_combo.setCurrentIndex(idx)

    def set_available_cameras(self, cameras: list[CameraDevice]) -> None:
        self._available_cameras = list(cameras) if cameras else [CameraDevice(0, "Camera 0 (Mặc định)")]
        self._syncing_ui = True
        try:
            self._populate_camera_combo(self._config.settings.camera_index)
        finally:
            self._syncing_ui = False

    def select_camera_index_ui(self, camera_index: int) -> None:
        idx = self._camera_combo.findData(int(camera_index))
        if idx >= 0:
            self._camera_combo.setCurrentIndex(idx)

    def _populate_camera_combo(self, selected_index: int) -> None:
        self._camera_combo.clear()
        seen_indices: set[int] = set()
        for dev in self._available_cameras:
            self._camera_combo.addItem(f"[{dev.index}] {dev.name}", dev.index)
            seen_indices.add(dev.index)
        if selected_index not in seen_indices:
            self._camera_combo.addItem(f"[{selected_index}] Camera {selected_index}", selected_index)
        idx = self._camera_combo.findData(selected_index)
        if idx >= 0:
            self._camera_combo.setCurrentIndex(idx)

    def refresh_from_config(self, config: AppConfig) -> None:
        self._config = config
        self._syncing_ui = True
        try:
            self._left_card_info.setText(self._switch_summary(config.switch_left))
            self._right_card_info.setText(self._switch_summary(config.switch_right))
            self._left_enable_cb.setChecked(config.switch_left.enabled)
            self._right_enable_cb.setChecked(config.switch_right.enabled)
            self._rebuild_bindings_list()

            s = config.settings
            self._populate_camera_combo(s.camera_index)
            idx = self._boundary_combo.findData(s.boundary_mode.value)
            if idx >= 0:
                self._boundary_combo.setCurrentIndex(idx)
            self._pose_slider.setValue(int(round(s.pose_sensitivity * 100)))
            self._switch_hold_spin.setValue(s.switch_hold_seconds)
            self._hold_spin.setValue(s.pose_hold_seconds)
            self._hotkey_edit.setText(s.pause_hotkey)
            self._hud_check.setChecked(s.show_hud)
            fx_idx = self._effect_combo.findData(s.hud_effect_style.value)
            if fx_idx >= 0:
                self._effect_combo.setCurrentIndex(fx_idx)
            self._autostart_check.setChecked(s.start_with_windows)
        finally:
            self._syncing_ui = False

    @staticmethod
    def _switch_summary(sp: SwitchPoseBinding) -> str:
        if sp.pose is None:
            return "Chưa chọn cử chỉ — bấm 'Chọn / Ghi cử chỉ' để chọn nhanh trong 2 giây."
        if sp.pose.preset is not None:
            return f"Cử chỉ chuẩn: {preset_display_label(sp.pose.preset)}  •  {_hand_mode_label(sp.pose.hand_mode)}"
        tag = "3D" if sp.pose.space == "world_3d" else "2D"
        return f"Dáng tự ghi ({tag})  •  Chế độ tay: {_hand_mode_label(sp.pose.hand_mode)}"

    def _toggle_switch_enabled(self, action: SwitchAction, enabled: bool) -> None:
        if self._syncing_ui:
            return
        if action == SwitchAction.SWITCH_LEFT:
            self._config.switch_left.enabled = enabled
        else:
            self._config.switch_right.enabled = enabled
        self._on_config_changed(self._config)

    def _rebuild_bindings_list(self) -> None:
        while self._bindings_layout.count():
            item = self._bindings_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self._config.bindings:
            empty = QLabel("Chưa có cử chỉ mở app nào. Bấm '+ Thêm cử chỉ mới' để ghi mẫu đầu tiên!")
            empty.setStyleSheet("color: #64748b; padding: 20px;")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            self._bindings_layout.addWidget(empty)
        else:
            for binding in self._config.bindings:
                self._bindings_layout.addWidget(self._make_binding_row(binding))

        self._bindings_layout.addStretch(1)

    def _make_binding_row(self, binding: AppBinding) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        enabled_cb = QCheckBox()
        enabled_cb.setChecked(binding.enabled)
        enabled_cb.stateChanged.connect(
            lambda st, bid=binding.id: self._toggle_binding(bid, st == Qt.CheckState.Checked.value)
        )
        row.addWidget(enabled_cb)

        meta = QVBoxLayout()
        safe_name = html.escape(binding.name)
        safe_app = html.escape(binding.target.display_name)
        title = QLabel(f"<b>{safe_name}</b>  →  {safe_app}")
        if binding.pose.preset is not None:
            pose_tag = preset_display_label(binding.pose.preset)
        else:
            pose_tag = "🎯 Dáng 3D tự ghi" if binding.pose.space == "world_3d" else "🎯 Dáng 2D tự ghi"
        prof_part = f"  •  🌐 Profile: {binding.target.profile_name}" if binding.target.profile_name else ""
        sub = QLabel(
            f"{pose_tag}  •  {_hand_mode_label(binding.pose.hand_mode)}{prof_part}  •  {binding.target.process_name}"
        )
        sub.setStyleSheet("color: #94a3b8; font-size: 9pt;")
        meta.addWidget(title)
        meta.addWidget(sub)
        row.addLayout(meta, 1)

        edit_btn = QPushButton("Sửa / Ghi lại")
        edit_btn.setProperty("secondary", True)
        edit_btn.clicked.connect(lambda _=False, b=binding: self._on_edit_binding(b))
        del_btn = QPushButton("Xóa")
        del_btn.setProperty("danger", True)
        del_btn.clicked.connect(lambda _=False, bid=binding.id: self._delete_binding(bid))
        row.addWidget(edit_btn)
        row.addWidget(del_btn)
        return card

    def _toggle_binding(self, binding_id: str, enabled: bool) -> None:
        for b in self._config.bindings:
            if b.id == binding_id:
                b.enabled = enabled
                break
        self._on_config_changed(self._config)

    def _delete_binding(self, binding_id: str) -> None:
        self._config.bindings = [b for b in self._config.bindings if b.id != binding_id]
        self._rebuild_bindings_list()
        self._on_config_changed(self._config)

    def _emit_settings_update(self) -> None:
        if self._syncing_ui:
            return
        s = self._config.settings
        cam_data = self._camera_combo.currentData()
        s.camera_index = int(cam_data) if cam_data is not None else 0
        raw_boundary = self._boundary_combo.currentData()
        s.boundary_mode = BoundaryMode(raw_boundary) if raw_boundary else BoundaryMode.WRAP
        s.pose_sensitivity = self._pose_slider.value() / 100.0
        s.switch_hold_seconds = float(self._switch_hold_spin.value())
        s.pose_hold_seconds = float(self._hold_spin.value())
        s.pause_hotkey = self._hotkey_edit.text().strip() or "Ctrl+Alt+G"
        s.show_hud = self._hud_check.isChecked()
        raw_fx = self._effect_combo.currentData()
        s.hud_effect_style = HudEffectStyle(raw_fx) if raw_fx else HudEffectStyle.APPLE_GLOW
        s.start_with_windows = self._autostart_check.isChecked()
        self._on_config_changed(self._config)

    def update_camera_preview(
        self, rgb: np.ndarray, hand_frame: HandFrame, status_text: str
    ) -> None:
        self._preview.update_frame(rgb, hand_frame, status_text=status_text)

    def set_camera_status(self, status: str, message: str) -> None:
        self._cam_status_label.setText(message)
        if status == "paused":
            self._pause_btn.setText("▶ Bật lại Camera")
            self._pause_btn.setProperty("pauseActive", False)
            self._pause_btn.setProperty("resumeActive", True)
            self._preview.clear_preview("Đã tạm dừng camera (đèn webcam đã tắt)")
        else:
            self._pause_btn.setText("⏸ Tạm dừng Camera")
            self._pause_btn.setProperty("pauseActive", True)
            self._pause_btn.setProperty("resumeActive", False)
            if status in ("reconnecting", "error"):
                self._preview.clear_preview(message)
        self._pause_btn.style().unpolish(self._pause_btn)
        self._pause_btn.style().polish(self._pause_btn)

    def allow_close(self) -> None:
        self._allow_real_close = True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._on_visibility_changed(True)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._on_visibility_changed(False)

    def closeEvent(self, event) -> None:
        if self._allow_real_close:
            super().closeEvent(event)
        else:
            event.ignore()
            self.hide()
