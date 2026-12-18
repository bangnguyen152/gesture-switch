"""Gesture Studio dark-mode Settings Window."""

from __future__ import annotations

from collections.abc import Callable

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

from gesture_switch.models import (
    AppBinding,
    AppConfig,
    BoundaryMode,
    HandFrame,
    HandMode,
    MotionTemplate,
    SwitchAction,
)
from gesture_switch.ui.preview_widget import CameraPreviewWidget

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
    border-radius: 7px; padding: 7px 14px; font-weight: 600;
}
QPushButton:hover { background-color: #3b82f6; }
QPushButton[secondary="true"] { background-color: #263047; color: #e2e8f0; }
QPushButton[secondary="true"]:hover { background-color: #33405e; }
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
        on_record_motion: Callable[[SwitchAction], None],
        on_reset_motion: Callable[[SwitchAction], None],
        on_add_binding: Callable[[], None],
        on_edit_binding: Callable[[AppBinding], None],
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
        self._on_record_motion = on_record_motion
        self._on_reset_motion = on_reset_motion
        self._on_add_binding = on_add_binding
        self._on_edit_binding = on_edit_binding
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

        # Left column: Live 2-hand camera preview & status
        left_card = QFrame()
        left_card.setProperty("card", True)
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(10)

        header = QLabel("Camera trực tiếp (2 tay)")
        header.setStyleSheet("font-size: 12pt; font-weight: 700; color: #f8fafc;")
        left_layout.addWidget(header)

        self._preview = CameraPreviewWidget()
        left_layout.addWidget(self._preview, 1)

        self._cam_status_label = QLabel("Đang khởi động camera...")
        self._cam_status_label.setStyleSheet("color: #94a3b8;")
        self._cam_status_label.setWordWrap(True)
        left_layout.addWidget(self._cam_status_label)

        self._pause_btn = QPushButton("Tạm dừng nhận diện (tắt camera)")
        self._pause_btn.setProperty("secondary", True)
        self._pause_btn.clicked.connect(self._on_toggle_pause)
        left_layout.addWidget(self._pause_btn)

        tip = QLabel("Mẹo: Đóng cửa sổ này sẽ thu gọn xuống khay hệ thống và vẫn chạy nền.")
        tip.setStyleSheet("color: #64748b; font-size: 9pt;")
        tip.setWordWrap(True)
        left_layout.addWidget(tip)

        root.addWidget(left_card, 5)

        # Right column: Tabs
        tabs = QTabWidget()
        tabs.addTab(self._build_swipe_tab(), "Chuyển app Trái / Phải")
        tabs.addTab(self._build_bindings_tab(), "Cử chỉ mở app")
        tabs.addTab(self._build_general_tab(), "Cài đặt chung")
        root.addWidget(tabs, 6)

    def _build_swipe_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        desc = QLabel(
            "Ghi nhớ hành động gạt tay riêng (1 tay hoặc 2 tay) cho việc chuyển sang ứng dụng bên trái / bên phải."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #94a3b8;")
        layout.addWidget(desc)

        self._left_card_info = QLabel()
        self._right_card_info = QLabel()
        layout.addWidget(
            self._make_motion_card(
                "Sang app bên trái (Alt+Tab ←)",
                SwitchAction.SWITCH_LEFT,
                self._left_card_info,
            )
        )
        layout.addWidget(
            self._make_motion_card(
                "Sang app bên phải (Alt+Tab →)",
                SwitchAction.SWITCH_RIGHT,
                self._right_card_info,
            )
        )
        layout.addStretch(1)
        return page

    def _make_motion_card(
        self, title: str, action: SwitchAction, info_label: QLabel
    ) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(8)

        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("font-size: 11pt; font-weight: 700; color: #f8fafc;")
        v.addWidget(t_lbl)

        info_label.setStyleSheet("color: #94a3b8;")
        info_label.setWordWrap(True)
        v.addWidget(info_label)

        btn_row = QHBoxLayout()
        rec_btn = QPushButton("Ghi động tác tùy chỉnh")
        rec_btn.clicked.connect(lambda: self._on_record_motion(action))
        reset_btn = QPushButton("Khôi phục mặc định")
        reset_btn.setProperty("secondary", True)
        reset_btn.clicked.connect(lambda: self._on_reset_motion(action))
        btn_row.addWidget(rec_btn)
        btn_row.addWidget(reset_btn)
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

        # Camera index
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Webcam (chỉ số camera):"))
        self._camera_spin = QSpinBox()
        self._camera_spin.setRange(0, 8)
        self._camera_spin.valueChanged.connect(self._emit_settings_update)
        r1.addWidget(self._camera_spin)
        r1.addStretch(1)
        layout.addLayout(r1)

        # Boundary mode
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Khi chạm app đầu / cuối danh sách:"))
        self._boundary_combo = QComboBox()
        self._boundary_combo.addItem("Xoay vòng (Wrap-around)", BoundaryMode.WRAP.value)
        self._boundary_combo.addItem("Dừng ở mép (Stop)", BoundaryMode.STOP.value)
        self._boundary_combo.currentIndexChanged.connect(self._emit_settings_update)
        r2.addWidget(self._boundary_combo, 1)
        layout.addLayout(r2)

        # Swipe sensitivity
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Độ nhạy nhận diện gạt:"))
        self._swipe_slider = QSlider(Qt.Orientation.Horizontal)
        self._swipe_slider.setRange(20, 90)
        self._swipe_slider.valueChanged.connect(self._emit_settings_update)
        r3.addWidget(self._swipe_slider, 1)
        layout.addLayout(r3)

        # Pose sensitivity
        r4 = QHBoxLayout()
        r4.addWidget(QLabel("Độ nhạy nhận diện dáng tay tĩnh:"))
        self._pose_slider = QSlider(Qt.Orientation.Horizontal)
        self._pose_slider.setRange(50, 95)
        self._pose_slider.valueChanged.connect(self._emit_settings_update)
        r4.addWidget(self._pose_slider, 1)
        layout.addLayout(r4)

        # Hold duration
        r5 = QHBoxLayout()
        r5.addWidget(QLabel("Thời gian giữ dáng tay (giây):"))
        self._hold_spin = QDoubleSpinBox()
        self._hold_spin.setRange(0.2, 1.5)
        self._hold_spin.setSingleStep(0.1)
        self._hold_spin.setDecimals(1)
        self._hold_spin.valueChanged.connect(self._emit_settings_update)
        r5.addWidget(self._hold_spin)
        r5.addStretch(1)
        layout.addLayout(r5)

        # Pause hotkey
        r6 = QHBoxLayout()
        r6.addWidget(QLabel("Phím tắt Tạm dừng / Tiếp tục:"))
        self._hotkey_edit = QLineEdit()
        self._hotkey_edit.editingFinished.connect(self._emit_settings_update)
        r6.addWidget(self._hotkey_edit, 1)
        layout.addLayout(r6)

        self._hud_check = QCheckBox("Hiển thị thanh HUD nổi khi chuyển / giữ cử chỉ")
        self._hud_check.stateChanged.connect(self._emit_settings_update)
        layout.addWidget(self._hud_check)

        self._autostart_check = QCheckBox("Tự khởi động cùng Windows")
        self._autostart_check.stateChanged.connect(self._emit_settings_update)
        layout.addWidget(self._autostart_check)

        layout.addStretch(1)
        return page

    def set_boundary_mode_ui(self, mode: BoundaryMode) -> None:
        idx = self._boundary_combo.findData(mode.value)
        if idx >= 0:
            self._boundary_combo.setCurrentIndex(idx)

    def refresh_from_config(self, config: AppConfig) -> None:
        self._config = config
        self._syncing_ui = True
        try:
            self._left_card_info.setText(self._motion_summary(config.switch_left))
            self._right_card_info.setText(self._motion_summary(config.switch_right))
            self._rebuild_bindings_list()

            s = config.settings
            self._camera_spin.setValue(s.camera_index)
            idx = self._boundary_combo.findData(s.boundary_mode.value)
            if idx >= 0:
                self._boundary_combo.setCurrentIndex(idx)
            self._swipe_slider.setValue(int(round(s.swipe_sensitivity * 100)))
            self._pose_slider.setValue(int(round(s.pose_sensitivity * 100)))
            self._hold_spin.setValue(s.pose_hold_seconds)
            self._hotkey_edit.setText(s.pause_hotkey)
            self._hud_check.setChecked(s.show_hud)
            self._autostart_check.setChecked(s.start_with_windows)
        finally:
            self._syncing_ui = False

    @staticmethod
    def _motion_summary(tpl: MotionTemplate) -> str:
        origin = "Mẫu mặc định (bàn tay xòe gạt ngang)" if tpl.is_default else "Động tác tùy chỉnh đã ghi nhớ"
        return f"Trạng thái: {origin}  •  Chế độ tay: {_hand_mode_label(tpl.hand_mode)}"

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
        title = QLabel(f"<b>{binding.name}</b>  →  {binding.target.display_name}")
        sub = QLabel(f"{_hand_mode_label(binding.pose.hand_mode)}  •  {binding.target.process_name}")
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
        s.camera_index = int(self._camera_spin.value())
        raw_boundary = self._boundary_combo.currentData()
        s.boundary_mode = BoundaryMode(raw_boundary) if raw_boundary else BoundaryMode.WRAP
        s.swipe_sensitivity = self._swipe_slider.value() / 100.0
        s.pose_sensitivity = self._pose_slider.value() / 100.0
        s.pose_hold_seconds = float(self._hold_spin.value())
        s.pause_hotkey = self._hotkey_edit.text().strip() or "Ctrl+Alt+G"
        s.show_hud = self._hud_check.isChecked()
        s.start_with_windows = self._autostart_check.isChecked()
        self._on_config_changed(self._config)

    def update_camera_preview(
        self, bgr: np.ndarray, hand_frame: HandFrame, status_text: str
    ) -> None:
        self._preview.update_frame(bgr, hand_frame, status_text=status_text)

    def set_camera_status(self, status: str, message: str) -> None:
        self._cam_status_label.setText(message)
        if status == "paused":
            self._pause_btn.setText("Tiếp tục nhận diện (bật camera)")
            self._preview.set_status_text("Đã tạm dừng (webcam đã tắt)")
        else:
            self._pause_btn.setText("Tạm dừng nhận diện (tắt camera)")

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
