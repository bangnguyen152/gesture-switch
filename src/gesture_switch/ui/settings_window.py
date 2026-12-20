"""Modern animated frosted-glass Gesture Studio Settings Window."""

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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gesture_switch import __version__
from gesture_switch.gestures.preset_gestures import preset_display_label
from gesture_switch.models import (
    AppBinding,
    AppConfig,
    BoundaryMode,
    CameraPowerMode,
    HandFrame,
    HandMode,
    HudEffectStyle,
    SwitchAction,
    SwitchPoseBinding,
)
from gesture_switch.ui.animated_backdrop import AnimatedBackdropWidget
from gesture_switch.ui.preview_widget import CameraPreviewWidget
from gesture_switch.ui.tray_app import make_tray_icon
from gesture_switch.vision.camera_worker import CameraDevice
from gesture_switch.windows.system_actions import system_action_display_label

STUDIO_GLASS_QSS = """
QMainWindow { background-color: #080c16; }
QWidget { background: transparent; color: #e2e8f0; font-family: 'Segoe UI'; font-size: 10pt; }
QFrame[glassCard="true"] {
    background-color: rgba(16, 22, 38, 198);
    border: 1px solid rgba(148, 163, 184, 38);
    border-radius: 16px;
}
QFrame[subCard="true"] {
    background-color: rgba(23, 31, 52, 188);
    border: 1px solid rgba(148, 163, 184, 34);
    border-radius: 12px;
}
QFrame[navBar="true"] {
    background-color: rgba(13, 18, 32, 210);
    border: 1px solid rgba(148, 163, 184, 32);
    border-radius: 12px;
}
QPushButton[navBtn="true"] {
    background: transparent; color: #94a3b8; border: none;
    border-radius: 9px; padding: 8px 14px; font-weight: 600;
}
QPushButton[navBtn="true"]:hover { background-color: rgba(255, 255, 255, 14); color: #f8fafc; }
QPushButton[navActive="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563eb, stop:1 #0ea5e9);
    color: #ffffff;
}
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563eb, stop:1 #0284c7);
    color: #ffffff; border: none; border-radius: 9px; padding: 8px 14px; font-weight: 600;
}
QPushButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3b82f6, stop:1 #38bdf8);
}
QPushButton[secondary="true"] {
    background-color: rgba(38, 49, 74, 210); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 38);
}
QPushButton[secondary="true"]:hover {
    background-color: rgba(54, 69, 102, 225); border-color: rgba(56, 189, 248, 120);
}
QPushButton[pauseActive="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #b45309, stop:1 #d97706);
    color: #fef3c7;
}
QPushButton[pauseActive="true"]:hover { background: #f59e0b; color: #111827; }
QPushButton[resumeActive="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #10b981);
    color: #ecfdf5;
}
QPushButton[resumeActive="true"]:hover { background: #34d399; color: #052e16; }
QPushButton[updateReady="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #0284c7);
    color: #ffffff; border: 1px solid #34d399;
}
QPushButton[updateReady="true"]:hover { background: #10b981; }
QPushButton[danger="true"] {
    background-color: rgba(127, 29, 29, 215); color: #fecaca;
    border: 1px solid rgba(248, 113, 113, 55);
}
QPushButton[danger="true"]:hover { background-color: #991b1b; }
QLabel[statusPill="active"] {
    background-color: rgba(16, 185, 129, 36); color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 95); border-radius: 12px;
    padding: 4px 12px; font-weight: 600; font-size: 9pt;
}
QLabel[statusPill="paused"], QLabel[statusPill="sleeping"] {
    background-color: rgba(99, 102, 241, 40); color: #c7d2fe;
    border: 1px solid rgba(129, 140, 248, 95); border-radius: 12px;
    padding: 4px 12px; font-weight: 600; font-size: 9pt;
}
QLabel[statusPill="reconnecting"], QLabel[statusPill="error"] {
    background-color: rgba(245, 158, 11, 40); color: #fde68a;
    border: 1px solid rgba(251, 191, 36, 95); border-radius: 12px;
    padding: 4px 12px; font-weight: 600; font-size: 9pt;
}
QComboBox, QLineEdit, QDoubleSpinBox {
    background-color: rgba(15, 22, 38, 220); color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 52);
    border-radius: 8px; padding: 6px 10px;
}
QComboBox:hover, QLineEdit:hover, QDoubleSpinBox:hover {
    border-color: rgba(56, 189, 248, 140);
}
QComboBox QAbstractItemView {
    background-color: #111827; color: #f8fafc;
    selection-background-color: #2563eb; border: 1px solid #334155;
}
QCheckBox { spacing: 8px; }
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { width: 8px; background: transparent; }
QScrollBar::handle:vertical { background: rgba(148, 163, 184, 70); border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QSlider::groove:horizontal { height: 6px; background: rgba(51, 65, 85, 200); border-radius: 3px; }
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38bdf8, stop:1 #34d399);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 16px; height: 16px; margin: -5px 0; border-radius: 8px;
    background: #f8fafc; border: 2px solid #38bdf8;
}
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
        on_export_config: Callable[[], None] | None = None,
        on_import_config: Callable[[], None] | None = None,
        on_create_shortcut: Callable[[], None] | None = None,
        on_check_updates: Callable[[], None] | None = None,
        available_cameras: list[CameraDevice] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"GestureSwitch v{__version__} — Studio Điều Khiển Cử Chỉ 3D")
        self.setWindowIcon(make_tray_icon("active"))
        self.setMinimumSize(980, 640)
        self.setStyleSheet(STUDIO_GLASS_QSS)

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
        self._on_export_config = on_export_config
        self._on_import_config = on_import_config
        self._on_create_shortcut = on_create_shortcut
        self._on_check_updates = on_check_updates
        self._available_cameras: list[CameraDevice] = (
            list(available_cameras)
            if available_cameras
            else [CameraDevice(0, "Camera 0 (Mặc định)")]
        )
        self._allow_real_close = False
        self._syncing_ui = False
        self._nav_buttons: list[QPushButton] = []

        self._build_ui()
        self.refresh_from_config(config)

    def _build_ui(self) -> None:
        backdrop = AnimatedBackdropWidget()
        self.setCentralWidget(backdrop)

        outer = QVBoxLayout(backdrop)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(14)

        # Modern Header Bar
        header_row = QHBoxLayout()
        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        brand = QLabel(f"✦  GestureSwitch  v{__version__}")
        brand.setStyleSheet("font-size: 16pt; font-weight: 800; color: #f8fafc; letter-spacing: 0.4px;")
        subtitle = QLabel("20 cử chỉ 3D • Vùng nhận diện lưới kéo • Lệnh nhanh & Dynamic Island")
        subtitle.setStyleSheet("font-size: 9pt; color: #94a3b8;")
        brand_col.addWidget(brand)
        brand_col.addWidget(subtitle)
        header_row.addLayout(brand_col, 1)

        self._update_header_btn = QPushButton("⬆️ Cập nhật")
        self._update_header_btn.setProperty("secondary", True)
        self._update_header_btn.setToolTip("Kiểm tra & tải phiên bản mới từ GitHub trực tiếp trong phần mềm")
        self._update_header_btn.clicked.connect(
            lambda: self._on_check_updates() if self._on_check_updates else None
        )
        header_row.addWidget(self._update_header_btn)

        self._status_pill = QLabel("● Đang khởi động...")
        self._status_pill.setProperty("statusPill", "active")
        header_row.addWidget(self._status_pill)
        outer.addLayout(header_row)

        # Main 2-column Glass Layout
        body = QHBoxLayout()
        body.setSpacing(16)

        # Left Frosted Glass Card: Live Camera + Cooling & Reboot controls
        left_card = QFrame()
        left_card.setProperty("glassCard", True)
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(14, 14, 14, 14)
        left_layout.setSpacing(10)

        cam_row = QHBoxLayout()
        cam_lbl = QLabel("📷 Nguồn cam:")
        cam_lbl.setStyleSheet("font-weight: 600; color: #cbd5e1;")
        cam_row.addWidget(cam_lbl)
        self._camera_combo = QComboBox()
        self._camera_combo.currentIndexChanged.connect(self._emit_settings_update)
        cam_row.addWidget(self._camera_combo, 1)
        refresh_cam_btn = QPushButton("🔄 Quét")
        refresh_cam_btn.setProperty("secondary", True)
        refresh_cam_btn.setToolTip("Quét lại danh sách camera và thử kết nối ngay")
        refresh_cam_btn.clicked.connect(
            lambda: self._on_refresh_cameras() if self._on_refresh_cameras else None
        )
        cam_row.addWidget(refresh_cam_btn)
        left_layout.addLayout(cam_row)

        self._preview = CameraPreviewWidget()
        self._preview.roi_changed.connect(self._on_preview_roi_changed)
        left_layout.addWidget(self._preview, 1)

        roi_row = QHBoxLayout()
        roi_row.setSpacing(8)
        self._roi_check = QCheckBox("🔲 Giới hạn vùng nhận (kéo lưới trên cam)")
        self._roi_check.setToolTip(
            "Chỉ nhận cử chỉ trong khung lưới màu xanh — kéo góc hoặc thân khung để chỉnh vùng."
        )
        self._roi_check.stateChanged.connect(self._on_roi_checkbox_changed)
        roi_row.addWidget(self._roi_check, 1)
        reset_roi_btn = QPushButton("↺ Đặt lại lưới")
        reset_roi_btn.setProperty("secondary", True)
        reset_roi_btn.setToolTip("Đưa khung lưới nhận diện về giữa màn hình camera")
        reset_roi_btn.clicked.connect(self._reset_roi_box)
        roi_row.addWidget(reset_roi_btn)
        left_layout.addLayout(roi_row)

        self._cam_status_label = QLabel("Đang khởi động camera...")
        self._cam_status_label.setStyleSheet("color: #94a3b8; font-size: 9pt;")
        self._cam_status_label.setWordWrap(True)
        left_layout.addWidget(self._cam_status_label)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self._pause_btn = QPushButton("⏸ Tạm dừng Camera")
        self._pause_btn.setProperty("pauseActive", True)
        self._pause_btn.clicked.connect(self._on_toggle_pause)
        action_row.addWidget(self._pause_btn, 1)

        reboot_btn = QPushButton("🔁 Reboot")
        reboot_btn.setProperty("secondary", True)
        reboot_btn.setToolTip("Khởi động lại toàn bộ ứng dụng GestureSwitch")
        reboot_btn.clicked.connect(
            lambda: self._on_reboot_app() if self._on_reboot_app else None
        )
        action_row.addWidget(reboot_btn)
        left_layout.addLayout(action_row)

        tip = QLabel("Đóng cửa sổ → thu gọn khay hệ thống (0% GPU)  •  Phím tắt: Ctrl+Alt+G")
        tip.setStyleSheet("color: #64748b; font-size: 8.5pt; padding-top: 2px;")
        tip.setWordWrap(True)
        left_layout.addWidget(tip)

        body.addWidget(left_card, 5)

        # Right Frosted Glass Card: Pill Segmented Nav + Stacked Pages
        right_card = QFrame()
        right_card.setProperty("glassCard", True)
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 14, 14, 14)
        right_layout.setSpacing(12)

        nav_frame = QFrame()
        nav_frame.setProperty("navBar", True)
        nav_row = QHBoxLayout(nav_frame)
        nav_row.setContentsMargins(4, 4, 4, 4)
        nav_row.setSpacing(4)

        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_switch_tab())
        self._pages.addWidget(self._build_bindings_tab())
        self._pages.addWidget(self._build_general_tab())

        nav_labels = [
            "⚡ Chuyển app",
            "🚀 App, Profile & Lệnh",
            "⚙️ Cài đặt & Làm mát",
        ]
        for idx, text in enumerate(nav_labels):
            btn = QPushButton(text)
            btn.setProperty("navBtn", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self._select_page(i))
            nav_row.addWidget(btn, 1)
            self._nav_buttons.append(btn)

        right_layout.addWidget(nav_frame)
        right_layout.addWidget(self._pages, 1)
        self._select_page(0)

        body.addWidget(right_card, 6)
        outer.addLayout(body, 1)

    def _select_page(self, index: int) -> None:
        self._pages.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("navActive", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _build_switch_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(12)

        desc = QLabel(
            "Chọn cử chỉ chuẩn 3D hoặc tự ghi dáng nhẹ nhàng cho Sang trái / Sang phải — giữ ~0.35s để chuyển app, giữ tiếp để lướt liên tiếp."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #94a3b8; font-size: 9.5pt;")
        layout.addWidget(desc)

        self._left_card_info = QLabel()
        self._right_card_info = QLabel()
        self._left_enable_cb = QCheckBox("Bật")
        self._right_enable_cb = QCheckBox("Bật")
        self._left_enable_cb.stateChanged.connect(
            lambda st: self._toggle_switch_enabled(
                SwitchAction.SWITCH_LEFT, st == Qt.CheckState.Checked.value
            )
        )
        self._right_enable_cb.stateChanged.connect(
            lambda st: self._toggle_switch_enabled(
                SwitchAction.SWITCH_RIGHT, st == Qt.CheckState.Checked.value
            )
        )

        layout.addWidget(
            self._make_switch_card(
                "←  Sang app bên trái (Alt+Tab)",
                SwitchAction.SWITCH_LEFT,
                self._left_card_info,
                self._left_enable_cb,
            )
        )
        layout.addWidget(
            self._make_switch_card(
                "→  Sang app bên phải (Alt+Tab)",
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
        card.setProperty("subCard", True)
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(8)

        head = QHBoxLayout()
        t_lbl = QLabel(title)
        t_lbl.setStyleSheet("font-size: 11pt; font-weight: 700; color: #f8fafc;")
        head.addWidget(t_lbl, 1)
        head.addWidget(enable_cb)
        v.addLayout(head)

        info_label.setStyleSheet("color: #cbd5e1;")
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
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(10)

        top = QHBoxLayout()
        info = QLabel("Gán 20 cử chỉ 3D cho ứng dụng PC, Profile trình duyệt, điều khiển Media hoặc phím tắt.")
        info.setStyleSheet("color: #94a3b8; font-size: 9.5pt;")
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
        self._bindings_layout.setContentsMargins(0, 0, 4, 0)
        scroll.setWidget(self._bindings_container)
        layout.addWidget(scroll, 1)
        return page

    def _build_general_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 6, 2)
        layout.setSpacing(11)

        # Card 1: Camera Thermal & Power Cooling
        cool_card = QFrame()
        cool_card.setProperty("subCard", True)
        cool_v = QVBoxLayout(cool_card)
        cool_v.setContentsMargins(14, 12, 14, 12)
        cool_v.setSpacing(9)
        cool_title = QLabel("❄️ Làm mát & Tiết kiệm Camera")
        cool_title.setStyleSheet("font-weight: 700; color: #7dd3fc;")
        cool_v.addWidget(cool_title)

        p_row = QHBoxLayout()
        p_row.addWidget(QLabel("Chế độ hiệu năng cam:"))
        self._power_combo = QComboBox()
        self._power_combo.addItem("❄️ Siêu mát (15 FPS — nhẹ máy nhất)", CameraPowerMode.ECO.value)
        self._power_combo.addItem("⚖️ Cân bằng (20 FPS — Khuyên dùng)", CameraPowerMode.BALANCED.value)
        self._power_combo.addItem("⚡ Tối đa (24 FPS — phản hồi cao nhất)", CameraPowerMode.PERFORMANCE.value)
        self._power_combo.currentIndexChanged.connect(self._emit_settings_update)
        p_row.addWidget(self._power_combo, 1)
        cool_v.addLayout(p_row)

        self._motion_gate_check = QCheckBox(
            "Tự bỏ qua xử lý AI khi cảnh trước cam đứng yên (giảm ~80% tải CPU & nhiệt)"
        )
        self._motion_gate_check.stateChanged.connect(self._emit_settings_update)
        cool_v.addWidget(self._motion_gate_check)

        sleep_row = QHBoxLayout()
        sleep_row.addWidget(QLabel("Tự tắt cảm biến cam cho mát sau khi không thấy tay:"))
        self._sleep_combo = QComboBox()
        for label, mins in (
            ("Không tự tắt", 0),
            ("1 phút", 1),
            ("2 phút", 2),
            ("5 phút", 5),
            ("10 phút", 10),
        ):
            self._sleep_combo.addItem(label, mins)
        self._sleep_combo.currentIndexChanged.connect(self._emit_settings_update)
        sleep_row.addWidget(self._sleep_combo)
        cool_v.addLayout(sleep_row)

        self._auto_pause_check = QCheckBox(
            "🎥 Tự nhả camera khi họp (Zoom, Teams, OBS) hoặc chơi game toàn màn hình"
        )
        self._auto_pause_check.stateChanged.connect(self._emit_settings_update)
        cool_v.addWidget(self._auto_pause_check)
        layout.addWidget(cool_card)

        # Card 2: Recognition & Dynamic Island
        rec_card = QFrame()
        rec_card.setProperty("subCard", True)
        rec_v = QVBoxLayout(rec_card)
        rec_v.setContentsMargins(14, 12, 14, 12)
        rec_v.setSpacing(9)
        rec_title = QLabel("✨ Nhận diện & Dynamic Island")
        rec_title.setStyleSheet("font-weight: 700; color: #a5b4fc;")
        rec_v.addWidget(rec_title)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Khi chạm app đầu / cuối:"))
        self._boundary_combo = QComboBox()
        self._boundary_combo.addItem("Xoay vòng (Wrap-around)", BoundaryMode.WRAP.value)
        self._boundary_combo.addItem("Dừng ở mép (Stop)", BoundaryMode.STOP.value)
        self._boundary_combo.currentIndexChanged.connect(self._emit_settings_update)
        r2.addWidget(self._boundary_combo, 1)
        rec_v.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Độ nhạy nhận diện:"))
        self._pose_slider = QSlider(Qt.Orientation.Horizontal)
        self._pose_slider.setRange(50, 95)
        self._pose_slider.valueChanged.connect(self._on_pose_slider_changed)
        self._pose_val_label = QLabel("78%")
        self._pose_val_label.setStyleSheet("font-weight: 700; color: #38bdf8; min-width: 36px;")
        r3.addWidget(self._pose_slider, 1)
        r3.addWidget(self._pose_val_label)
        rec_v.addLayout(r3)

        r4 = QHBoxLayout()
        r4.addWidget(QLabel("Giữ chuyển Trái/Phải (s):"))
        self._switch_hold_spin = QDoubleSpinBox()
        self._switch_hold_spin.setRange(0.15, 1.0)
        self._switch_hold_spin.setSingleStep(0.05)
        self._switch_hold_spin.setDecimals(2)
        self._switch_hold_spin.valueChanged.connect(self._emit_settings_update)
        r4.addWidget(self._switch_hold_spin)
        r4.addSpacing(12)
        r4.addWidget(QLabel("Giữ mở app (s):"))
        self._hold_spin = QDoubleSpinBox()
        self._hold_spin.setRange(0.2, 1.5)
        self._hold_spin.setSingleStep(0.1)
        self._hold_spin.setDecimals(1)
        self._hold_spin.valueChanged.connect(self._emit_settings_update)
        r4.addWidget(self._hold_spin)
        r4.addStretch(1)
        rec_v.addLayout(r4)

        self._hud_check = QCheckBox("Hiển thị thông báo Dynamic Island ở mép trên màn hình")
        self._hud_check.stateChanged.connect(self._emit_settings_update)
        rec_v.addWidget(self._hud_check)

        self._sound_check = QCheckBox("🔊 Phát âm thanh 'pop' êm tai khi kích hoạt lệnh thành công")
        self._sound_check.stateChanged.connect(self._emit_settings_update)
        rec_v.addWidget(self._sound_check)

        r_fx = QHBoxLayout()
        r_fx.addWidget(QLabel("Hiệu ứng:"))
        self._effect_combo = QComboBox()
        self._effect_combo.addItem("Apple Glow (Mượt & Đàn hồi)", HudEffectStyle.APPLE_GLOW.value)
        self._effect_combo.addItem("Cực quang Aurora (Viền 7 sắc + Hạt sáng)", HudEffectStyle.AURORA_WAVE.value)
        self._effect_combo.addItem("Xung năng lượng Cyber (Quét sáng + Sóng đôi)", HudEffectStyle.CYBER_PULSE.value)
        self._effect_combo.addItem("Kính tối giản (Gọn nhẹ)", HudEffectStyle.MINIMAL_GLASS.value)
        self._effect_combo.currentIndexChanged.connect(self._emit_settings_update)
        r_fx.addWidget(self._effect_combo, 1)
        preview_fx_btn = QPushButton("✨ Xem thử")
        preview_fx_btn.setProperty("secondary", True)
        preview_fx_btn.clicked.connect(
            lambda: self._on_preview_hud() if self._on_preview_hud else None
        )
        r_fx.addWidget(preview_fx_btn)
        rec_v.addLayout(r_fx)
        layout.addWidget(rec_card)

        # Card 3: System & Hotkey
        sys_card = QFrame()
        sys_card.setProperty("subCard", True)
        sys_v = QVBoxLayout(sys_card)
        sys_v.setContentsMargins(14, 12, 14, 12)
        sys_v.setSpacing(8)
        r6 = QHBoxLayout()
        r6.addWidget(QLabel("Phím tắt Tạm dừng / Đánh thức Camera:"))
        self._hotkey_edit = QLineEdit()
        self._hotkey_edit.editingFinished.connect(self._emit_settings_update)
        r6.addWidget(self._hotkey_edit, 1)
        sys_v.addLayout(r6)

        self._autostart_check = QCheckBox("Tự khởi động cùng Windows (chạy gọn dưới khay hệ thống)")
        self._autostart_check.stateChanged.connect(self._emit_settings_update)
        sys_v.addWidget(self._autostart_check)

        tools_row = QHBoxLayout()
        tools_row.setSpacing(8)
        export_btn = QPushButton("💾 Sao lưu cấu hình")
        export_btn.setProperty("secondary", True)
        export_btn.clicked.connect(
            lambda: self._on_export_config() if self._on_export_config else None
        )
        import_btn = QPushButton("📂 Khôi phục")
        import_btn.setProperty("secondary", True)
        import_btn.clicked.connect(
            lambda: self._on_import_config() if self._on_import_config else None
        )
        shortcut_btn = QPushButton("📌 Shortcut Desktop")
        shortcut_btn.setProperty("secondary", True)
        shortcut_btn.clicked.connect(
            lambda: self._on_create_shortcut() if self._on_create_shortcut else None
        )
        tools_row.addWidget(export_btn)
        tools_row.addWidget(import_btn)
        tools_row.addWidget(shortcut_btn)
        sys_v.addLayout(tools_row)

        upd_btn = QPushButton(f"⬆️ Kiểm tra cập nhật online (hiện tại v{__version__})")
        upd_btn.setProperty("secondary", True)
        upd_btn.clicked.connect(
            lambda: self._on_check_updates() if self._on_check_updates else None
        )
        sys_v.addWidget(upd_btn)
        layout.addWidget(sys_card)

        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _on_pose_slider_changed(self, value: int) -> None:
        self._pose_val_label.setText(f"{value}%")
        self._emit_settings_update()

    def set_boundary_mode_ui(self, mode: BoundaryMode) -> None:
        idx = self._boundary_combo.findData(mode.value)
        if idx >= 0:
            self._boundary_combo.setCurrentIndex(idx)

    def set_available_cameras(self, cameras: list[CameraDevice]) -> None:
        self._available_cameras = (
            list(cameras) if cameras else [CameraDevice(0, "Camera 0 (Mặc định)")]
        )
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
            p_idx = self._power_combo.findData(s.camera_power_mode.value)
            if p_idx >= 0:
                self._power_combo.setCurrentIndex(p_idx)
            self._motion_gate_check.setChecked(s.motion_gate_enabled)
            sl_idx = self._sleep_combo.findData(s.camera_idle_sleep_minutes)
            if sl_idx >= 0:
                self._sleep_combo.setCurrentIndex(sl_idx)
            self._auto_pause_check.setChecked(s.auto_pause_on_meeting)

            self._roi_check.setChecked(s.roi_enabled)
            self._preview.set_roi(s.roi_enabled, s.detection_roi, editable=True)

            idx = self._boundary_combo.findData(s.boundary_mode.value)
            if idx >= 0:
                self._boundary_combo.setCurrentIndex(idx)
            pct = int(round(s.pose_sensitivity * 100))
            self._pose_slider.setValue(pct)
            self._pose_val_label.setText(f"{pct}%")
            self._switch_hold_spin.setValue(s.switch_hold_seconds)
            self._hold_spin.setValue(s.pose_hold_seconds)
            self._hotkey_edit.setText(s.pause_hotkey)
            self._hud_check.setChecked(s.show_hud)
            self._sound_check.setChecked(s.sound_feedback_enabled)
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
            empty = QLabel("Chưa có cử chỉ mở app nào.\nBấm '+ Thêm cử chỉ mới' để gán 1 cử chỉ chuẩn trong 3 giây!")
            empty.setStyleSheet("color: #64748b; padding: 28px;")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            self._bindings_layout.addWidget(empty)
        else:
            for binding in self._config.bindings:
                self._bindings_layout.addWidget(self._make_binding_row(binding))

        self._bindings_layout.addStretch(1)

    def _make_binding_row(self, binding: AppBinding) -> QFrame:
        card = QFrame()
        card.setProperty("subCard", True)
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        enabled_cb = QCheckBox()
        enabled_cb.setChecked(binding.enabled)
        enabled_cb.stateChanged.connect(
            lambda st, bid=binding.id: self._toggle_binding(
                bid, st == Qt.CheckState.Checked.value
            )
        )
        row.addWidget(enabled_cb)

        meta = QVBoxLayout()
        meta.setSpacing(2)
        safe_name = html.escape(binding.name)
        safe_app = html.escape(binding.target.display_name)
        title = QLabel(f"<b>{safe_name}</b>  →  {safe_app}")
        if binding.pose.preset is not None:
            pose_tag = preset_display_label(binding.pose.preset)
        else:
            pose_tag = "🎯 Dáng 3D tự ghi" if binding.pose.space == "world_3d" else "🎯 Dáng 2D tự ghi"
        prof_part = f"  •  🌐 {binding.target.profile_name}" if binding.target.profile_name else ""
        if binding.target.system_action is not None:
            dest_tag = system_action_display_label(
                binding.target.system_action, binding.target.custom_hotkey
            )
            sub_text = f"{pose_tag}  •  {_hand_mode_label(binding.pose.hand_mode)}  •  {dest_tag}"
        else:
            sub_text = f"{pose_tag}  •  {_hand_mode_label(binding.pose.hand_mode)}{prof_part}  •  {binding.target.process_name}"
        sub = QLabel(sub_text)
        sub.setStyleSheet("color: #94a3b8; font-size: 9pt;")
        meta.addWidget(title)
        meta.addWidget(sub)
        row.addLayout(meta, 1)

        edit_btn = QPushButton("Sửa")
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

    def _on_roi_checkbox_changed(self) -> None:
        if self._syncing_ui:
            return
        enabled = self._roi_check.isChecked()
        self._preview.set_roi(enabled, self._config.settings.detection_roi, editable=True)
        self._emit_settings_update()

    def _on_preview_roi_changed(self, roi: list[float]) -> None:
        if self._syncing_ui:
            return
        self._config.settings.detection_roi = list(roi)
        self._on_config_changed(self._config)

    def _reset_roi_box(self) -> None:
        default_roi = [0.15, 0.10, 0.85, 0.85]
        self._config.settings.detection_roi = default_roi
        if not self._roi_check.isChecked():
            self._syncing_ui = True
            try:
                self._roi_check.setChecked(True)
            finally:
                self._syncing_ui = False
        self._preview.set_roi(True, default_roi, editable=True)
        self._emit_settings_update()

    def _emit_settings_update(self) -> None:
        if self._syncing_ui:
            return
        s = self._config.settings
        cam_data = self._camera_combo.currentData()
        s.camera_index = int(cam_data) if cam_data is not None else 0
        raw_power = self._power_combo.currentData()
        s.camera_power_mode = CameraPowerMode(raw_power) if raw_power else CameraPowerMode.BALANCED
        s.motion_gate_enabled = self._motion_gate_check.isChecked()
        sleep_data = self._sleep_combo.currentData()
        s.camera_idle_sleep_minutes = int(sleep_data) if sleep_data is not None else 0
        s.roi_enabled = self._roi_check.isChecked()
        s.detection_roi = self._preview.roi()
        s.auto_pause_on_meeting = self._auto_pause_check.isChecked()

        raw_boundary = self._boundary_combo.currentData()
        s.boundary_mode = BoundaryMode(raw_boundary) if raw_boundary else BoundaryMode.WRAP
        s.pose_sensitivity = self._pose_slider.value() / 100.0
        s.switch_hold_seconds = float(self._switch_hold_spin.value())
        s.pose_hold_seconds = float(self._hold_spin.value())
        s.pause_hotkey = self._hotkey_edit.text().strip() or "Ctrl+Alt+G"
        s.show_hud = self._hud_check.isChecked()
        s.sound_feedback_enabled = self._sound_check.isChecked()
        raw_fx = self._effect_combo.currentData()
        s.hud_effect_style = HudEffectStyle(raw_fx) if raw_fx else HudEffectStyle.APPLE_GLOW
        s.start_with_windows = self._autostart_check.isChecked()
        self._on_config_changed(self._config)

    def set_update_available(self, version: str | None) -> None:
        if version:
            self._update_header_btn.setText(f"✨ Có v{version}")
            self._update_header_btn.setProperty("secondary", False)
            self._update_header_btn.setProperty("updateReady", True)
        else:
            self._update_header_btn.setText("⬆️ Cập nhật")
            self._update_header_btn.setProperty("secondary", True)
            self._update_header_btn.setProperty("updateReady", False)
        self._update_header_btn.style().unpolish(self._update_header_btn)
        self._update_header_btn.style().polish(self._update_header_btn)

    def update_camera_preview(
        self, rgb: np.ndarray, hand_frame: HandFrame, status_text: str
    ) -> None:
        self._preview.update_frame(rgb, hand_frame, status_text=status_text)

    def set_camera_status(self, status: str, message: str) -> None:
        self._cam_status_label.setText(message)
        pill_text = {
            "active": "● Đang hoạt động 3D",
            "paused": "⏸ Camera tạm dừng",
            "sleeping": "🌙 Camera đang nghỉ cho mát",
            "reconnecting": "⟳ Đang kết nối lại cam...",
            "error": "⚠ Lỗi camera",
        }.get(status, f"● {status}")
        if status == "active" and "Tiết kiệm" in message:
            pill_text = "❄️ Tiết kiệm AI (mát máy)"

        self._status_pill.setText(pill_text)
        self._status_pill.setProperty("statusPill", status)
        self._status_pill.style().unpolish(self._status_pill)
        self._status_pill.style().polish(self._status_pill)

        if status in ("paused", "sleeping"):
            self._pause_btn.setText(
                "▶ Đánh thức Camera" if status == "sleeping" else "▶ Bật lại Camera"
            )
            self._pause_btn.setProperty("pauseActive", False)
            self._pause_btn.setProperty("resumeActive", True)
            self._preview.clear_preview(
                "🌙 Camera đã tắt phần cứng cho mát\nBấm 'Đánh thức Camera' hoặc Ctrl+Alt+G để dùng tiếp"
                if status == "sleeping"
                else "⏸ Đã tạm dừng camera (đèn webcam đã tắt)"
            )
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
