from pathlib import Path

import numpy as np

from gesture_switch.gestures.preset_gestures import PRESET_META, classify_preset_gesture
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    DetectedHand,
    HandFrame,
    HandMode,
    Landmark,
    PoseTemplate,
    PresetGesture,
    SystemActionKind,
)
from gesture_switch.storage.config_store import ConfigStore
from gesture_switch.vision.camera_worker import (
    compute_frame_motion_score,
    filter_hands_in_roi,
)
from gesture_switch.windows.system_actions import (
    SYSTEM_ACTION_META,
    parse_shortcut_combo,
    should_auto_pause_process,
)
from tests.conftest import make_fist, make_open_palm, make_peace_sign, mirror_hand_x, shift_and_scale


def _to_world(lms: list[Landmark]) -> list[Landmark]:
    cx = sum(p.x for p in lms) / len(lms)
    cy = sum(p.y for p in lms) / len(lms)
    return [Landmark((p.x - cx) * 0.24, (p.y - cy) * 0.24, p.z * 0.24) for p in lms]


def _make_pose_20(kind: PresetGesture) -> list[Landmark]:
    pts = [(p.x, p.y, p.z) for p in make_open_palm()]

    def curl(mcp: int, pip: int, dip: int, tip: int, x: float):
        pts[pip] = (x, 0.60, -0.02)
        pts[dip] = (x, 0.66, -0.02)
        pts[tip] = (x, 0.70, -0.01)

    def tuck_thumb():
        pts[3] = (0.47, 0.64, -0.03)
        pts[4] = (0.52, 0.63, -0.04)

    def extend_thumb_up():
        pts[2] = (0.41, 0.64, -0.01)
        pts[3] = (0.37, 0.54, -0.01)
        pts[4] = (0.35, 0.42, -0.01)

    if kind == PresetGesture.OPEN_PALM:
        return [Landmark(*p) for p in pts]
    if kind == PresetGesture.FIST:
        return make_fist()
    if kind == PresetGesture.PEACE:
        return make_peace_sign()
    if kind == PresetGesture.POINTING_UP:
        tuck_thumb()
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.POINT_LEFT:
        tuck_thumb()
        # Index pointing horizontally left (-X)
        pts[5] = (0.45, 0.58, 0.0)
        pts[6] = (0.36, 0.58, 0.0)
        pts[7] = (0.29, 0.58, 0.0)
        pts[8] = (0.22, 0.58, 0.0)
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.POINT_RIGHT:
        tuck_thumb()
        pts[5] = (0.48, 0.58, 0.0)
        pts[6] = (0.57, 0.58, 0.0)
        pts[7] = (0.65, 0.58, 0.0)
        pts[8] = (0.73, 0.58, 0.0)
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.THREE_FINGERS:
        tuck_thumb()
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.FOUR_FINGERS:
        tuck_thumb()
    elif kind == PresetGesture.THUMBS_UP:
        extend_thumb_up()
        curl(5, 6, 7, 8, 0.46)
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.THUMBS_DOWN:
        # Inverted fist with thumb pointing clearly downward (+Y)
        pts = [(p.x, 1.3 - p.y, p.z) for p in make_fist()]
        pts[1] = (0.45, 0.60, -0.01)
        pts[2] = (0.40, 0.66, -0.01)
        pts[3] = (0.37, 0.75, -0.01)
        pts[4] = (0.35, 0.87, -0.01)
    elif kind == PresetGesture.OK_SIGN:
        pts[2] = (0.43, 0.63, -0.01)
        pts[3] = (0.42, 0.57, -0.02)
        pts[4] = (0.44, 0.51, -0.02)
        pts[6] = (0.45, 0.51, -0.01)
        pts[7] = (0.45, 0.49, -0.02)
        pts[8] = (0.445, 0.51, -0.02)
    elif kind == PresetGesture.PINCH:
        pts[2] = (0.43, 0.63, -0.01)
        pts[3] = (0.42, 0.57, -0.02)
        pts[4] = (0.44, 0.51, -0.02)
        pts[6] = (0.45, 0.51, -0.01)
        pts[7] = (0.45, 0.49, -0.02)
        pts[8] = (0.445, 0.51, -0.02)
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.ROCK_ON:
        tuck_thumb()
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
    elif kind == PresetGesture.LOVE_YOU:
        extend_thumb_up()
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
    elif kind == PresetGesture.SHAKA:
        extend_thumb_up()
        curl(5, 6, 7, 8, 0.46)
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
    elif kind == PresetGesture.L_SHAPE:
        extend_thumb_up()
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.PINKY_UP:
        tuck_thumb()
        curl(5, 6, 7, 8, 0.46)
        curl(9, 10, 11, 12, 0.50)
        curl(13, 14, 15, 16, 0.54)
    elif kind == PresetGesture.TWO_CLOSED:
        tuck_thumb()
        # Index & middle extended tightly pressed together
        pts[6] = (0.47, 0.49, 0.0)
        pts[7] = (0.475, 0.42, 0.0)
        pts[8] = (0.48, 0.35, 0.0)
        pts[10] = (0.50, 0.48, 0.0)
        pts[11] = (0.50, 0.41, 0.0)
        pts[12] = (0.50, 0.34, 0.0)
        curl(13, 14, 15, 16, 0.54)
        curl(17, 18, 19, 20, 0.58)
    elif kind == PresetGesture.VULCAN:
        tuck_thumb()
        # Index+middle pressed left pair; ring+pinky pressed right pair with wide gap in between
        pts[6], pts[7], pts[8] = (0.42, 0.49, 0.0), (0.40, 0.42, 0.0), (0.39, 0.36, 0.0)
        pts[10], pts[11], pts[12] = (0.45, 0.48, 0.0), (0.43, 0.41, 0.0), (0.42, 0.34, 0.0)
        pts[14], pts[15], pts[16] = (0.59, 0.49, 0.0), (0.61, 0.42, 0.0), (0.62, 0.36, 0.0)
        pts[18], pts[19], pts[20] = (0.62, 0.52, 0.0), (0.64, 0.46, 0.0), (0.65, 0.40, 0.0)
    elif kind == PresetGesture.ITALIAN_PINCH:
        # All 5 fingertips gathered tightly together above the palm
        pts[3], pts[4] = (0.47, 0.54, -0.02), (0.49, 0.44, -0.02)
        pts[6], pts[7], pts[8] = (0.46, 0.52, -0.01), (0.48, 0.47, -0.01), (0.495, 0.435, -0.01)
        pts[10], pts[11], pts[12] = (0.50, 0.51, 0.0), (0.50, 0.46, 0.0), (0.50, 0.43, 0.0)
        pts[14], pts[15], pts[16] = (0.53, 0.52, 0.0), (0.52, 0.47, 0.0), (0.508, 0.435, 0.0)
        pts[18], pts[19], pts[20] = (0.56, 0.54, 0.0), (0.54, 0.49, 0.0), (0.515, 0.445, 0.0)

    return [Landmark(*p) for p in pts]


def test_all_20_preset_gestures_classify_uniquely_for_both_hands():
    assert len(PRESET_META) == 20
    assert len(PresetGesture) == 20
    for preset in PresetGesture:
        lms = _make_pose_20(preset)
        got_r, conf_r = classify_preset_gesture(DetectedHand("Right", lms, 1.0, _to_world(lms)))
        assert got_r == preset and conf_r >= 0.84, f"Right failed for {preset}: got {got_r} ({conf_r})"

        # Directional presets swap left/right when mirrored across X
        expected_left = preset
        if preset == PresetGesture.POINT_LEFT:
            expected_left = PresetGesture.POINT_RIGHT
        elif preset == PresetGesture.POINT_RIGHT:
            expected_left = PresetGesture.POINT_LEFT
        left_lms = mirror_hand_x(lms)
        got_l, conf_l = classify_preset_gesture(DetectedHand("Left", left_lms, 1.0, _to_world(left_lms)))
        assert got_l == expected_left and conf_l >= 0.84, f"Left failed for {preset}: got {got_l}"


def test_roi_filtering_and_roi_motion_gate():
    roi = (0.5, 0.0, 1.0, 0.6)  # Top-right quadrant in mirrored coordinates
    inside_hand = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=0.25, dy=-0.30))
    outside_hand = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_peace_sign()), dx=-0.25, dy=0.15))

    filtered = filter_hands_in_roi([inside_hand, outside_hand], roi)
    assert len(filtered) == 1 and filtered[0].handedness == "Right"

    # Motion ONLY on left half (outside mirrored ROI x=[0.5..1.0], which is raw x=[0.0..0.5]!)
    # Wait: compute_frame_motion_score receives RAW unmirrored BGR + raw ROI or mirrored ROI
    img_a = np.full((120, 160, 3), 80, dtype=np.uint8)
    img_b = img_a.copy()
    # Change only pixels in raw right half (x=80..160) while ROI checks raw left half (0.0..0.5)
    img_b[:, 85:155] = 220
    assert compute_frame_motion_score(img_a, img_b, roi_raw=(0.0, 0.0, 0.5, 1.0)) == 0.0
    assert compute_frame_motion_score(img_a, img_b, roi_raw=(0.5, 0.0, 1.0, 1.0)) > 50.0


def test_system_actions_config_roundtrip_and_auto_pause(tmp_path: Path):
    assert len(SYSTEM_ACTION_META) >= 10
    assert parse_shortcut_combo("Ctrl+Shift+M") is not None
    assert should_auto_pause_process("Zoom.exe") is True
    assert should_auto_pause_process("ms-teams.exe") is True
    assert should_auto_pause_process("chrome.exe") is False

    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    cfg.settings.roi_enabled = True
    cfg.settings.detection_roi = [0.2, 0.1, 0.85, 0.75]
    cfg.settings.sound_feedback_enabled = True
    cfg.settings.auto_pause_on_meeting = True
    cfg.bindings.append(
        AppBinding(
            id="sys1",
            name="Play/Pause",
            enabled=True,
            target=AppTarget(
                display_name="Play / Pause nhạc & video",
                exe_path="",
                process_name="",
                system_action=SystemActionKind.MEDIA_PLAY_PAUSE,
            ),
            pose=PoseTemplate(hand_mode=HandMode.EITHER, preset=PresetGesture.OPEN_PALM),
        )
    )
    store.save(cfg)
    reloaded = store.load()
    assert reloaded.settings.roi_enabled is True
    assert reloaded.settings.detection_roi == [0.2, 0.1, 0.85, 0.75]
    assert reloaded.bindings[0].target.system_action == SystemActionKind.MEDIA_PLAY_PAUSE

    # Export / Import backup roundtrip
    backup_file = tmp_path / "backup.json"
    store.export_to(reloaded, backup_file)
    imported = store.import_from(backup_file)
    assert imported.settings.detection_roi == [0.2, 0.1, 0.85, 0.75]
    assert len(imported.bindings) == 1


def test_camera_preview_roi_drag_and_resize(qtbot):
    from PySide6.QtCore import QPoint, Qt
    from gesture_switch.ui.preview_widget import CameraPreviewWidget

    widget = CameraPreviewWidget()
    qtbot.addWidget(widget)
    widget.resize(400, 300)
    widget.show()
    widget.set_roi(True, [0.25, 0.25, 0.75, 0.75], editable=True)
    widget.repaint()

    emitted: list[list[float]] = []
    widget.roi_changed.connect(emitted.append)

    # Drag interior center (200, 150) right by +40px (+0.10) and down by +30px (+0.10)
    qtbot.mousePress(widget, Qt.MouseButton.LeftButton, pos=QPoint(200, 150))
    qtbot.mouseMove(widget, pos=QPoint(240, 180))
    qtbot.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=QPoint(240, 180))

    assert len(emitted) == 1
    x1, y1, x2, y2 = emitted[0]
    assert abs(x1 - 0.35) < 0.03
    assert abs(y1 - 0.35) < 0.03
    assert abs((x2 - x1) - 0.50) < 0.03

    # Resize bottom-right corner inward past min-size should clamp to >= 0.15
    br_x = int(x2 * 400)
    br_y = int(y2 * 300)
    qtbot.mousePress(widget, Qt.MouseButton.LeftButton, pos=QPoint(br_x, br_y))
    qtbot.mouseMove(widget, pos=QPoint(10, 10))
    qtbot.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    nx1, ny1, nx2, ny2 = widget.roi()
    assert (nx2 - nx1) >= 0.149
    assert (ny2 - ny1) >= 0.149


def test_preset_grid_shows_20_presets_and_used_badge(qtbot):
    from gesture_switch.ui.recorder_dialogs import PresetGridWidget

    picked: list[PresetGesture] = []
    grid = PresetGridWidget(
        on_selected=picked.append,
        used_presets={PresetGesture.ROCK_ON: "Mở Spotify"},
    )
    qtbot.addWidget(grid)
    assert len(grid._buttons) == 20
    assert "Đang dùng: Mở Spotify" in grid._buttons[PresetGesture.ROCK_ON].text()
    assert "Đang dùng:" not in grid._buttons[PresetGesture.VULCAN].text()

    grid._buttons[PresetGesture.VULCAN].click()
    assert picked == [PresetGesture.VULCAN]


def test_repeatable_system_action_triggers_and_routes_in_app(qtbot, tmp_path: Path, monkeypatch):
    from PySide6.QtCore import QObject, Signal
    from gesture_switch.app import GestureSwitchApp

    class _FakeCam(QObject):
        hand_frame_ready = Signal(object)
        preview_available = Signal()
        status_changed = Signal(str, str)

        def __init__(self):
            super().__init__()
            self.roi_calls = []

        def start(self):
            pass

        def stop(self):
            pass

        def wait(self, _ms=0):
            return True

        def set_paused(self, _p):
            pass

        def set_preview_enabled(self, _e):
            pass

        def set_camera_index(self, _i):
            pass

        def set_roi(self, enabled, roi):
            self.roi_calls.append((enabled, list(roi)))

        def take_latest_preview(self):
            return None

    class _FakeWM:
        def __init__(self):
            self.launched = []

        def list_switchable_windows(self):
            return []

        def focus_window(self, _hwnd):
            return True

        def focus_or_launch(self, target):
            self.launched.append(target)
            return "launched"

        def set_autostart(self, _e, _c):
            pass

    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    cfg.settings.show_hud = False
    cfg.settings.sound_feedback_enabled = False
    cfg.settings.switch_hold_seconds = 0.2
    cfg.bindings.append(
        AppBinding(
            id="vol_up",
            name="Tăng âm lượng",
            enabled=True,
            target=AppTarget(
                display_name="🔊 Tăng âm lượng",
                exe_path="",
                process_name="Lệnh hệ thống",
                system_action=SystemActionKind.VOLUME_UP,
            ),
            pose=PoseTemplate(hand_mode=HandMode.RIGHT, preset=PresetGesture.THUMBS_UP),
        )
    )
    store.save(cfg)

    executed: list[tuple[SystemActionKind, str]] = []
    monkeypatch.setattr(
        "gesture_switch.app.execute_system_action",
        lambda kind, hk="": executed.append((kind, hk)) or True,
    )

    cam = _FakeCam()
    wm = _FakeWM()
    app = GestureSwitchApp(
        config_store=store,
        window_manager=wm,
        camera_worker=cam,
        enable_tray=False,
        enable_hotkey=False,
    )
    try:
        lms = _make_pose_20(PresetGesture.THUMBS_UP)
        hand = DetectedHand("Right", lms, 1.0, _to_world(lms))
        # Initial hold trigger (>= 200ms) + repeat trigger (>= 420ms later)
        app._on_hand_frame(HandFrame(0, [hand]))
        app._on_hand_frame(HandFrame(250, [hand]))
        app._on_hand_frame(HandFrame(720, [hand]))

        assert len(executed) == 2
        assert executed[0] == (SystemActionKind.VOLUME_UP, "")
        assert wm.launched == []
    finally:
        app.shutdown()
