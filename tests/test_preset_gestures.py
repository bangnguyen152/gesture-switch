from pathlib import Path

from gesture_switch.gestures.pose_matcher import PoseMatcher, compare_pose_templates
from gesture_switch.gestures.preset_gestures import (
    PRESET_META,
    classify_preset_gesture,
)
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    DetectedHand,
    HandFrame,
    HandMode,
    Landmark,
    PoseTemplate,
    PresetGesture,
    SwitchAction,
    SwitchPoseBinding,
)
from gesture_switch.storage.config_store import ConfigStore
from tests.conftest import make_fist, make_open_palm, make_peace_sign, mirror_hand_x


def _to_world(lms: list[Landmark]) -> list[Landmark]:
    cx = sum(p.x for p in lms) / len(lms)
    cy = sum(p.y for p in lms) / len(lms)
    return [Landmark((p.x - cx) * 0.24, (p.y - cy) * 0.24, p.z * 0.24) for p in lms]


def _make_custom_fingers(
    thumb_up: bool = False,
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    ok_pinch: bool = False,
) -> list[Landmark]:
    """Build clean anatomical right-hand landmarks with exact extended/curled fingers."""
    pts = [(p.x, p.y, p.z) for p in make_open_palm()]

    def curl_finger(mcp: int, pip: int, dip: int, tip: int, x: float):
        pts[pip] = (x, 0.60, -0.02)
        pts[dip] = (x, 0.66, -0.02)
        pts[tip] = (x, 0.70, -0.01)

    if ok_pinch:
        # Thumb tip touches index tip forming a clear circle; middle/ring/pinky extended
        pts[2] = (0.43, 0.63, -0.01)
        pts[3] = (0.42, 0.57, -0.02)
        pts[4] = (0.44, 0.51, -0.02)
        pts[6] = (0.45, 0.51, -0.01)
        pts[7] = (0.45, 0.49, -0.02)
        pts[8] = (0.445, 0.51, -0.02)
    else:
        if not thumb_up:
            pts[3] = (0.47, 0.64, -0.03)
            pts[4] = (0.52, 0.63, -0.04)
        else:
            # Distinct upright thumb
            pts[2] = (0.41, 0.64, -0.01)
            pts[3] = (0.37, 0.55, -0.01)
            pts[4] = (0.35, 0.44, -0.01)

        if not index_up:
            curl_finger(5, 6, 7, 8, 0.46)
        if not middle_up:
            curl_finger(9, 10, 11, 12, 0.50)
        if not ring_up:
            curl_finger(13, 14, 15, 16, 0.54)
        if not pinky_up:
            curl_finger(17, 18, 19, 20, 0.58)

    return [Landmark(x, y, z) for x, y, z in pts]


def test_preset_classifier_distinguishes_all_10_iconic_gestures():
    assert len(PRESET_META) >= 10
    cases = [
        (PresetGesture.POINTING_UP, _make_custom_fingers(index_up=True)),
        (PresetGesture.PEACE, make_peace_sign()),
        (PresetGesture.THREE_FINGERS, _make_custom_fingers(index_up=True, middle_up=True, ring_up=True)),
        (PresetGesture.FOUR_FINGERS, _make_custom_fingers(index_up=True, middle_up=True, ring_up=True, pinky_up=True)),
        (PresetGesture.OPEN_PALM, make_open_palm()),
        (PresetGesture.FIST, make_fist()),
        (PresetGesture.THUMBS_UP, _make_custom_fingers(thumb_up=True)),
        (PresetGesture.OK_SIGN, _make_custom_fingers(ok_pinch=True, middle_up=True, ring_up=True, pinky_up=True)),
        (PresetGesture.ROCK_ON, _make_custom_fingers(index_up=True, pinky_up=True)),
        (PresetGesture.SHAKA, _make_custom_fingers(thumb_up=True, pinky_up=True)),
    ]
    for expected, lms in cases:
        hand_r = DetectedHand("Right", lms, 1.0, _to_world(lms))
        got_r, conf_r = classify_preset_gesture(hand_r)
        assert got_r == expected and conf_r >= 0.85, f"Right failed for {expected}: got {got_r} ({conf_r})"

        # Same gesture on mirrored Left hand must also classify identically!
        left_lms = mirror_hand_x(lms)
        hand_l = DetectedHand("Left", left_lms, 1.0, _to_world(left_lms))
        got_l, conf_l = classify_preset_gesture(hand_l)
        assert got_l == expected and conf_l >= 0.85, f"Left failed for {expected}: got {got_l} ({conf_l})"


def test_preset_binding_triggers_in_pose_matcher_for_1_hand_and_2_hands():
    rock_app = AppBinding(
        id="rock",
        name="Rock Spotify",
        enabled=True,
        target=AppTarget("Spotify", r"C:\Apps\Spotify.exe", "Spotify.exe"),
        pose=PoseTemplate(hand_mode=HandMode.RIGHT, preset=PresetGesture.ROCK_ON),
    )
    left_switch = SwitchPoseBinding(
        action=SwitchAction.SWITCH_LEFT,
        enabled=True,
        pose=PoseTemplate(hand_mode=HandMode.LEFT, preset=PresetGesture.THUMBS_UP),
    )
    both_ok = AppBinding(
        id="both_ok",
        name="2-Hand OK",
        enabled=True,
        target=AppTarget("VS Code", r"C:\Apps\Code.exe", "Code.exe"),
        pose=PoseTemplate(hand_mode=HandMode.BOTH, preset=PresetGesture.OK_SIGN),
    )

    matcher = PoseMatcher(
        bindings=[rock_app, both_ok],
        switch_left=left_switch,
        hold_seconds=0.4,
        switch_hold_seconds=0.3,
    )

    # Right hand Rock triggers Spotify
    rock_lms = _make_custom_fingers(index_up=True, pinky_up=True)
    rock_hand = DetectedHand("Right", rock_lms, 1.0, _to_world(rock_lms))
    matcher.process(HandFrame(0, [rock_hand]))
    ev, _ = matcher.process(HandFrame(450, [rock_hand]))
    assert ev is not None and ev.binding_id == "rock"

    # Left hand Thumbs Up triggers switch_left
    thumb_l = mirror_hand_x(_make_custom_fingers(thumb_up=True))
    left_thumb = DetectedHand("Left", thumb_l, 1.0, _to_world(thumb_l))
    matcher.process(HandFrame(700, [left_thumb]))
    ev_sw, _ = matcher.process(HandFrame(1050, [left_thumb]))
    assert ev_sw is not None and ev_sw.kind == "switch_left"

    # Both hands OK triggers both_ok
    ok_r = _make_custom_fingers(ok_pinch=True, middle_up=True, ring_up=True, pinky_up=True)
    ok_l = mirror_hand_x(ok_r)
    h_l = DetectedHand("Left", ok_l, 1.0, _to_world(ok_l))
    h_r = DetectedHand("Right", ok_r, 1.0, _to_world(ok_r))
    matcher.process(HandFrame(1500, [h_l, h_r]))
    ev_2h, _ = matcher.process(HandFrame(1950, [h_l, h_r]))
    assert ev_2h is not None and ev_2h.binding_id == "both_ok"


def test_preset_collision_and_config_roundtrip(tmp_path: Path):
    p1 = PoseTemplate(hand_mode=HandMode.EITHER, preset=PresetGesture.ROCK_ON)
    p2 = PoseTemplate(hand_mode=HandMode.RIGHT, preset=PresetGesture.ROCK_ON)
    p3 = PoseTemplate(hand_mode=HandMode.RIGHT, preset=PresetGesture.SHAKA)
    assert compare_pose_templates(p1, p2) == 1.0
    assert compare_pose_templates(p1, p3) == 0.0

    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    cfg.switch_right = SwitchPoseBinding(
        action=SwitchAction.SWITCH_RIGHT,
        enabled=True,
        pose=PoseTemplate(hand_mode=HandMode.RIGHT, preset=PresetGesture.POINTING_UP),
    )
    cfg.bindings.append(
        AppBinding(
            id="b_ok",
            name="OK Chrome",
            enabled=True,
            target=AppTarget("Chrome", r"C:\chrome.exe", "chrome.exe"),
            pose=PoseTemplate(hand_mode=HandMode.EITHER, preset=PresetGesture.OK_SIGN),
        )
    )
    store.save(cfg)
    reloaded = store.load()
    assert reloaded.switch_right.pose is not None
    assert reloaded.switch_right.pose.preset == PresetGesture.POINTING_UP
    assert reloaded.bindings[0].pose.preset == PresetGesture.OK_SIGN
