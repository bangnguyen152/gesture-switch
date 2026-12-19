from types import SimpleNamespace

from gesture_switch.gestures.engine import GestureEngine
from gesture_switch.gestures.features import extract_hand_pose_vector, pose_similarity
from gesture_switch.gestures.pose_matcher import PoseMatcher, build_pose_template
from gesture_switch.gestures.smoother import HandLandmarkSmoother
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    DetectedHand,
    HandFrame,
    HandMode,
    Landmark,
    PoseTemplate,
)
from gesture_switch.storage.config_store import ConfigStore
from gesture_switch.vision.camera_worker import convert_mediapipe_result
from tests.conftest import make_peace_sign, shift_and_scale


def _to_world_meters(lms: list[Landmark]) -> list[Landmark]:
    # Convert synthetic [0..1] landmarks into metric world coordinates centered at palm (~0.18m span)
    cx = sum(p.x for p in lms) / len(lms)
    cy = sum(p.y for p in lms) / len(lms)
    return [Landmark((p.x - cx) * 0.25, (p.y - cy) * 0.25, p.z * 0.25) for p in lms]


def test_convert_mediapipe_result_extracts_and_mirrors_3d_world_landmarks():
    lms_2d = [SimpleNamespace(x=0.25, y=0.5, z=0.0) for _ in range(21)]
    lms_3d = [SimpleNamespace(x=0.04, y=-0.02, z=-0.01) for _ in range(21)]
    mp_res = SimpleNamespace(
        hand_landmarks=[lms_2d],
        hand_world_landmarks=[lms_3d],
        handedness=[[SimpleNamespace(category_name="Right", score=0.96)]],
    )
    frame = convert_mediapipe_result(mp_res, timestamp_ms=100, from_mirrored_frame=False)
    assert len(frame.hands) == 1
    hand = frame.hands[0]
    assert hand.handedness == "Right"
    assert hand.world_landmarks is not None and len(hand.world_landmarks) == 21
    # Unmirrored world X=+0.04 mirrors to -0.04 to stay consistent with mirrored 2D X=0.75
    assert abs(hand.world_landmarks[0].x - (-0.04)) < 1e-6
    assert abs(hand.world_landmarks[0].y - (-0.02)) < 1e-6


def test_one_euro_smoother_dampens_static_jitter_and_resets_after_gap():
    smoother = HandLandmarkSmoother()
    base = make_peace_sign()
    world_base = _to_world_meters(base)

    # Feed 10 jittery static frames (+/- 0.015 screen jitter)
    xs_out: list[float] = []
    for i in range(10):
        jitter = 0.015 if i % 2 == 0 else -0.015
        noisy_2d = [Landmark(p.x + jitter, p.y, p.z) for p in base]
        noisy_3d = [Landmark(p.x + jitter * 0.2, p.y, p.z) for p in world_base]
        out = smoother.smooth(HandFrame(i * 40, [DetectedHand("Right", noisy_2d, 1.0, noisy_3d)]))
        xs_out.append(out.hands[0].landmarks[8].x)

    # Filtered oscillation amplitude should be noticeably smaller than raw +/-0.015 (0.03 peak-to-peak)
    peak_to_peak = max(xs_out[-4:]) - min(xs_out[-4:])
    assert peak_to_peak < 0.020

    # After a >350ms disappearance gap, filter snaps cleanly to the new position (no stale drag)
    far_hand = shift_and_scale(base, dx=0.35)
    out_after_gap = smoother.smooth(HandFrame(2000, [DetectedHand("Right", far_hand, 1.0, world_base)]))
    assert abs(out_after_gap.hands[0].landmarks[0].x - far_hand[0].x) < 1e-5


def test_3d_pose_matching_resists_aspect_ratio_distortion():
    # Record pose using true 3D metric world_landmarks
    world_peace = _to_world_meters(make_peace_sign())
    rec_frames = [
        HandFrame(i * 40, [DetectedHand("Right", make_peace_sign(), 1.0, world_peace)])
        for i in range(15)
    ]
    rec = build_pose_template(rec_frames, HandMode.EITHER, existing_bindings=[])
    assert rec.stable is True and rec.template is not None
    assert rec.template.space == "world_3d"

    binding = AppBinding(
        id="b3d",
        name="3D Peace",
        enabled=True,
        target=AppTarget("Chrome", r"C:\chrome.exe", "chrome.exe"),
        pose=rec.template,
    )
    matcher = PoseMatcher(bindings=[binding], hold_seconds=0.4)

    # Live frame has heavily squashed 2D landmarks (simulating extreme 16:9 edge distortion)
    # BUT intact 3D world_landmarks -> MUST still match cleanly via 3D!
    squashed_2d = [Landmark(p.x * 0.5 + 0.45, p.y * 1.35 - 0.1, p.z) for p in make_peace_sign()]
    matcher.process(HandFrame(0, [DetectedHand("Right", squashed_2d, 1.0, world_peace)]))
    ev, _ = matcher.process(HandFrame(450, [DetectedHand("Right", squashed_2d, 1.0, world_peace)]))
    assert ev is not None and ev.binding_id == "b3d"


def test_hold_grace_window_survives_brief_frame_dropout():
    world_peace = _to_world_meters(make_peace_sign())
    vec = extract_hand_pose_vector(world_peace, "Right", mirror_to_canonical=True).tolist()
    binding = AppBinding(
        id="b1",
        name="Peace",
        enabled=True,
        target=AppTarget("Chrome", r"C:\chrome.exe", "chrome.exe"),
        pose=PoseTemplate(hand_mode=HandMode.EITHER, single_vec=vec, space="world_3d"),
    )
    matcher = PoseMatcher(bindings=[binding], hold_seconds=0.5, hold_grace_seconds=0.16)
    hand = DetectedHand("Right", make_peace_sign(), 1.0, world_peace)

    matcher.process(HandFrame(0, [hand]))
    ev1, prog1 = matcher.process(HandFrame(300, [hand]))
    assert ev1 is None and prog1 is not None and prog1.progress >= 0.55

    # 2 dropped frames (80ms gap < 160ms grace window) -> hold must NOT reset!
    ev_drop, prog_drop = matcher.process(HandFrame(340, []))
    assert ev_drop is None and prog_drop is not None and prog_drop.progress >= 0.55

    # Hand returns at 520ms -> finishes hold smoothly and triggers!
    ev2, _ = matcher.process(HandFrame(520, [hand]))
    assert ev2 is not None and ev2.binding_id == "b1"


def test_legacy_config_pose_without_space_defaults_to_screen_2d(tmp_path):
    import json

    path = tmp_path / "config.json"
    vec = extract_hand_pose_vector(make_peace_sign(), "Right", mirror_to_canonical=True).tolist()
    legacy = {
        "version": 2,
        "settings": {},
        "switch_left": {"action": "switch_left", "enabled": True, "pose": None},
        "switch_right": {"action": "switch_right", "enabled": True, "pose": None},
        "bindings": [
            {
                "id": "old",
                "name": "Legacy 2D",
                "enabled": True,
                "target": {"display_name": "Chrome", "exe_path": r"C:\chrome.exe", "process_name": "chrome.exe"},
                "pose": {"hand_mode": "either", "single_vec": vec},
            }
        ],
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    cfg = ConfigStore(path).load()
    assert cfg.bindings[0].pose.space == "screen_2d"
