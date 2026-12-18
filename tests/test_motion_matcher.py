from gesture_switch.gestures.engine import GestureEngine
from gesture_switch.gestures.motion_matcher import (
    MotionMatcher,
    build_motion_template,
)
from gesture_switch.models import (
    DetectedHand,
    HandFrame,
    HandMode,
    SwitchAction,
)
from gesture_switch.storage.config_store import create_default_config
from tests.conftest import (
    make_fist,
    make_open_palm,
    make_peace_sign,
    mirror_hand_x,
    shift_and_scale,
)


def _make_swipe_clip(
    landmarks_fn,
    handedness: str = "Right",
    start_x: float = 0.2,
    end_x: float = -0.2,
    start_ms: int = 0,
    steps: int = 10,
    step_ms: int = 35,
    extra_hand: DetectedHand | None = None,
) -> list[HandFrame]:
    frames: list[HandFrame] = []
    for i in range(steps):
        t = i / max(steps - 1, 1)
        dx = start_x + (end_x - start_x) * t
        lm = shift_and_scale(landmarks_fn(), dx=dx)
        if handedness == "Left":
            lm = mirror_hand_x(shift_and_scale(landmarks_fn(), dx=-dx))
        hands = [DetectedHand(handedness, lm)]
        if extra_hand is not None:
            hands.append(extra_hand)
        frames.append(HandFrame(start_ms + i * step_ms, hands))
    return frames


def _make_both_swipe_clip(
    start_x: float = 0.2,
    end_x: float = -0.2,
    start_ms: int = 0,
    steps: int = 10,
    step_ms: int = 35,
) -> list[HandFrame]:
    frames: list[HandFrame] = []
    for i in range(steps):
        t = i / max(steps - 1, 1)
        dx = start_x + (end_x - start_x) * t
        lh = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_peace_sign()), dx=dx - 0.12))
        rh = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=dx + 0.12))
        frames.append(HandFrame(start_ms + i * step_ms, [lh, rh]))
    return frames


def test_custom_recorded_two_finger_swipe_matches_and_rejects_wrong_posture():
    left_clips = [_make_swipe_clip(make_peace_sign, "Right", 0.22, -0.22) for _ in range(3)]
    right_clips = [_make_swipe_clip(make_peace_sign, "Right", -0.22, 0.22) for _ in range(3)]

    left_res = build_motion_template(SwitchAction.SWITCH_LEFT, HandMode.EITHER, left_clips)
    right_res = build_motion_template(
        SwitchAction.SWITCH_RIGHT, HandMode.EITHER, right_clips, opposite_template=left_res.template
    )
    assert left_res.template is not None and right_res.template is not None
    assert right_res.collision_warning is None

    matcher = MotionMatcher(left_res.template, right_res.template)

    events = [matcher.process(f) for f in _make_swipe_clip(make_peace_sign, "Right", 0.22, -0.22, start_ms=0)]
    triggered = [e for e in events if e is not None]
    assert len(triggered) == 1 and triggered[0].kind == "switch_left"

    matcher.process(HandFrame(1000, []))
    fist_events = [matcher.process(f) for f in _make_swipe_clip(make_fist, "Right", 0.22, -0.22, start_ms=1100)]
    assert all(e is None for e in fist_events)


def test_return_stroke_does_not_trigger_opposite_swipe():
    cfg = create_default_config()
    matcher = MotionMatcher(cfg.switch_left, cfg.switch_right, cooldown_seconds=0.55)

    # Swipe right -> left (0..280ms)
    swipe_left_frames = _make_swipe_clip(make_open_palm, "Right", 0.22, -0.22, start_ms=0, steps=9, step_ms=35)
    # Realistic brief apex pause at t=320..360ms, followed by return stroke left -> right
    # spanning PAST the 550ms cooldown (up to 920ms)! Must NOT preload buffer and fire switch_right.
    apex_pause = [
        HandFrame(320, [DetectedHand("Right", shift_and_scale(make_open_palm(), dx=-0.22))]),
        HandFrame(360, [DetectedHand("Right", shift_and_scale(make_open_palm(), dx=-0.22))]),
    ]
    return_frames = _make_swipe_clip(make_open_palm, "Right", -0.22, 0.22, start_ms=400, steps=14, step_ms=40)

    events = [matcher.process(f) for f in swipe_left_frames + apex_pause + return_frames]
    triggered = [e.kind for e in events if e is not None]
    assert triggered == ["switch_left"]


def test_fidgeting_second_hand_does_not_lock_out_swiping_hand_reset():
    cfg = create_default_config()
    matcher = MotionMatcher(cfg.switch_left, cfg.switch_right, cooldown_seconds=0.55)

    # First swipe with Right hand (0..280ms) -> triggers switch_left
    first_swipe = _make_swipe_clip(make_open_palm, "Right", 0.22, -0.22, start_ms=0, steps=9, step_ms=35)
    ev1 = [e.kind for f in first_swipe if (e := matcher.process(f)) is not None]
    assert ev1 == ["switch_left"]

    # During & after cooldown (350..950ms), Right hand rests at start (+0.22) while Left hand fidgets continuously!
    for i in range(15):
        ts = 350 + i * 45
        left_x = -0.25 + (0.04 if i % 2 == 0 else -0.04)
        fidget_left = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_fist()), dx=left_x))
        still_right = DetectedHand("Right", shift_and_scale(make_open_palm(), dx=0.22))
        assert matcher.process(HandFrame(ts, [fidget_left, still_right])) is None

    # Second swipe with Right hand (1050..1365ms) while Left still fidgets -> MUST trigger switch_left again!
    second_events = []
    for i in range(10):
        ts = 1050 + i * 35
        dx = 0.22 - (0.44 * i / 9.0)
        left_x = -0.25 + (0.04 if i % 2 == 0 else -0.04)
        fidget_left = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_fist()), dx=left_x))
        swiping_right = DetectedHand("Right", shift_and_scale(make_open_palm(), dx=dx))
        ev = matcher.process(HandFrame(ts, [fidget_left, swiping_right]))
        if ev is not None:
            second_events.append(ev.kind)
    assert second_events == ["switch_left"]


def test_resting_other_hand_does_not_block_single_hand_motion():
    cfg = create_default_config()
    matcher = MotionMatcher(cfg.switch_left, cfg.switch_right)
    resting_left = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_fist()), dx=-0.28))

    frames = _make_swipe_clip(
        make_open_palm, "Right", 0.22, -0.22, start_ms=0, extra_hand=resting_left
    )
    triggered = [e.kind for f in frames if (e := matcher.process(f)) is not None]
    assert triggered == ["switch_left"]


def test_two_hand_custom_motion_triggers_only_when_both_hands_move():
    left_clips = [_make_both_swipe_clip(0.20, -0.20) for _ in range(3)]
    right_clips = [_make_both_swipe_clip(-0.20, 0.20) for _ in range(3)]
    l_tpl = build_motion_template(SwitchAction.SWITCH_LEFT, HandMode.BOTH, left_clips).template
    r_tpl = build_motion_template(SwitchAction.SWITCH_RIGHT, HandMode.BOTH, right_clips).template
    assert l_tpl is not None and r_tpl is not None

    matcher = MotionMatcher(l_tpl, r_tpl)

    one_hand_frames = _make_swipe_clip(make_peace_sign, "Right", 0.20, -0.20, start_ms=0)
    assert all(matcher.process(f) is None for f in one_hand_frames)

    both_frames = _make_both_swipe_clip(0.20, -0.20, start_ms=1000)
    triggered = [e.kind for f in both_frames if (e := matcher.process(f)) is not None]
    assert triggered == ["switch_left"]


def test_motion_recorder_warns_when_left_and_right_are_too_similar():
    left_clips = [_make_swipe_clip(make_peace_sign, "Right", 0.22, -0.22) for _ in range(3)]
    l_res = build_motion_template(SwitchAction.SWITCH_LEFT, HandMode.EITHER, left_clips)
    assert l_res.template is not None

    dup_right_res = build_motion_template(
        SwitchAction.SWITCH_RIGHT,
        HandMode.EITHER,
        left_clips,
        opposite_template=l_res.template,
    )
    assert dup_right_res.template is not None
    assert dup_right_res.collision_warning is not None


def test_gesture_engine_suppresses_triggers_when_recording():
    cfg = create_default_config()
    engine = GestureEngine(cfg)
    engine.set_live_trigger_enabled(False)

    frames = _make_swipe_clip(make_open_palm, "Right", 0.22, -0.22, start_ms=0)
    updates = [engine.process(f) for f in frames]
    assert all(u.event is None and u.hold_progress is None for u in updates)
