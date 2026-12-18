from gesture_switch.gestures.features import (
    extract_hand_pose_vector,
    extract_relative_wrist_vector,
)
from gesture_switch.gestures.pose_matcher import (
    PoseMatcher,
    build_pose_template,
)
from gesture_switch.models import (
    AppBinding,
    AppTarget,
    DetectedHand,
    HandFrame,
    HandMode,
    PoseTemplate,
)
from tests.conftest import (
    make_fist,
    make_open_palm,
    make_peace_sign,
    mirror_hand_x,
    shift_and_scale,
)


def _peace_binding(bid: str = "peace", mode: HandMode = HandMode.EITHER) -> AppBinding:
    vec = extract_hand_pose_vector(make_peace_sign(), "Right", mirror_to_canonical=True).tolist()
    return AppBinding(
        id=bid,
        name="Peace Chrome",
        enabled=True,
        target=AppTarget("Chrome", r"C:\Apps\chrome.exe", "chrome.exe"),
        pose=PoseTemplate(hand_mode=mode, single_vec=vec),
    )


def _both_peace_binding(bid: str = "both_peace") -> AppBinding:
    left_h = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_peace_sign()), dx=-0.22))
    right_h = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=0.22))
    l_vec = extract_hand_pose_vector(left_h.landmarks, "Left", mirror_to_canonical=False).tolist()
    r_vec = extract_hand_pose_vector(right_h.landmarks, "Right", mirror_to_canonical=False).tolist()
    rel = extract_relative_wrist_vector(left_h, right_h).tolist()
    return AppBinding(
        id=bid,
        name="Both Peace Code",
        enabled=True,
        target=AppTarget("VS Code", r"C:\Apps\Code.exe", "Code.exe"),
        pose=PoseTemplate(
            hand_mode=HandMode.BOTH,
            left_vec=l_vec,
            right_vec=r_vec,
            rel_wrist_vec=rel,
        ),
    )


def test_single_hand_pose_triggers_after_hold_and_requires_release():
    matcher = PoseMatcher(bindings=[_peace_binding()], hold_seconds=0.5, cooldown_seconds=1.5)
    hand = DetectedHand("Right", make_peace_sign())

    ev0, prog0 = matcher.process(HandFrame(0, [hand]))
    assert ev0 is None and prog0 is not None and prog0.progress == 0.0

    ev1, prog1 = matcher.process(HandFrame(250, [hand]))
    assert ev1 is None and prog1 is not None and 0.45 <= prog1.progress <= 0.55

    ev2, _ = matcher.process(HandFrame(520, [hand]))
    assert ev2 is not None and ev2.kind == "launch_app" and ev2.binding_id == "peace"

    # Continue holding past 1.5s cooldown without releasing -> must NOT re-trigger
    for ts in (1000, 1800, 2200, 2600):
        ev, _ = matcher.process(HandFrame(ts, [hand]))
        assert ev is None

    # Release (no hands), then hold again -> triggers a second time
    matcher.process(HandFrame(2700, []))
    matcher.process(HandFrame(2800, [hand]))
    ev_again, _ = matcher.process(HandFrame(3350, [hand]))
    assert ev_again is not None and ev_again.binding_id == "peace"


def test_moving_hand_never_triggers_static_pose():
    matcher = PoseMatcher(bindings=[_peace_binding()], hold_seconds=0.5)
    for i in range(16):
        dx = -0.35 + i * 0.045
        hand = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=dx))
        ev, prog = matcher.process(HandFrame(i * 40, [hand]))
        assert ev is None
        if i >= 2:
            assert prog is None


def test_two_hand_pose_takes_priority_over_single_hand_pose():
    matcher = PoseMatcher(
        bindings=[_peace_binding("single_peace"), _both_peace_binding("both_peace")],
        hold_seconds=0.5,
    )
    left_h = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_peace_sign()), dx=-0.22))
    right_h = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=0.22))

    matcher.process(HandFrame(0, [left_h, right_h]))
    matcher.process(HandFrame(250, [left_h, right_h]))
    ev, _ = matcher.process(HandFrame(550, [left_h, right_h]))
    assert ev is not None and ev.binding_id == "both_peace"


def test_resting_other_hand_does_not_block_single_hand_pose():
    matcher = PoseMatcher(bindings=[_peace_binding("peace")], hold_seconds=0.5)
    resting_left = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_fist()), dx=-0.25))
    active_right = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=0.2))

    matcher.process(HandFrame(0, [resting_left, active_right]))
    matcher.process(HandFrame(250, [resting_left, active_right]))
    ev, _ = matcher.process(HandFrame(550, [resting_left, active_right]))
    assert ev is not None and ev.binding_id == "peace"


def test_pose_recorder_rejects_shaky_capture_and_warns_on_collision():
    shaky_frames = [
        HandFrame(
            i * 50,
            [DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=(0.12 if i % 2 == 0 else -0.12)))],
        )
        for i in range(20)
    ]
    shaky_res = build_pose_template(shaky_frames, HandMode.EITHER, existing_bindings=[])
    assert shaky_res.stable is False
    assert shaky_res.template is None
    assert shaky_res.error is not None

    steady_frames = [
        HandFrame(i * 50, [DetectedHand("Right", make_peace_sign())])
        for i in range(20)
    ]
    existing = [_peace_binding("existing_peace")]
    ok_res = build_pose_template(steady_frames, HandMode.EITHER, existing_bindings=existing)
    assert ok_res.stable is True
    assert ok_res.template is not None
    assert len(ok_res.collisions) == 1
    assert ok_res.collisions[0].existing_id == "existing_peace"


def test_left_pose_and_either_pose_collision_is_exact():
    # Important #7: Recording a LEFT-only pose identical to an existing EITHER pose
    # must report near-1.0 similarity (not degraded by raw vs canonical mismatch).
    left_frames = [
        HandFrame(i * 50, [DetectedHand("Left", mirror_hand_x(make_peace_sign()))])
        for i in range(15)
    ]
    existing = [_peace_binding("existing_either", mode=HandMode.EITHER)]
    res = build_pose_template(left_frames, HandMode.LEFT, existing_bindings=existing)
    assert res.stable is True and res.template is not None
    assert res.collisions and res.collisions[0].similarity > 0.98
