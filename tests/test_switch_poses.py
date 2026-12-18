from gesture_switch.gestures.engine import GestureEngine
from gesture_switch.gestures.features import extract_hand_pose_vector
from gesture_switch.gestures.pose_matcher import (
    PoseMatcher,
    build_pose_template,
)
from gesture_switch.models import (
    DetectedHand,
    HandFrame,
    HandMode,
    PoseTemplate,
    SwitchAction,
    SwitchPoseBinding,
)
from gesture_switch.storage.config_store import create_default_config
from tests.conftest import make_fist, make_open_palm, make_peace_sign, mirror_hand_x, shift_and_scale


def _switch_pose(action: SwitchAction, landmarks_fn, mode: HandMode = HandMode.EITHER) -> SwitchPoseBinding:
    vec = extract_hand_pose_vector(landmarks_fn(), "Right", mirror_to_canonical=True).tolist()
    return SwitchPoseBinding(
        action=action,
        enabled=True,
        pose=PoseTemplate(hand_mode=mode, single_vec=vec),
    )


def test_switch_pose_triggers_after_short_hold_and_repeats_gently_while_held():
    left_sp = _switch_pose(SwitchAction.SWITCH_LEFT, make_peace_sign)
    right_sp = _switch_pose(SwitchAction.SWITCH_RIGHT, make_fist)
    matcher = PoseMatcher(
        bindings=[],
        switch_left=left_sp,
        switch_right=right_sp,
        switch_hold_seconds=0.35,
        switch_repeat_seconds=0.70,
    )
    hand = DetectedHand("Right", make_peace_sign())

    ev0, prog0 = matcher.process(HandFrame(0, [hand]))
    assert ev0 is None and prog0 is not None and prog0.progress == 0.0

    # Triggers first step at 360ms
    ev1, _ = matcher.process(HandFrame(360, [hand]))
    assert ev1 is not None and ev1.kind == "switch_left"

    # Holding at 700ms (< 700ms repeat) -> no second step yet
    ev2, _ = matcher.process(HandFrame(700, [hand]))
    assert ev2 is None

    # Still holding at 1080ms (>= 700ms after 360ms) -> repeats switch_left smoothly!
    ev3, _ = matcher.process(HandFrame(1080, [hand]))
    assert ev3 is not None and ev3.kind == "switch_left"


def test_resting_other_hand_does_not_block_switch_pose():
    left_sp = _switch_pose(SwitchAction.SWITCH_LEFT, make_peace_sign)
    matcher = PoseMatcher(bindings=[], switch_left=left_sp, switch_hold_seconds=0.35)
    resting_left = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_open_palm()), dx=-0.25))
    active_right = DetectedHand("Right", shift_and_scale(make_peace_sign(), dx=0.20))

    matcher.process(HandFrame(0, [resting_left, active_right]))
    ev, _ = matcher.process(HandFrame(400, [resting_left, active_right]))
    assert ev is not None and ev.kind == "switch_left"


def test_switch_pose_checks_collision_against_opposite_switch_pose():
    existing_left = _switch_pose(SwitchAction.SWITCH_LEFT, make_peace_sign)
    frames = [HandFrame(i * 40, [DetectedHand("Right", make_peace_sign())]) for i in range(15)]
    res = build_pose_template(
        frames,
        HandMode.EITHER,
        existing_bindings=[],
        extra_named_poses=[("Sang app bên trái", existing_left.pose)],
    )
    assert res.stable is True and res.template is not None
    assert res.collisions and res.collisions[0].existing_name == "Sang app bên trái"


def test_gesture_engine_routes_switch_pose_and_suppresses_when_recording():
    cfg = create_default_config()
    cfg.switch_right = _switch_pose(SwitchAction.SWITCH_RIGHT, make_peace_sign)
    engine = GestureEngine(cfg)

    hand = DetectedHand("Right", make_peace_sign())
    engine.set_live_trigger_enabled(False)
    assert engine.process(HandFrame(0, [hand])).event is None
    assert engine.process(HandFrame(500, [hand])).event is None

    engine.set_live_trigger_enabled(True)
    engine.process(HandFrame(1000, [hand]))
    upd = engine.process(HandFrame(1400, [hand]))
    assert upd.event is not None and upd.event.kind == "switch_right"
