from gesture_switch.gestures.features import (
    canonical_open_palm_vector,
    extract_hand_pose_vector,
    extract_relative_wrist_vector,
    pose_similarity,
    resample_trajectory,
    trajectory_similarity,
)
from gesture_switch.models import DetectedHand
from tests.conftest import (
    make_fist,
    make_open_palm,
    make_peace_sign,
    mirror_hand_x,
    shift_and_scale,
)


def test_pose_vector_is_translation_and_scale_invariant():
    a = extract_hand_pose_vector(make_peace_sign(), "Right")
    shifted = shift_and_scale(make_peace_sign(), dx=0.35, dy=-0.2, scale=1.8)
    b = extract_hand_pose_vector(shifted, "Right")
    assert pose_similarity(a, b) > 0.98


def test_pose_vector_matches_left_and_right_hands_when_canonical():
    right_vec = extract_hand_pose_vector(
        make_peace_sign(), "Right", mirror_to_canonical=True
    )
    left_lm = mirror_hand_x(make_peace_sign())
    left_vec = extract_hand_pose_vector(left_lm, "Left", mirror_to_canonical=True)
    assert pose_similarity(right_vec, left_vec) > 0.98


def test_distinct_poses_separate_clearly():
    palm = extract_hand_pose_vector(make_open_palm(), "Right")
    peace = extract_hand_pose_vector(make_peace_sign(), "Right")
    fist = extract_hand_pose_vector(make_fist(), "Right")
    assert pose_similarity(palm, fist) < 0.72
    assert pose_similarity(peace, fist) < 0.78
    assert pose_similarity(palm, peace) < 0.85
    assert pose_similarity(palm, canonical_open_palm_vector()) > 0.95


def test_relative_wrist_vector_captures_two_hand_spacing():
    left_hand = DetectedHand("Left", shift_and_scale(mirror_hand_x(make_open_palm()), dx=-0.25))
    right_hand = DetectedHand("Right", shift_and_scale(make_open_palm(), dx=0.25))
    rel = extract_relative_wrist_vector(left_hand, right_hand)
    assert rel.shape == (3,)
    assert rel[0] > 0.5


def test_trajectory_resampling_and_opposite_direction_rejection():
    left_pts = [(0.8 - 0.05 * i, 0.5) for i in range(10)]
    right_pts = [(0.2 + 0.05 * i, 0.5) for i in range(10)]
    t_l, dxl, dyl, len_l = resample_trajectory(left_pts, 16)
    t_r, dxr, dyr, len_r = resample_trajectory(right_pts, 16)
    assert t_l.shape == (16, 2)
    assert len_l > 0.4 and dxl < -0.4
    assert trajectory_similarity(t_l, t_l, dxl, dyl, dxl, dyl) > 0.99
    assert trajectory_similarity(t_l, t_r, dxl, dyl, dxr, dyr) < 0.25
