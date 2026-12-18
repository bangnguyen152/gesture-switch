"""1-hand and 2-hand custom dynamic swipe matching, recording, and anti-bounce-back."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gesture_switch.gestures.features import (
    extract_hand_pose_vector,
    palm_center,
    pose_similarity,
    resample_trajectory,
    trajectory_similarity,
)
from gesture_switch.gestures.pose_matcher import hand_modes_overlap
from gesture_switch.models import (
    DetectedHand,
    GestureEvent,
    HandFrame,
    HandMode,
    MotionTemplate,
    MotionTrack,
    SwitchAction,
)


@dataclass(slots=True)
class MotionRecordResult:
    template: MotionTemplate | None
    error: str | None = None
    collision_warning: str | None = None


@dataclass(slots=True)
class _HandSample:
    timestamp_ms: int
    x: float
    y: float
    canonical_vec: np.ndarray
    raw_vec: np.ndarray


def _select_hands_by_side(hands: Sequence[DetectedHand]) -> dict[str, DetectedHand]:
    picked: dict[str, DetectedHand] = {}
    for h in hands:
        prev = picked.get(h.handedness)
        if prev is None or h.score > prev.score:
            picked[h.handedness] = h
    return picked


def _score_track(
    samples: Sequence[_HandSample],
    track: MotionTrack,
    use_canonical: bool,
) -> tuple[float, float, float]:
    """Return (combined_score, traj_sim, posture_sim) for a sample window vs MotionTrack."""
    if len(samples) < 4:
        return 0.0, 0.0, 0.0
    pts = [(s.x, s.y) for s in samples]
    traj, dx, dy, path_len = resample_trajectory(pts, num_points=len(track.trajectory))
    net_disp = float((dx * dx + dy * dy) ** 0.5)
    if net_disp < track.min_displacement or path_len < track.min_displacement:
        return 0.0, 0.0, 0.0

    traj_sim = trajectory_similarity(
        traj, track.trajectory, dx, dy, track.net_dx, track.net_dy
    )
    if not track.posture_vec:
        posture_sim = 1.0
    else:
        vecs = [s.canonical_vec if use_canonical else s.raw_vec for s in samples]
        mean_vec = np.mean(np.stack(vecs), axis=0)
        posture_sim = pose_similarity(mean_vec, track.posture_vec)

    combined = 0.55 * traj_sim + 0.45 * posture_sim
    return float(combined), float(traj_sim), float(posture_sim)


def _compare_motion_tracks(a: MotionTrack | None, b: MotionTrack | None) -> float:
    if a is None or b is None:
        return 0.0
    traj_sim = trajectory_similarity(
        a.trajectory, b.trajectory, a.net_dx, a.net_dy, b.net_dx, b.net_dy
    )
    posture_sim = (
        pose_similarity(a.posture_vec, b.posture_vec)
        if a.posture_vec and b.posture_vec
        else 1.0
    )
    return float(0.60 * traj_sim + 0.40 * posture_sim)


def compare_motion_templates(a: MotionTemplate, b: MotionTemplate) -> float:
    if not hand_modes_overlap(a.hand_mode, b.hand_mode):
        return 0.0
    if a.hand_mode == HandMode.BOTH and b.hand_mode == HandMode.BOTH:
        return 0.5 * (
            _compare_motion_tracks(a.left_track, b.left_track)
            + _compare_motion_tracks(a.right_track, b.right_track)
        )
    return _compare_motion_tracks(a.single_track, b.single_track)


class MotionMatcher:
    def __init__(
        self,
        switch_left: MotionTemplate,
        switch_right: MotionTemplate,
        sensitivity: float = 0.65,
        cooldown_seconds: float = 0.55,
        window_ms: int = 500,
    ) -> None:
        self._templates: list[MotionTemplate] = [switch_left, switch_right]
        self._sensitivity = float(np.clip(sensitivity, 0.1, 0.95))
        self._cooldown_ms = int(max(cooldown_seconds, 0.1) * 1000)
        self._window_ms = int(max(window_ms, 200))

        self._buffers: dict[str, deque[_HandSample]] = {
            "Left": deque(maxlen=40),
            "Right": deque(maxlen=40),
        }
        self._cooldown_until_ms: int = 0
        self._locked_sides: set[str] = set()
        self._last_pos: dict[str, tuple[int, float, float]] = {}

    @property
    def _score_threshold(self) -> float:
        # Higher sensitivity -> slightly lower threshold (0.68..0.86)
        return float(0.88 - 0.20 * self._sensitivity)

    @property
    def _posture_floor(self) -> float:
        return float(0.84 - 0.12 * self._sensitivity)

    def update_config(
        self,
        switch_left: MotionTemplate,
        switch_right: MotionTemplate,
        sensitivity: float,
    ) -> None:
        self._templates = [switch_left, switch_right]
        self._sensitivity = float(np.clip(sensitivity, 0.1, 0.95))
        self.reset()

    def reset(self) -> None:
        self._buffers["Left"].clear()
        self._buffers["Right"].clear()
        self._last_pos.clear()
        self._cooldown_until_ms = 0
        self._locked_sides.clear()

    def _instant_speed(self, side: str, ts: int, x: float, y: float) -> float:
        prev = self._last_pos.get(side)
        self._last_pos[side] = (ts, x, y)
        if prev is None:
            return 0.0
        dt = max((ts - prev[0]) / 1000.0, 1e-3)
        dist = ((x - prev[1]) ** 2 + (y - prev[2]) ** 2) ** 0.5
        return float(dist / dt)

    def _evaluate_template(
        self,
        template: MotionTemplate,
        active_sides: Sequence[str],
    ) -> tuple[float, float, float, set[str]]:
        if template.hand_mode == HandMode.BOTH:
            if (
                "Left" not in active_sides
                or "Right" not in active_sides
                or template.left_track is None
                or template.right_track is None
            ):
                return 0.0, 0.0, 0.0, set()
            ls, lt, lp = _score_track(
                list(self._buffers["Left"]), template.left_track, use_canonical=False
            )
            rs, rt, rp = _score_track(
                list(self._buffers["Right"]), template.right_track, use_canonical=False
            )
            if ls <= 0.0 or rs <= 0.0:
                return 0.0, 0.0, 0.0, set()
            return 0.5 * (ls + rs), min(lt, rt), min(lp, rp), {"Left", "Right"}

        if template.single_track is None:
            return 0.0, 0.0, 0.0, set()

        sides_to_check: list[str] = []
        if template.hand_mode == HandMode.LEFT:
            sides_to_check = ["Left"] if "Left" in active_sides else []
        elif template.hand_mode == HandMode.RIGHT:
            sides_to_check = ["Right"] if "Right" in active_sides else []
        else:
            sides_to_check = list(active_sides)

        best = (0.0, 0.0, 0.0, set())
        # All single-hand tracks (EITHER/LEFT/RIGHT) live in canonical feature space
        # while sides_to_check enforces handedness filtering.
        for side in sides_to_check:
            c, t_sim, p_sim = _score_track(
                list(self._buffers[side]), template.single_track, use_canonical=True
            )
            if c > best[0]:
                best = (c, t_sim, p_sim, {side})
        return best

    def process(self, frame: HandFrame) -> GestureEvent | None:
        ts = frame.timestamp_ms
        by_side = _select_hands_by_side(frame.hands)

        speeds: dict[str, float] = {}
        for side in ("Left", "Right"):
            if side not in by_side:
                self._buffers[side].clear()
                self._last_pos.pop(side, None)
                self._locked_sides.discard(side)
                continue
            hand = by_side[side]
            cx, cy = palm_center(hand.landmarks)
            speeds[side] = self._instant_speed(side, ts, cx, cy)

        # Gate 1: During cooldown, discard motion samples completely so return strokes
        # cannot silently preload the sliding window before cooldown expires.
        if ts < self._cooldown_until_ms:
            self._buffers["Left"].clear()
            self._buffers["Right"].clear()
            return None

        # Gate 2: Per-side velocity reset AFTER cooldown expires.
        # Only the side(s) that triggered wait to slow down (< 0.25) or leave frame;
        # an unrelated fidgeting second hand never blocks the swiping hand.
        for side in list(self._locked_sides):
            if side not in by_side or speeds.get(side, 0.0) < 0.25:
                self._locked_sides.discard(side)
                self._buffers[side].clear()
            else:
                self._buffers[side].clear()

        unlocked_sides: list[str] = []
        for side, hand in by_side.items():
            if side in self._locked_sides:
                continue
            unlocked_sides.append(side)
            cx, cy = palm_center(hand.landmarks)
            sample = _HandSample(
                timestamp_ms=ts,
                x=cx,
                y=cy,
                canonical_vec=extract_hand_pose_vector(
                    hand.landmarks, hand.handedness, mirror_to_canonical=True
                ),
                raw_vec=extract_hand_pose_vector(
                    hand.landmarks, hand.handedness, mirror_to_canonical=False
                ),
            )
            buf = self._buffers[side]
            buf.append(sample)
            while buf and (ts - buf[0].timestamp_ms) > self._window_ms:
                buf.popleft()

        if not unlocked_sides:
            return None

        scored: list[tuple[float, float, float, set[str], MotionTemplate]] = []
        for tpl in self._templates:
            comb, t_sim, p_sim, used_sides = self._evaluate_template(tpl, unlocked_sides)
            scored.append((comb, t_sim, p_sim, used_sides, tpl))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_traj, best_posture, best_sides, best_tpl = scored[0]

        if best_score < self._score_threshold:
            return None
        if best_traj < 0.72 or best_posture < self._posture_floor:
            return None
        if len(scored) >= 2 and (best_score - scored[1][0]) < 0.06:
            return None

        # Trigger and arm cooldown + per-side anti-bounce-back lock
        self._cooldown_until_ms = ts + self._cooldown_ms
        self._locked_sides.update(best_sides)
        self._buffers["Left"].clear()
        self._buffers["Right"].clear()
        label = (
            "Sang app bên trái"
            if best_tpl.action == SwitchAction.SWITCH_LEFT
            else "Sang app bên phải"
        )
        return GestureEvent(kind=best_tpl.action.value, label=label)


def _extract_single_side_track(
    clip: Sequence[HandFrame],
    side_filter: HandMode,
    use_canonical: bool = True,
) -> MotionTrack | None:
    pts: list[tuple[float, float]] = []
    vecs: list[np.ndarray] = []

    for frame in clip:
        by_side = _select_hands_by_side(frame.hands)
        hand: DetectedHand | None = None
        if side_filter == HandMode.LEFT:
            hand = by_side.get("Left")
        elif side_filter == HandMode.RIGHT:
            hand = by_side.get("Right")
        elif frame.hands:
            hand = max(frame.hands, key=lambda h: h.score)

        if hand is None:
            continue
        pts.append(palm_center(hand.landmarks))
        vecs.append(
            extract_hand_pose_vector(
                hand.landmarks, hand.handedness, mirror_to_canonical=use_canonical
            )
        )

    if len(pts) < 4:
        return None

    # Trim stationary lead-in and lead-out (frames moving < 10% of max step)
    arr = np.asarray(pts, dtype=np.float32)
    step_dists = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    max_step = float(np.max(step_dists)) if step_dists.size else 0.0
    if max_step > 1e-4:
        moving = np.where(step_dists >= 0.10 * max_step)[0]
        if moving.size >= 2:
            start_i = int(moving[0])
            end_i = int(moving[-1]) + 2
            pts = pts[start_i:end_i]
            vecs = vecs[start_i:end_i]

    traj, dx, dy, path_len = resample_trajectory(pts, num_points=16)
    net_disp = float((dx * dx + dy * dy) ** 0.5)
    if net_disp < 0.12 or path_len < 0.12:
        return None

    mean_vec = np.mean(np.stack(vecs), axis=0).astype(float).tolist()
    min_disp = float(np.clip(net_disp * 0.55, 0.12, 0.24))
    return MotionTrack(
        trajectory=[(float(p[0]), float(p[1])) for p in traj],
        posture_vec=mean_vec,
        net_dx=dx,
        net_dy=dy,
        min_displacement=min_disp,
    )


def _average_tracks(tracks: Sequence[MotionTrack]) -> MotionTrack:
    trajs = np.stack([np.asarray(t.trajectory, dtype=np.float32) for t in tracks], axis=0)
    mean_traj = np.mean(trajs, axis=0)
    vecs = np.stack([np.asarray(t.posture_vec, dtype=np.float32) for t in tracks], axis=0)
    mean_vec = np.mean(vecs, axis=0).astype(float).tolist()
    mean_dx = float(np.mean([t.net_dx for t in tracks]))
    mean_dy = float(np.mean([t.net_dy for t in tracks]))
    mean_min = float(np.mean([t.min_displacement for t in tracks]))
    return MotionTrack(
        trajectory=[(float(p[0]), float(p[1])) for p in mean_traj],
        posture_vec=mean_vec,
        net_dx=mean_dx,
        net_dy=mean_dy,
        min_displacement=mean_min,
    )


def build_motion_template(
    action: SwitchAction,
    hand_mode: HandMode,
    demo_clips: Sequence[Sequence[HandFrame]],
    opposite_template: MotionTemplate | None = None,
    collision_threshold: float = 0.80,
) -> MotionRecordResult:
    """Build custom MotionTemplate from >=2 recorded demo clips with collision check."""
    if hand_mode == HandMode.BOTH:
        left_tracks: list[MotionTrack] = []
        right_tracks: list[MotionTrack] = []
        for clip in demo_clips:
            lt = _extract_single_side_track(clip, HandMode.LEFT, use_canonical=False)
            rt = _extract_single_side_track(clip, HandMode.RIGHT, use_canonical=False)
            if lt is not None and rt is not None:
                left_tracks.append(lt)
                right_tracks.append(rt)

        if len(left_tracks) < 2:
            return MotionRecordResult(
                template=None,
                error="Cần ít nhất 2 lần gạt hợp lệ có đủ cả 2 tay di chuyển rõ ràng.",
            )
        template = MotionTemplate(
            action=action,
            hand_mode=HandMode.BOTH,
            is_default=False,
            single_track=None,
            left_track=_average_tracks(left_tracks),
            right_track=_average_tracks(right_tracks),
        )
    else:
        tracks: list[MotionTrack] = []
        for clip in demo_clips:
            tr = _extract_single_side_track(clip, hand_mode)
            if tr is not None:
                tracks.append(tr)

        if len(tracks) < 2:
            return MotionRecordResult(
                template=None,
                error="Cần ít nhất 2 lần gạt rõ ràng đủ quãng đường. Hãy gạt dứt khoát hơn và thử lại.",
            )
        template = MotionTemplate(
            action=action,
            hand_mode=hand_mode,
            is_default=False,
            single_track=_average_tracks(tracks),
            left_track=None,
            right_track=None,
        )

    warning: str | None = None
    if opposite_template is not None:
        sim = compare_motion_templates(template, opposite_template)
        if sim >= collision_threshold:
            other_label = (
                "Sang app bên phải"
                if action == SwitchAction.SWITCH_LEFT
                else "Sang app bên trái"
            )
            warning = (
                f"Động tác này khá giống với '{other_label}' ({sim * 100:.0f}%), "
                "có thể bị nhận nhầm. Bạn nên ghi lại hướng/dáng tay khác biệt hơn."
            )

    return MotionRecordResult(template=template, error=None, collision_warning=warning)
