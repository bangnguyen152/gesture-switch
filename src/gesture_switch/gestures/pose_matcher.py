"""Unified 1-hand and 2-hand static pose matcher for Switch Left/Right and App Launch bindings."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from gesture_switch.gestures.features import (
    extract_hand_pose_vector,
    extract_relative_wrist_vector,
    palm_center,
    pose_similarity,
)
from gesture_switch.gestures.preset_gestures import classify_preset_gesture
from gesture_switch.windows.system_actions import REPEATABLE_SYSTEM_ACTIONS
from gesture_switch.models import (
    AppBinding,
    DetectedHand,
    GestureEvent,
    HandFrame,
    HandMode,
    HoldProgress,
    PoseTemplate,
    PresetGesture,
    SwitchAction,
    SwitchPoseBinding,
)

SWITCH_LEFT_ID = "__switch_left__"
SWITCH_RIGHT_ID = "__switch_right__"


@dataclass(slots=True)
class CollisionWarning:
    existing_id: str
    existing_name: str
    similarity: float


@dataclass(slots=True)
class PoseRecordResult:
    template: PoseTemplate | None
    stable: bool
    error: str | None = None
    collisions: list[CollisionWarning] | None = None


@dataclass(slots=True)
class _PoseEntry:
    id: str
    name: str
    app_name: str
    exe_path: str
    kind: Literal["switch_left", "switch_right", "launch_app"]
    pose: PoseTemplate
    hold_ms: int
    repeatable: bool
    repeat_ms: int = 700


def hand_modes_overlap(a: HandMode, b: HandMode) -> bool:
    if a == HandMode.BOTH or b == HandMode.BOTH:
        return a == b
    if a == HandMode.EITHER or b == HandMode.EITHER:
        return True
    return a == b


def _vec_rel_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if a is None or b is None:
        return 1.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.shape != vb.shape or va.size == 0:
        return 1.0
    dist = float(np.linalg.norm(va - vb))
    return float(np.exp(-0.45 * dist))


def compare_pose_templates(a: PoseTemplate, b: PoseTemplate) -> float:
    if not hand_modes_overlap(a.hand_mode, b.hand_mode):
        return 0.0
    if a.preset is not None or b.preset is not None:
        if a.preset is not None and b.preset is not None:
            return 1.0 if a.preset == b.preset else 0.0
        return 0.0
    if a.hand_mode == HandMode.BOTH and b.hand_mode == HandMode.BOTH:
        if (
            a.left_vec is None
            or b.left_vec is None
            or a.right_vec is None
            or b.right_vec is None
        ):
            return 0.0
        ls = pose_similarity(a.left_vec, b.left_vec)
        rs = pose_similarity(a.right_vec, b.right_vec)
        rel = _vec_rel_similarity(a.rel_wrist_vec, b.rel_wrist_vec)
        return float(0.45 * ls + 0.45 * rs + 0.10 * rel)
    if a.single_vec is None or b.single_vec is None:
        return 0.0
    return pose_similarity(a.single_vec, b.single_vec)


def _select_diverse_prototypes(vecs: list[np.ndarray], max_k: int = 4) -> list[list[float]]:
    """Farthest-point sampling to retain up to K distinct angles from a recording clip."""
    if not vecs:
        return []
    arr = np.stack(vecs, axis=0)
    mean_v = np.mean(arr, axis=0)
    if len(vecs) <= 2:
        return [mean_v.astype(float).tolist()]

    chosen = [mean_v]
    # Add up to (max_k - 1) most distinct frames so wrist tilts recorded during capture are preserved
    for _ in range(min(max_k - 1, len(vecs) - 1)):
        best_idx = -1
        best_min_dist = -1.0
        for idx, v in enumerate(arr):
            min_d = min(float(np.linalg.norm(v - c)) for c in chosen)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_idx = idx
        if best_idx >= 0 and best_min_dist > 0.12:
            chosen.append(arr[best_idx])
        else:
            break
    return [c.astype(float).tolist() for c in chosen]


def _landmarks_for_space(
    hand: DetectedHand, space: Literal["world_3d", "screen_2d"]
) -> list:
    if space == "world_3d" and hand.world_landmarks is not None:
        return hand.world_landmarks
    return hand.landmarks


def _select_hands_by_side(
    hands: Sequence[DetectedHand],
) -> dict[str, DetectedHand]:
    picked: dict[str, DetectedHand] = {}
    for h in hands:
        prev = picked.get(h.handedness)
        if prev is None or h.score > prev.score:
            picked[h.handedness] = h
    return picked


class PoseMatcher:
    def __init__(
        self,
        bindings: list[AppBinding],
        similarity_threshold: float = 0.84,
        margin: float = 0.04,
        hold_seconds: float = 0.5,
        cooldown_seconds: float = 1.5,
        max_steady_speed: float = 0.42,
        switch_left: SwitchPoseBinding | None = None,
        switch_right: SwitchPoseBinding | None = None,
        switch_hold_seconds: float = 0.35,
        switch_repeat_seconds: float = 0.70,
        hold_grace_seconds: float = 0.16,
    ) -> None:
        self._threshold = float(similarity_threshold)
        self._margin = float(margin)
        self._hold_ms = int(max(hold_seconds, 0.05) * 1000)
        self._switch_hold_ms = int(max(switch_hold_seconds, 0.05) * 1000)
        self._switch_repeat_ms = int(max(switch_repeat_seconds, 0.25) * 1000)
        self._cooldown_ms = int(max(cooldown_seconds, 0.0) * 1000)
        self._hold_grace_ms = int(max(hold_grace_seconds, 0.0) * 1000)
        self._max_steady_speed = float(max_steady_speed)

        self._entries: list[_PoseEntry] = []
        self._rebuild_entries(bindings, switch_left, switch_right)

        self._pos_history: dict[str, deque[tuple[int, float, float]]] = {
            "Left": deque(maxlen=12),
            "Right": deque(maxlen=12),
        }
        self._active_entry_id: str | None = None
        self._hold_start_ms: int | None = None
        self._last_match_ms: int = 0
        self._last_hold_progress: HoldProgress | None = None
        self._last_trigger_ms: dict[str, int] = {}
        self._awaiting_release_id: str | None = None
        self._repeating_switch_id: str | None = None
        self._last_repeat_ms: int = 0
        self.last_best_match: tuple[str, float] | None = None

    def _rebuild_entries(
        self,
        bindings: Sequence[AppBinding],
        switch_left: SwitchPoseBinding | None,
        switch_right: SwitchPoseBinding | None,
    ) -> None:
        entries: list[_PoseEntry] = []
        if switch_left is not None and switch_left.enabled and switch_left.pose is not None:
            entries.append(
                _PoseEntry(
                    id=SWITCH_LEFT_ID,
                    name="Sang app bên trái",
                    app_name="Sang app bên trái",
                    exe_path="",
                    kind="switch_left",
                    pose=switch_left.pose,
                    hold_ms=self._switch_hold_ms,
                    repeatable=True,
                    repeat_ms=self._switch_repeat_ms,
                )
            )
        if switch_right is not None and switch_right.enabled and switch_right.pose is not None:
            entries.append(
                _PoseEntry(
                    id=SWITCH_RIGHT_ID,
                    name="Sang app bên phải",
                    app_name="Sang app bên phải",
                    exe_path="",
                    kind="switch_right",
                    pose=switch_right.pose,
                    hold_ms=self._switch_hold_ms,
                    repeatable=True,
                    repeat_ms=self._switch_repeat_ms,
                )
            )
        for b in bindings:
            if not b.enabled:
                continue
            is_rep = (
                b.target.system_action is not None
                and b.target.system_action in REPEATABLE_SYSTEM_ACTIONS
            )
            entries.append(
                _PoseEntry(
                    id=b.id,
                    name=b.name,
                    app_name=b.target.display_name,
                    exe_path=b.target.exe_path,
                    kind="launch_app",
                    pose=b.pose,
                    hold_ms=self._switch_hold_ms if is_rep else self._hold_ms,
                    repeatable=is_rep,
                    repeat_ms=420 if is_rep else self._switch_repeat_ms,
                )
            )
        self._entries = entries

    def update_config(
        self,
        bindings: list[AppBinding],
        similarity_threshold: float,
        hold_seconds: float,
        switch_left: SwitchPoseBinding | None = None,
        switch_right: SwitchPoseBinding | None = None,
        switch_hold_seconds: float | None = None,
    ) -> None:
        self._threshold = float(similarity_threshold)
        self._hold_ms = int(max(hold_seconds, 0.05) * 1000)
        if switch_hold_seconds is not None:
            self._switch_hold_ms = int(max(switch_hold_seconds, 0.05) * 1000)
        self._rebuild_entries(bindings, switch_left, switch_right)
        self.reset()

    def reset(self) -> None:
        self._pos_history["Left"].clear()
        self._pos_history["Right"].clear()
        self._active_entry_id = None
        self._hold_start_ms = None
        self._last_match_ms = 0
        self._last_hold_progress = None
        self._awaiting_release_id = None
        self._repeating_switch_id = None
        self._last_repeat_ms = 0
        self.last_best_match = None

    def _update_and_check_steady(
        self, side: str, hand: DetectedHand, timestamp_ms: int
    ) -> bool:
        hist = self._pos_history[side]
        cx, cy = palm_center(hand.landmarks)
        hist.append((timestamp_ms, cx, cy))
        while len(hist) > 2 and timestamp_ms - hist[0][0] > 180:
            hist.popleft()
        if len(hist) < 2:
            return True
        dt_s = max((hist[-1][0] - hist[0][0]) / 1000.0, 1e-3)
        path = 0.0
        for i in range(1, len(hist)):
            dx = hist[i][1] - hist[i - 1][1]
            dy = hist[i][2] - hist[i - 1][2]
            path += (dx * dx + dy * dy) ** 0.5
        return (path / dt_s) <= self._max_steady_speed

    def _score_two_hand(
        self,
        left_hand: DetectedHand,
        right_hand: DetectedHand,
    ) -> tuple[_PoseEntry | None, float, tuple[str, float] | None]:
        vec_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        rel_vec = extract_relative_wrist_vector(left_hand, right_hand)
        preset_l, conf_l = classify_preset_gesture(left_hand)
        preset_r, conf_r = classify_preset_gesture(right_hand)

        scored: list[tuple[float, _PoseEntry]] = []
        for entry in self._entries:
            if entry.pose.hand_mode != HandMode.BOTH:
                continue
            if entry.pose.preset is not None:
                if preset_l == entry.pose.preset and preset_r == entry.pose.preset:
                    scored.append((min(conf_l, conf_r), entry))
                continue
            if entry.pose.left_vec is None or entry.pose.right_vec is None:
                continue
            space = entry.pose.space
            if space not in vec_cache:
                l_vec = extract_hand_pose_vector(
                    _landmarks_for_space(left_hand, space), "Left", mirror_to_canonical=False
                )
                r_vec = extract_hand_pose_vector(
                    _landmarks_for_space(right_hand, space), "Right", mirror_to_canonical=False
                )
                vec_cache[space] = (l_vec, r_vec)
            l_vec, r_vec = vec_cache[space]
            ls = pose_similarity(l_vec, entry.pose.left_vec)
            rs = pose_similarity(r_vec, entry.pose.right_vec)
            rel = _vec_rel_similarity(rel_vec, entry.pose.rel_wrist_vec)
            scored.append((0.45 * ls + 0.45 * rs + 0.10 * rel, entry))

        picked, score = self._pick_best(scored)
        top = (scored[0][1].name, scored[0][0]) if scored else None
        return picked, score, top

    def _score_single_hand(
        self,
        hand: DetectedHand,
    ) -> tuple[_PoseEntry | None, float, tuple[str, float] | None]:
        vec_cache: dict[str, np.ndarray] = {}
        detected_preset, preset_conf = classify_preset_gesture(hand)

        scored: list[tuple[float, _PoseEntry]] = []
        for entry in self._entries:
            if entry.pose.hand_mode == HandMode.BOTH:
                continue
            if entry.pose.hand_mode == HandMode.LEFT and hand.handedness != "Left":
                continue
            if entry.pose.hand_mode == HandMode.RIGHT and hand.handedness != "Right":
                continue
            if entry.pose.preset is not None:
                if detected_preset == entry.pose.preset:
                    scored.append((preset_conf, entry))
                continue
            if entry.pose.single_vec is None and not entry.pose.prototypes:
                continue
            space = entry.pose.space
            if space not in vec_cache:
                vec_cache[space] = extract_hand_pose_vector(
                    _landmarks_for_space(hand, space),
                    hand.handedness,
                    mirror_to_canonical=True,
                )
            cur_vec = vec_cache[space]
            if entry.pose.prototypes:
                sim = max(pose_similarity(cur_vec, proto) for proto in entry.pose.prototypes)
            else:
                assert entry.pose.single_vec is not None
                sim = pose_similarity(cur_vec, entry.pose.single_vec)
            scored.append((sim, entry))

        picked, score = self._pick_best(scored)
        top = (scored[0][1].name, scored[0][0]) if scored else None
        return picked, score, top

    def _pick_best(
        self, scored: list[tuple[float, _PoseEntry]]
    ) -> tuple[_PoseEntry | None, float]:
        if not scored:
            return None, 0.0
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_entry = scored[0]
        if best_score < self._threshold:
            return None, best_score
        if len(scored) >= 2 and (best_score - scored[1][0]) < self._margin:
            return None, best_score
        return best_entry, best_score

    def process(
        self, frame: HandFrame
    ) -> tuple[GestureEvent | None, HoldProgress | None]:
        by_side = _select_hands_by_side(frame.hands)
        for side in ("Left", "Right"):
            if side not in by_side:
                self._pos_history[side].clear()

        steady_hands: dict[str, DetectedHand] = {}
        for side, hand in by_side.items():
            if self._update_and_check_steady(side, hand, frame.timestamp_ms):
                steady_hands[side] = hand

        matched: _PoseEntry | None = None
        top_candidate: tuple[str, float] | None = None

        if "Left" in steady_hands and "Right" in steady_hands:
            matched, _, top_2h = self._score_two_hand(
                steady_hands["Left"], steady_hands["Right"]
            )
            if top_2h is not None:
                top_candidate = top_2h

        if matched is None and steady_hands:
            best_single: _PoseEntry | None = None
            best_score = 0.0
            for hand in steady_hands.values():
                cand, score, top_1h = self._score_single_hand(hand)
                if top_1h is not None and (top_candidate is None or top_1h[1] > top_candidate[1]):
                    top_candidate = top_1h
                if cand is not None and score > best_score:
                    best_single = cand
                    best_score = score
            matched = best_single

        self.last_best_match = top_candidate

        # Release gating for non-repeatable app-launch poses
        if self._awaiting_release_id is not None:
            if matched is None or matched.id != self._awaiting_release_id:
                self._awaiting_release_id = None
            else:
                return None, None

        # Clear repeat state if user stopped holding the switch pose (with grace window)
        if self._repeating_switch_id is not None:
            if matched is None or matched.id != self._repeating_switch_id:
                if (frame.timestamp_ms - self._last_match_ms) > self._hold_grace_ms:
                    self._repeating_switch_id = None
                    self._last_repeat_ms = 0
                else:
                    return None, None

        if matched is None:
            # Brief frame-dropout grace window: survive brief occlusion/flicker,
            # but immediately cancel hold if a visible hand is actively moving fast.
            hand_moving_fast = bool(by_side) and len(steady_hands) < len(by_side)
            if (
                not hand_moving_fast
                and self._active_entry_id is not None
                and self._last_hold_progress is not None
                and (frame.timestamp_ms - self._last_match_ms) <= self._hold_grace_ms
            ):
                return None, self._last_hold_progress
            self._active_entry_id = None
            self._hold_start_ms = None
            self._last_hold_progress = None
            return None, None

        self._last_match_ms = frame.timestamp_ms

        # Gentle repeat step while continuing to hold a switch or repeatable system action pose
        if matched.repeatable and self._repeating_switch_id == matched.id:
            if (frame.timestamp_ms - self._last_repeat_ms) >= matched.repeat_ms:
                self._last_repeat_ms = frame.timestamp_ms
                return (
                    GestureEvent(
                        kind=matched.kind,
                        binding_id=matched.id if matched.kind == "launch_app" else None,
                        label=matched.app_name if matched.kind == "launch_app" else matched.name,
                    ),
                    None,
                )
            return None, None

        # Cooldown check for app-launch poses
        if not matched.repeatable:
            last_ms = self._last_trigger_ms.get(matched.id)
            if last_ms is not None and (frame.timestamp_ms - last_ms) < self._cooldown_ms:
                return None, None

        if self._active_entry_id != matched.id:
            self._active_entry_id = matched.id
            self._hold_start_ms = frame.timestamp_ms

        assert self._hold_start_ms is not None
        elapsed_ms = max(0, frame.timestamp_ms - self._hold_start_ms)
        progress = min(1.0, elapsed_ms / matched.hold_ms)
        hold = HoldProgress(
            binding_id=matched.id,
            binding_name=matched.name,
            app_name=matched.app_name,
            exe_path=matched.exe_path,
            progress=progress,
        )
        self._last_hold_progress = hold

        if elapsed_ms >= matched.hold_ms:
            self._active_entry_id = None
            self._hold_start_ms = None
            self._last_hold_progress = None
            if matched.repeatable:
                self._repeating_switch_id = matched.id
                self._last_repeat_ms = frame.timestamp_ms
                return (
                    GestureEvent(
                        kind=matched.kind,
                        binding_id=matched.id if matched.kind == "launch_app" else None,
                        label=matched.app_name if matched.kind == "launch_app" else matched.name,
                    ),
                    hold,
                )
            self._last_trigger_ms[matched.id] = frame.timestamp_ms
            self._awaiting_release_id = matched.id
            return (
                GestureEvent(
                    kind="launch_app",
                    binding_id=matched.id,
                    label=f"{matched.name} → {matched.app_name}",
                ),
                hold,
            )

        return None, hold


def build_pose_template(
    frames: Sequence[HandFrame],
    hand_mode: HandMode,
    existing_bindings: Sequence[AppBinding],
    collision_threshold: float = 0.86,
    min_valid_frames: int = 10,
    max_position_std: float = 0.045,
    extra_named_poses: Sequence[tuple[str, PoseTemplate | None]] = (),
) -> PoseRecordResult:
    """Aggregate recorded frames into a PoseTemplate with stability & unified collision checks."""
    if hand_mode == HandMode.BOTH:
        left_vecs: list[np.ndarray] = []
        right_vecs: list[np.ndarray] = []
        rel_vecs: list[np.ndarray] = []
        centers_l: list[tuple[float, float]] = []
        centers_r: list[tuple[float, float]] = []
        world_hits = 0

        for frame in frames:
            by_side = _select_hands_by_side(frame.hands)
            if "Left" not in by_side or "Right" not in by_side:
                continue
            lh, rh = by_side["Left"], by_side["Right"]
            use_3d = lh.world_landmarks is not None and rh.world_landmarks is not None
            if use_3d:
                world_hits += 1
            left_vecs.append(
                extract_hand_pose_vector(
                    lh.world_landmarks if use_3d else lh.landmarks,
                    "Left",
                    mirror_to_canonical=False,
                )
            )
            right_vecs.append(
                extract_hand_pose_vector(
                    rh.world_landmarks if use_3d else rh.landmarks,
                    "Right",
                    mirror_to_canonical=False,
                )
            )
            rel_vecs.append(extract_relative_wrist_vector(lh, rh))
            centers_l.append(palm_center(lh.landmarks))
            centers_r.append(palm_center(rh.landmarks))

        if len(left_vecs) < min_valid_frames:
            return PoseRecordResult(
                template=None,
                stable=False,
                error="Chưa nhận đủ cả hai tay ổn định trong khung hình. Hãy đưa cả 2 tay vào rõ hơn và thử lại.",
                collisions=[],
            )

        std_l = float(np.linalg.norm(np.std(np.asarray(centers_l), axis=0)))
        std_r = float(np.linalg.norm(np.std(np.asarray(centers_r), axis=0)))
        if max(std_l, std_r) > max_position_std:
            return PoseRecordResult(
                template=None,
                stable=False,
                error="Tay di chuyển quá nhiều khi ghi mẫu. Hãy giữ yên dáng tay và thử lại.",
                collisions=[],
            )

        space: Literal["world_3d", "screen_2d"] = (
            "world_3d" if world_hits == len(left_vecs) else "screen_2d"
        )
        template = PoseTemplate(
            hand_mode=HandMode.BOTH,
            left_vec=np.mean(np.stack(left_vecs), axis=0).astype(float).tolist(),
            right_vec=np.mean(np.stack(right_vecs), axis=0).astype(float).tolist(),
            single_vec=None,
            rel_wrist_vec=np.mean(np.stack(rel_vecs), axis=0).astype(float).tolist(),
            space=space,
        )
    else:
        vecs: list[np.ndarray] = []
        centers: list[tuple[float, float]] = []
        world_hits = 0

        for frame in frames:
            by_side = _select_hands_by_side(frame.hands)
            target_hand: DetectedHand | None = None
            if hand_mode == HandMode.LEFT:
                target_hand = by_side.get("Left")
            elif hand_mode == HandMode.RIGHT:
                target_hand = by_side.get("Right")
            elif frame.hands:
                target_hand = max(frame.hands, key=lambda h: h.score)

            if target_hand is None:
                continue
            use_3d = target_hand.world_landmarks is not None
            if use_3d:
                world_hits += 1
            vecs.append(
                extract_hand_pose_vector(
                    target_hand.world_landmarks if use_3d else target_hand.landmarks,
                    target_hand.handedness,
                    mirror_to_canonical=True,
                )
            )
            centers.append(palm_center(target_hand.landmarks))

        if len(vecs) < min_valid_frames:
            return PoseRecordResult(
                template=None,
                stable=False,
                error="Chưa nhận đủ khung hình bàn tay hợp lệ. Hãy đưa đúng tay vào khung hình và thử lại.",
                collisions=[],
            )

        std_xy = float(np.linalg.norm(np.std(np.asarray(centers), axis=0)))
        if std_xy > max_position_std:
            return PoseRecordResult(
                template=None,
                stable=False,
                error="Tay di chuyển quá nhiều khi ghi mẫu. Hãy giữ yên dáng tay và thử lại.",
                collisions=[],
            )

        space = "world_3d" if world_hits == len(vecs) else "screen_2d"
        protos = _select_diverse_prototypes(vecs, max_k=4)
        template = PoseTemplate(
            hand_mode=hand_mode,
            left_vec=None,
            right_vec=None,
            single_vec=np.mean(np.stack(vecs), axis=0).astype(float).tolist(),
            rel_wrist_vec=None,
            space=space,
            preset=None,
            prototypes=protos if len(protos) > 1 else None,
        )

    collisions: list[CollisionWarning] = []
    for existing in existing_bindings:
        sim = compare_pose_templates(template, existing.pose)
        if sim >= collision_threshold:
            collisions.append(
                CollisionWarning(
                    existing_id=existing.id,
                    existing_name=existing.name,
                    similarity=sim,
                )
            )
    for label, other_pose in extra_named_poses:
        if other_pose is None:
            continue
        sim = compare_pose_templates(template, other_pose)
        if sim >= collision_threshold:
            collisions.append(
                CollisionWarning(
                    existing_id=label,
                    existing_name=label,
                    similarity=sim,
                )
            )
    collisions.sort(key=lambda c: c.similarity, reverse=True)
    return PoseRecordResult(template=template, stable=True, error=None, collisions=collisions)
