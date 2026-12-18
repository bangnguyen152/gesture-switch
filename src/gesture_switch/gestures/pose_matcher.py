"""1-hand and 2-hand static pose matching, hold-to-confirm, recording, and collision checking."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gesture_switch.gestures.features import (
    extract_hand_pose_vector,
    extract_relative_wrist_vector,
    palm_center,
    pose_similarity,
)
from gesture_switch.models import (
    AppBinding,
    DetectedHand,
    GestureEvent,
    HandFrame,
    HandMode,
    HoldProgress,
    PoseTemplate,
)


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
        max_steady_speed: float = 0.35,
    ) -> None:
        self._bindings = list(bindings)
        self._threshold = float(similarity_threshold)
        self._margin = float(margin)
        self._hold_ms = int(max(hold_seconds, 0.05) * 1000)
        self._cooldown_ms = int(max(cooldown_seconds, 0.0) * 1000)
        self._max_steady_speed = float(max_steady_speed)

        self._pos_history: dict[str, deque[tuple[int, float, float]]] = {
            "Left": deque(maxlen=12),
            "Right": deque(maxlen=12),
        }
        self._active_binding_id: str | None = None
        self._hold_start_ms: int | None = None
        self._last_trigger_ms: dict[str, int] = {}
        self._awaiting_release_id: str | None = None

    def update_config(
        self,
        bindings: list[AppBinding],
        similarity_threshold: float,
        hold_seconds: float,
    ) -> None:
        self._bindings = list(bindings)
        self._threshold = float(similarity_threshold)
        self._hold_ms = int(max(hold_seconds, 0.05) * 1000)
        self.reset()

    def reset(self) -> None:
        self._pos_history["Left"].clear()
        self._pos_history["Right"].clear()
        self._active_binding_id = None
        self._hold_start_ms = None
        self._awaiting_release_id = None

    def _update_and_check_steady(
        self, side: str, hand: DetectedHand, timestamp_ms: int
    ) -> bool:
        hist = self._pos_history[side]
        cx, cy = palm_center(hand.landmarks)
        hist.append((timestamp_ms, cx, cy))
        # Prune older than 180 ms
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
        speed = path / dt_s
        return speed <= self._max_steady_speed

    def _score_two_hand(
        self,
        left_hand: DetectedHand,
        right_hand: DetectedHand,
        bindings: Sequence[AppBinding],
    ) -> tuple[AppBinding | None, float]:
        l_vec = extract_hand_pose_vector(
            left_hand.landmarks, "Left", mirror_to_canonical=False
        )
        r_vec = extract_hand_pose_vector(
            right_hand.landmarks, "Right", mirror_to_canonical=False
        )
        rel_vec = extract_relative_wrist_vector(left_hand, right_hand)

        scored: list[tuple[float, AppBinding]] = []
        for b in bindings:
            if not b.enabled or b.pose.hand_mode != HandMode.BOTH:
                continue
            if b.pose.left_vec is None or b.pose.right_vec is None:
                continue
            ls = pose_similarity(l_vec, b.pose.left_vec)
            rs = pose_similarity(r_vec, b.pose.right_vec)
            rel = _vec_rel_similarity(rel_vec, b.pose.rel_wrist_vec)
            score = 0.45 * ls + 0.45 * rs + 0.10 * rel
            scored.append((score, b))

        return self._pick_best(scored)

    def _score_single_hand(
        self,
        hand: DetectedHand,
        bindings: Sequence[AppBinding],
    ) -> tuple[AppBinding | None, float]:
        canonical_vec = extract_hand_pose_vector(
            hand.landmarks, hand.handedness, mirror_to_canonical=True
        )
        raw_vec = extract_hand_pose_vector(
            hand.landmarks, hand.handedness, mirror_to_canonical=False
        )

        scored: list[tuple[float, AppBinding]] = []
        for b in bindings:
            if not b.enabled or b.pose.hand_mode == HandMode.BOTH:
                continue
            if b.pose.single_vec is None:
                continue
            if b.pose.hand_mode == HandMode.LEFT and hand.handedness != "Left":
                continue
            if b.pose.hand_mode == HandMode.RIGHT and hand.handedness != "Right":
                continue
            vec = (
                canonical_vec
                if b.pose.hand_mode == HandMode.EITHER
                else raw_vec
            )
            score = pose_similarity(vec, b.pose.single_vec)
            scored.append((score, b))

        return self._pick_best(scored)

    def _pick_best(
        self, scored: list[tuple[float, AppBinding]]
    ) -> tuple[AppBinding | None, float]:
        if not scored:
            return None, 0.0
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_binding = scored[0]
        if best_score < self._threshold:
            return None, best_score
        if len(scored) >= 2 and (best_score - scored[1][0]) < self._margin:
            return None, best_score
        return best_binding, best_score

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

        matched: AppBinding | None = None

        # Priority 1: evaluate 2-hand (BOTH) bindings first when both hands are steady.
        if "Left" in steady_hands and "Right" in steady_hands:
            matched, _ = self._score_two_hand(
                steady_hands["Left"], steady_hands["Right"], self._bindings
            )

        # Priority 2: independently evaluate each steady hand for 1-hand bindings.
        if matched is None and steady_hands:
            best_single: AppBinding | None = None
            best_score = 0.0
            for hand in steady_hands.values():
                cand, score = self._score_single_hand(hand, self._bindings)
                if cand is not None and score > best_score:
                    best_single = cand
                    best_score = score
            matched = best_single

        # Handle release gating
        if self._awaiting_release_id is not None:
            if matched is None or matched.id != self._awaiting_release_id:
                self._awaiting_release_id = None
            else:
                return None, None

        if matched is None:
            self._active_binding_id = None
            self._hold_start_ms = None
            return None, None

        # Check per-binding cooldown
        last_ms = self._last_trigger_ms.get(matched.id)
        if last_ms is not None and (frame.timestamp_ms - last_ms) < self._cooldown_ms:
            return None, None

        if self._active_binding_id != matched.id:
            self._active_binding_id = matched.id
            self._hold_start_ms = frame.timestamp_ms

        assert self._hold_start_ms is not None
        elapsed_ms = max(0, frame.timestamp_ms - self._hold_start_ms)
        progress = min(1.0, elapsed_ms / self._hold_ms)
        hold = HoldProgress(
            binding_id=matched.id,
            binding_name=matched.name,
            app_name=matched.target.display_name,
            exe_path=matched.target.exe_path,
            progress=progress,
        )

        if elapsed_ms >= self._hold_ms:
            self._last_trigger_ms[matched.id] = frame.timestamp_ms
            self._awaiting_release_id = matched.id
            self._active_binding_id = None
            self._hold_start_ms = None
            event = GestureEvent(
                kind="launch_app",
                binding_id=matched.id,
                label=f"{matched.name} → {matched.target.display_name}",
            )
            return event, hold

        return None, hold


def build_pose_template(
    frames: Sequence[HandFrame],
    hand_mode: HandMode,
    existing_bindings: Sequence[AppBinding],
    collision_threshold: float = 0.86,
    min_valid_frames: int = 10,
    max_position_std: float = 0.045,
) -> PoseRecordResult:
    """Aggregate recorded frames into a PoseTemplate with stability & collision checks."""
    if hand_mode == HandMode.BOTH:
        left_vecs: list[np.ndarray] = []
        right_vecs: list[np.ndarray] = []
        rel_vecs: list[np.ndarray] = []
        centers_l: list[tuple[float, float]] = []
        centers_r: list[tuple[float, float]] = []

        for frame in frames:
            by_side = _select_hands_by_side(frame.hands)
            if "Left" not in by_side or "Right" not in by_side:
                continue
            lh, rh = by_side["Left"], by_side["Right"]
            left_vecs.append(
                extract_hand_pose_vector(lh.landmarks, "Left", mirror_to_canonical=False)
            )
            right_vecs.append(
                extract_hand_pose_vector(rh.landmarks, "Right", mirror_to_canonical=False)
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

        template = PoseTemplate(
            hand_mode=HandMode.BOTH,
            left_vec=np.mean(np.stack(left_vecs), axis=0).astype(float).tolist(),
            right_vec=np.mean(np.stack(right_vecs), axis=0).astype(float).tolist(),
            single_vec=None,
            rel_wrist_vec=np.mean(np.stack(rel_vecs), axis=0).astype(float).tolist(),
        )
    else:
        vecs: list[np.ndarray] = []
        centers: list[tuple[float, float]] = []
        mirror = hand_mode == HandMode.EITHER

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
            vecs.append(
                extract_hand_pose_vector(
                    target_hand.landmarks,
                    target_hand.handedness,
                    mirror_to_canonical=mirror,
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

        template = PoseTemplate(
            hand_mode=hand_mode,
            left_vec=None,
            right_vec=None,
            single_vec=np.mean(np.stack(vecs), axis=0).astype(float).tolist(),
            rel_wrist_vec=None,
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
    collisions.sort(key=lambda c: c.similarity, reverse=True)
    return PoseRecordResult(template=template, stable=True, error=None, collisions=collisions)
