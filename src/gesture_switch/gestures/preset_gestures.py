"""3D geometric classifier for 20 unmistakable, zero-recording iconic hand gestures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gesture_switch.models import DetectedHand, PresetGesture


@dataclass(frozen=True, slots=True)
class PresetMeta:
    preset: PresetGesture
    emoji: str
    name: str
    hint: str


PRESET_META: tuple[PresetMeta, ...] = (
    PresetMeta(PresetGesture.POINTING_UP, "☝️", "1 ngón trỏ lên", "Chỉ dựng ngón trỏ lên"),
    PresetMeta(PresetGesture.POINT_LEFT, "👈", "Chỉ sang trái", "Ngón trỏ chỉ ngang trái"),
    PresetMeta(PresetGesture.POINT_RIGHT, "👉", "Chỉ sang phải", "Ngón trỏ chỉ ngang phải"),
    PresetMeta(PresetGesture.PEACE, "✌️", "Chữ V (2 ngón tách)", "Dựng trỏ + giữa tách chữ V"),
    PresetMeta(PresetGesture.TWO_CLOSED, "🤞", "2 ngón khép", "Dựng trỏ + giữa áp sát nhau"),
    PresetMeta(PresetGesture.THREE_FINGERS, "3️⃣", "3 ngón", "Dựng trỏ + giữa + áp út"),
    PresetMeta(PresetGesture.FOUR_FINGERS, "4️⃣", "4 ngón", "4 ngón dựng, cụp cái"),
    PresetMeta(PresetGesture.OPEN_PALM, "🖐️", "Xòe 5 ngón", "Xòe đều cả bàn tay"),
    PresetMeta(PresetGesture.FIST, "✊", "Nắm đấm", "Nắm gọn cả 5 ngón"),
    PresetMeta(PresetGesture.THUMBS_UP, "👍", "Ngón cái lên", "Like — dựng ngón cái lên"),
    PresetMeta(PresetGesture.THUMBS_DOWN, "👎", "Ngón cái xuống", "Dislike — chĩa ngón cái xuống"),
    PresetMeta(PresetGesture.OK_SIGN, "👌", "Dấu OK", "Cái chạm trỏ, 3 ngón xòe"),
    PresetMeta(PresetGesture.PINCH, "🤏", "Chụm 2 ngón", "Cái chạm trỏ, 3 ngón cụp"),
    PresetMeta(PresetGesture.ROCK_ON, "🤘", "Rock / Sừng bò", "Dựng trỏ + út, cụp cái"),
    PresetMeta(PresetGesture.LOVE_YOU, "🤟", "I Love You", "Dựng cái + trỏ + út"),
    PresetMeta(PresetGesture.SHAKA, "🤙", "Gọi điện / Shaka", "Dựng cái + út"),
    PresetMeta(PresetGesture.L_SHAPE, "🔫", "Chữ L / Súng", "Dựng cái + trỏ tạo góc L"),
    PresetMeta(PresetGesture.PINKY_UP, "🤙", "Chỉ ngón út", "Chỉ dựng duy nhất ngón út"),
    PresetMeta(PresetGesture.VULCAN, "🖖", "Chào Vulcan", "4 ngón tách đôi 2-2 (Star Trek)"),
    PresetMeta(PresetGesture.ITALIAN_PINCH, "🤌", "Chụm 5 đầu ngón", "Chụm 5 đầu ngón tay kiểu Ý"),
)

_META_MAP: dict[PresetGesture, PresetMeta] = {m.preset: m for m in PRESET_META}


def preset_display_label(preset: PresetGesture) -> str:
    m = _META_MAP[preset]
    return f"{m.emoji} {m.name}"


def _angle_cos(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def _finger_extended_score(pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int) -> float:
    """Return [0..1] extension score for index/middle/ring/pinky using 3D angles & radial reach."""
    wrist = pts[0]
    v1 = pts[pip] - pts[mcp]
    v2 = pts[dip] - pts[pip]
    v3 = pts[tip] - pts[dip]
    c1 = _angle_cos(v1, v2)
    c2 = _angle_cos(v2, v3)
    straight_score = 0.5 * (max(0.0, c1) + max(0.0, c2))

    d_tip = float(np.linalg.norm(pts[tip] - wrist))
    d_pip = float(np.linalg.norm(pts[pip] - wrist))
    d_mcp = float(np.linalg.norm(pts[mcp] - wrist))
    reach_ratio = d_tip / max(d_pip, 1e-5)
    mcp_ratio = d_tip / max(d_mcp, 1e-5)
    reach_score = float(np.clip((reach_ratio - 0.88) / 0.35, 0.0, 1.0))
    mcp_score = float(np.clip((mcp_ratio - 1.10) / 0.45, 0.0, 1.0))
    return float(0.45 * straight_score + 0.35 * reach_score + 0.20 * mcp_score)


def _thumb_extended_score(pts: np.ndarray, palm_scale: float) -> float:
    """Return [0..1] extension score for thumb (abducted out from palm & straight)."""
    v1 = pts[2] - pts[1]
    v2 = pts[3] - pts[2]
    v3 = pts[4] - pts[3]
    straight = 0.5 * (max(0.0, _angle_cos(v1, v2)) + max(0.0, _angle_cos(v2, v3)))

    d_to_index_mcp = float(np.linalg.norm(pts[4] - pts[5])) / palm_scale
    d_to_ring_mcp = float(np.linalg.norm(pts[4] - pts[13])) / palm_scale
    d_to_palm_center = float(
        np.linalg.norm(pts[4] - pts[[0, 5, 9, 13, 17]].mean(axis=0))
    ) / palm_scale

    out_score = float(np.clip((d_to_index_mcp - 0.48) / 0.32, 0.0, 1.0))
    away_ring = float(np.clip((d_to_ring_mcp - 0.72) / 0.40, 0.0, 1.0))
    away_palm = float(np.clip((d_to_palm_center - 0.78) / 0.35, 0.0, 1.0))
    return float(0.30 * straight + 0.25 * out_score + 0.25 * away_ring + 0.20 * away_palm)


def classify_preset_gesture(hand: DetectedHand) -> tuple[PresetGesture | None, float]:
    """Classify a detected hand into one of the 20 iconic gestures using 3D geometry."""
    src = hand.world_landmarks if hand.world_landmarks is not None else hand.landmarks
    if len(src) < 21:
        return None, 0.0

    pts = np.array([[p.x, p.y, p.z] for p in src], dtype=np.float32)
    palm_scale = max(float(np.linalg.norm(pts[9] - pts[0])), 1e-4)

    thumb_s = _thumb_extended_score(pts, palm_scale)
    index_s = _finger_extended_score(pts, 5, 6, 7, 8)
    middle_s = _finger_extended_score(pts, 9, 10, 11, 12)
    ring_s = _finger_extended_score(pts, 13, 14, 15, 16)
    pinky_s = _finger_extended_score(pts, 17, 18, 19, 20)

    ext = [
        thumb_s >= 0.56,
        index_s >= 0.62,
        middle_s >= 0.62,
        ring_s >= 0.62,
        pinky_s >= 0.62,
    ]
    curled = [
        thumb_s <= 0.48,
        index_s <= 0.45,
        middle_s <= 0.45,
        ring_s <= 0.45,
        pinky_s <= 0.45,
    ]

    scores = (thumb_s, index_s, middle_s, ring_s, pinky_s)

    def _conf(expected: tuple[bool | None, ...]) -> float:
        vals = []
        for s, want in zip(scores, expected):
            if want is True:
                vals.append(s)
            elif want is False:
                vals.append(1.0 - s)
        return float(np.clip(0.86 + 0.13 * (sum(vals) / max(len(vals), 1)), 0.85, 0.99))

    # 1. Italian Pinch (🤌): all 5 fingertips gathered tightly together away from wrist
    tips = pts[[4, 8, 12, 16, 20]]
    tip_center = tips.mean(axis=0)
    tip_spread = float(np.max(np.linalg.norm(tips - tip_center, axis=1))) / palm_scale
    tip_reach = float(np.linalg.norm(tip_center - pts[0])) / palm_scale
    if tip_spread <= 0.34 and tip_reach >= 1.15:
        conf = float(np.clip(0.98 - 0.30 * tip_spread, 0.85, 0.99))
        return PresetGesture.ITALIAN_PINCH, conf

    # 2. OK sign (👌) vs Pinch (🤏): thumb tip touches index tip
    pinch_dist = float(np.linalg.norm(pts[4] - pts[8])) / palm_scale
    if pinch_dist <= 0.42:
        if ext[2] and ext[3] and ext[4]:
            conf = float(np.clip(0.98 - 0.25 * pinch_dist, 0.85, 0.99))
            return PresetGesture.OK_SIGN, conf
        if curled[2] and curled[3] and curled[4]:
            conf = float(np.clip(0.97 - 0.25 * pinch_dist, 0.85, 0.99))
            return PresetGesture.PINCH, conf

    # 3. Fist (✊): all 5 fingers curled
    if all(curled):
        return PresetGesture.FIST, _conf((False, False, False, False, False))

    # 4. Thumbs Up (👍) vs Thumbs Down (👎): only thumb extended
    if ext[0] and curled[1] and curled[2] and curled[3] and curled[4]:
        thumb_dy = float(pts[4, 1] - pts[2, 1]) / palm_scale
        if thumb_dy > 0.25:
            return PresetGesture.THUMBS_DOWN, _conf((True, False, False, False, False))
        return PresetGesture.THUMBS_UP, _conf((True, False, False, False, False))

    # 5. Shaka (🤙) vs Pinky Up: only pinky (+ optionally thumb)
    if curled[1] and curled[2] and curled[3] and ext[4]:
        if ext[0]:
            return PresetGesture.SHAKA, _conf((True, False, False, False, True))
        if curled[0]:
            return PresetGesture.PINKY_UP, _conf((False, False, False, False, True))

    # 6. Rock / Horns (🤘) vs I Love You (🤟): index + pinky extended, middle + ring curled
    if ext[1] and curled[2] and curled[3] and ext[4]:
        if ext[0]:
            return PresetGesture.LOVE_YOU, _conf((True, True, False, False, True))
        if curled[0]:
            return PresetGesture.ROCK_ON, _conf((False, True, False, False, True))

    # 7. L-Shape / Gun (🔫): thumb + index extended, 3 curled
    if ext[0] and ext[1] and curled[2] and curled[3] and curled[4]:
        return PresetGesture.L_SHAPE, _conf((True, True, False, False, False))

    # 8. Pointing Up (☝️) vs Point Left (👈) vs Point Right (👉): only index extended
    if curled[0] and ext[1] and curled[2] and curled[3] and curled[4]:
        idx_vec = pts[8] - pts[5]
        idx_norm = float(np.linalg.norm(idx_vec))
        if idx_norm > 1e-5:
            dx = float(idx_vec[0]) / idx_norm
            dy = float(idx_vec[1]) / idx_norm
            if abs(dx) >= abs(dy) * 1.15 and abs(dx) >= 0.55:
                if dx < 0.0:
                    return PresetGesture.POINT_LEFT, _conf((False, True, False, False, False))
                return PresetGesture.POINT_RIGHT, _conf((False, True, False, False, False))
        return PresetGesture.POINTING_UP, _conf((False, True, False, False, False))

    # 9. Peace (✌️) vs Two Closed (🤞): index + middle extended, ring + pinky curled
    if ext[1] and ext[2] and curled[3] and curled[4]:
        im_gap = float(np.linalg.norm(pts[8] - pts[12])) / palm_scale
        if im_gap < 0.34:
            return PresetGesture.TWO_CLOSED, _conf((None, True, True, False, False))
        return PresetGesture.PEACE, _conf((None, True, True, False, False))

    # 10. Three fingers (3️⃣): index + middle + ring extended, pinky curled
    if ext[1] and ext[2] and ext[3] and curled[4]:
        return PresetGesture.THREE_FINGERS, _conf((None, True, True, True, False))

    # 11. Four fingers (4️⃣) vs Vulcan (🖖) vs Open Palm (🖐️): 4 fingers extended
    if ext[1] and ext[2] and ext[3] and ext[4]:
        gap_im = float(np.linalg.norm(pts[8] - pts[12])) / palm_scale
        gap_mr = float(np.linalg.norm(pts[12] - pts[16])) / palm_scale
        gap_rp = float(np.linalg.norm(pts[16] - pts[20])) / palm_scale
        if gap_mr >= 0.42 and gap_mr / max(gap_im, gap_rp, 1e-4) >= 1.55:
            return PresetGesture.VULCAN, _conf((None, True, True, True, True))
        if curled[0]:
            return PresetGesture.FOUR_FINGERS, _conf((False, True, True, True, True))
        if ext[0]:
            return PresetGesture.OPEN_PALM, _conf((True, True, True, True, True))

    return None, 0.0
