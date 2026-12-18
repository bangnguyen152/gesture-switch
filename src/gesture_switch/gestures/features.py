"""Pure NumPy 21-landmark feature extraction and trajectory normalization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from gesture_switch.models import DetectedHand, Landmark

PALM_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
FINGER_CHAINS = (
    (1, 2, 3, 4),    # thumb
    (5, 6, 7, 8),    # index
    (9, 10, 11, 12), # middle
    (13, 14, 15, 16),# ring
    (17, 18, 19, 20),# pinky
)


def _to_array(landmarks: Sequence[Landmark]) -> np.ndarray:
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)


def palm_center(landmarks: Sequence[Landmark]) -> tuple[float, float]:
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in PALM_INDICES], dtype=np.float32)
    mean = pts.mean(axis=0)
    return float(mean[0]), float(mean[1])


def palm_scale(landmarks: Sequence[Landmark]) -> float:
    a = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z], dtype=np.float32)
    b = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z], dtype=np.float32)
    return float(max(float(np.linalg.norm(b - a)), 1e-4))


def _angle_cos(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def extract_hand_pose_vector(
    landmarks: Sequence[Landmark],
    handedness: Literal["Left", "Right"],
    mirror_to_canonical: bool = True,
) -> np.ndarray:
    """Extract translation-, scale-, and optionally handedness-invariant 21-landmark vector."""
    pts = _to_array(landmarks)
    wrist = pts[0].copy()
    local = pts - wrist
    scale = max(float(np.linalg.norm(local[9])), 1e-4)
    local = local / scale

    if mirror_to_canonical and handedness == "Left":
        local[:, 0] *= -1.0

    palm_ctr = local[list(PALM_INDICES)].mean(axis=0)
    features: list[float] = []

    # 1. Finger joint bend cosines (2 joints per finger = 10 features, strong curl signal)
    for a, b, c, d in FINGER_CHAINS:
        v1 = local[b] - local[a]
        v2 = local[c] - local[b]
        v3 = local[d] - local[c]
        features.append(_angle_cos(v1, v2))
        features.append(_angle_cos(v2, v3))

    # 2. Finger extension ratios (tip-to-wrist / mcp-to-wrist, 5 features)
    for a, _b, _c, d in FINGER_CHAINS:
        tip_dist = float(np.linalg.norm(local[d]))
        features.append(tip_dist)

    # 3. Fingertip distances to palm center (5 features)
    for tip in FINGERTIP_INDICES:
        features.append(float(np.linalg.norm(local[tip] - palm_ctr)))

    # 4. Thumb tip to other 4 fingertips (captures OK / pinch, 4 features)
    thumb_tip = local[4]
    for tip in (8, 12, 16, 20):
        features.append(float(np.linalg.norm(local[tip] - thumb_tip)))

    # 5. Adjacent fingertip spread distances (4 features)
    for t1, t2 in ((4, 8), (8, 12), (12, 16), (16, 20)):
        features.append(float(np.linalg.norm(local[t2] - local[t1])))

    # 6. Inter-finger abduction angles from MCP->TIP directions (4 features)
    finger_dirs = [local[d] - local[a] for a, _b, _c, d in FINGER_CHAINS]
    for i in range(4):
        features.append(_angle_cos(finger_dirs[i], finger_dirs[i + 1]))

    # 7. Lightly-weighted hand orientation (distinguishes thumbs-up vs thumbs-down)
    up_vec = local[9]
    up_norm = max(float(np.linalg.norm(up_vec)), 1e-6)
    up_unit = up_vec / up_norm
    palm_side = local[17] - local[5]
    normal = np.cross(up_unit, palm_side)
    n_norm = float(np.linalg.norm(normal))
    normal_unit = normal / n_norm if n_norm > 1e-6 else np.zeros(3, dtype=np.float32)

    features.extend((0.35 * up_unit).tolist())
    features.extend((0.25 * normal_unit).tolist())

    return np.array(features, dtype=np.float32)


def extract_relative_wrist_vector(
    left_hand: DetectedHand,
    right_hand: DetectedHand,
) -> np.ndarray:
    """Scale-normalized 3D vector from left wrist to right wrist."""
    mean_scale = 0.5 * (
        palm_scale(left_hand.landmarks) + palm_scale(right_hand.landmarks)
    )
    lw = np.array(
        [left_hand.landmarks[0].x, left_hand.landmarks[0].y, left_hand.landmarks[0].z],
        dtype=np.float32,
    )
    rw = np.array(
        [right_hand.landmarks[0].x, right_hand.landmarks[0].y, right_hand.landmarks[0].z],
        dtype=np.float32,
    )
    return (rw - lw) / max(mean_scale, 1e-4)


def pose_similarity(vec_a: np.ndarray | Sequence[float], vec_b: np.ndarray | Sequence[float]) -> float:
    """Compute [0, 1] similarity blending cosine similarity and RBF L2 proximity."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cos_sim = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    cos_01 = 0.5 * (cos_sim + 1.0)
    rms_dist = float(np.sqrt(np.mean((a - b) ** 2)))
    l2_sim = float(np.exp(-1.6 * rms_dist))
    return float(np.clip(0.45 * cos_01 + 0.55 * l2_sim, 0.0, 1.0))


def resample_trajectory(
    points: Sequence[tuple[float, float]],
    num_points: int = 16,
) -> tuple[np.ndarray, float, float, float]:
    """Resample 2D trajectory to N arc-length points, origin-centered and unit-path-scaled."""
    if len(points) == 0:
        return np.zeros((num_points, 2), dtype=np.float32), 0.0, 0.0, 0.0
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 1:
        return np.zeros((num_points, 2), dtype=np.float32), 0.0, 0.0, 0.0

    net_dx = float(pts[-1, 0] - pts[0, 0])
    net_dy = float(pts[-1, 1] - pts[0, 1])

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-5:
        return np.zeros((num_points, 2), dtype=np.float32), net_dx, net_dy, total_len

    target_s = np.linspace(0.0, total_len, num_points, dtype=np.float32)
    rx = np.interp(target_s, cum, pts[:, 0])
    ry = np.interp(target_s, cum, pts[:, 1])
    resampled = np.stack([rx, ry], axis=1).astype(np.float32)
    resampled = (resampled - resampled[0]) / total_len
    return resampled, net_dx, net_dy, total_len


def trajectory_similarity(
    traj_a: np.ndarray | Sequence[tuple[float, float]],
    traj_b: np.ndarray | Sequence[tuple[float, float]],
    dx_a: float,
    dy_a: float,
    dx_b: float,
    dy_b: float,
) -> float:
    """Compute [0, 1] similarity combining normalized shape and net direction alignment."""
    a = np.asarray(traj_a, dtype=np.float32)
    b = np.asarray(traj_b, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0

    va = np.array([dx_a, dy_a], dtype=np.float32)
    vb = np.array([dx_b, dy_b], dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-5 or nb < 1e-5:
        return 0.0

    dir_cos = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    dir_sim = 0.5 * (dir_cos + 1.0)

    rms = float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))
    shape_sim = float(np.exp(-2.2 * rms))
    return float(np.clip(0.55 * dir_sim + 0.45 * shape_sim, 0.0, 1.0))


def canonical_open_palm_vector() -> np.ndarray:
    """Deterministic feature vector for a standard open palm facing the camera."""
    pts = [
        Landmark(0.50, 0.75, 0.00),
        Landmark(0.45, 0.70, -0.01),
        Landmark(0.41, 0.64, -0.01),
        Landmark(0.37, 0.59, -0.01),
        Landmark(0.34, 0.54, -0.01),
        Landmark(0.45, 0.58, 0.00),
        Landmark(0.44, 0.49, 0.00),
        Landmark(0.43, 0.42, 0.00),
        Landmark(0.42, 0.36, 0.00),
        Landmark(0.50, 0.56, 0.00),
        Landmark(0.50, 0.46, 0.00),
        Landmark(0.50, 0.39, 0.00),
        Landmark(0.50, 0.32, 0.00),
        Landmark(0.55, 0.58, 0.00),
        Landmark(0.56, 0.49, 0.00),
        Landmark(0.57, 0.42, 0.00),
        Landmark(0.58, 0.36, 0.00),
        Landmark(0.60, 0.61, 0.00),
        Landmark(0.62, 0.53, 0.00),
        Landmark(0.63, 0.47, 0.00),
        Landmark(0.64, 0.42, 0.00),
    ]
    return extract_hand_pose_vector(pts, "Right", mirror_to_canonical=True)
