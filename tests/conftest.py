"""Synthetic 21-landmark fixtures shared across gesture tests."""

from __future__ import annotations

from gesture_switch.models import Landmark


def _base_palm() -> list[tuple[float, float, float]]:
    # Standard right-hand open palm facing camera (in mirrored screen coordinates:
    # wrist at bottom (0.5, 0.75), fingers pointing upward -Y, thumb to the left -X).
    return [
        (0.50, 0.75, 0.00),  # 0 wrist
        (0.45, 0.70, -0.01),  # 1 thumb CMC
        (0.41, 0.64, -0.01),  # 2 thumb MCP
        (0.37, 0.59, -0.01),  # 3 thumb IP
        (0.34, 0.54, -0.01),  # 4 thumb TIP
        (0.45, 0.58, 0.00),  # 5 index MCP
        (0.44, 0.49, 0.00),  # 6 index PIP
        (0.43, 0.42, 0.00),  # 7 index DIP
        (0.42, 0.36, 0.00),  # 8 index TIP
        (0.50, 0.56, 0.00),  # 9 middle MCP
        (0.50, 0.46, 0.00),  # 10 middle PIP
        (0.50, 0.39, 0.00),  # 11 middle DIP
        (0.50, 0.32, 0.00),  # 12 middle TIP
        (0.55, 0.58, 0.00),  # 13 ring MCP
        (0.56, 0.49, 0.00),  # 14 ring PIP
        (0.57, 0.42, 0.00),  # 15 ring DIP
        (0.58, 0.36, 0.00),  # 16 ring TIP
        (0.60, 0.61, 0.00),  # 17 pinky MCP
        (0.62, 0.53, 0.00),  # 18 pinky PIP
        (0.63, 0.47, 0.00),  # 19 pinky DIP
        (0.64, 0.42, 0.00),  # 20 pinky TIP
    ]


def _to_landmarks(pts: list[tuple[float, float, float]]) -> list[Landmark]:
    return [Landmark(x, y, z) for x, y, z in pts]


def make_open_palm() -> list[Landmark]:
    return _to_landmarks(_base_palm())


def make_peace_sign() -> list[Landmark]:
    pts = list(_base_palm())
    # Spread index & middle slightly
    pts[6] = (0.43, 0.49, 0.00)
    pts[7] = (0.41, 0.42, 0.00)
    pts[8] = (0.39, 0.35, 0.00)
    pts[10] = (0.52, 0.46, 0.00)
    pts[11] = (0.54, 0.39, 0.00)
    pts[12] = (0.56, 0.33, 0.00)
    # Curl thumb across palm
    pts[3] = (0.46, 0.64, -0.03)
    pts[4] = (0.51, 0.63, -0.04)
    # Curl ring & pinky tightly into palm
    pts[14] = (0.55, 0.61, -0.02)
    pts[15] = (0.54, 0.66, -0.02)
    pts[16] = (0.53, 0.69, -0.01)
    pts[18] = (0.59, 0.63, -0.02)
    pts[19] = (0.58, 0.67, -0.02)
    pts[20] = (0.57, 0.70, -0.01)
    return _to_landmarks(pts)


def make_fist() -> list[Landmark]:
    pts = list(_base_palm())
    pts[3] = (0.46, 0.63, -0.03)
    pts[4] = (0.51, 0.62, -0.04)
    # Curl all 4 fingers into palm
    for mcp, pip, dip, tip, x in [
        (5, 6, 7, 8, 0.46),
        (9, 10, 11, 12, 0.50),
        (13, 14, 15, 16, 0.54),
        (17, 18, 19, 20, 0.58),
    ]:
        pts[pip] = (x, 0.60, -0.02)
        pts[dip] = (x, 0.66, -0.02)
        pts[tip] = (x, 0.69, -0.01)
    return _to_landmarks(pts)


def shift_and_scale(
    landmarks: list[Landmark], dx: float = 0.0, dy: float = 0.0, scale: float = 1.0
) -> list[Landmark]:
    wx, wy, wz = landmarks[0].x, landmarks[0].y, landmarks[0].z
    return [
        Landmark(
            wx + (lm.x - wx) * scale + dx,
            wy + (lm.y - wy) * scale + dy,
            wz + (lm.z - wz) * scale,
        )
        for lm in landmarks
    ]


def mirror_hand_x(landmarks: list[Landmark]) -> list[Landmark]:
    return [Landmark(1.0 - lm.x, lm.y, lm.z) for lm in landmarks]
