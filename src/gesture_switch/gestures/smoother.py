"""Adaptive One-Euro Filter smoothing for 2D screen and 3D world hand landmarks."""

from __future__ import annotations

import math

import numpy as np

from gesture_switch.models import DetectedHand, HandFrame, Landmark


def _smoothing_alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _OneEuroArrayFilter:
    """Vectorized Casiez One-Euro Filter for (N, 3) landmark arrays."""

    def __init__(
        self,
        min_cutoff: float = 1.8,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
        reset_gap_ms: int = 320,
    ) -> None:
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._d_cutoff = float(d_cutoff)
        self._reset_gap_ms = int(reset_gap_ms)
        self._last_ts_ms: int | None = None
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def reset(self) -> None:
        self._last_ts_ms = None
        self._x_prev = None
        self._dx_prev = None

    def filter(self, arr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        if (
            self._x_prev is None
            or self._last_ts_ms is None
            or arr.shape != self._x_prev.shape
            or (timestamp_ms - self._last_ts_ms) > self._reset_gap_ms
            or timestamp_ms <= self._last_ts_ms
        ):
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr)
            self._last_ts_ms = timestamp_ms
            return arr.copy()

        dt = max((timestamp_ms - self._last_ts_ms) / 1000.0, 1e-3)
        self._last_ts_ms = timestamp_ms

        assert self._dx_prev is not None
        dx = (arr - self._x_prev) / dt
        a_d = _smoothing_alpha(self._d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self._min_cutoff + self._beta * np.abs(dx_hat)
        a = _smoothing_alpha(cutoff, dt)
        x_hat = a * arr + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat.copy()


def _landmarks_to_np(lms: list[Landmark]) -> np.ndarray:
    return np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)


def _np_to_landmarks(arr: np.ndarray) -> list[Landmark]:
    return [Landmark(float(r[0]), float(r[1]), float(r[2])) for r in arr]


class HandLandmarkSmoother:
    """Applies per-hand One-Euro smoothing to both 2D screen and 3D world landmarks."""

    def __init__(
        self,
        min_cutoff_2d: float = 2.2,
        beta_2d: float = 12.0,
        min_cutoff_3d: float = 2.0,
        beta_3d: float = 60.0,
        reset_gap_ms: int = 320,
    ) -> None:
        self._filters_2d = {
            "Left": _OneEuroArrayFilter(min_cutoff_2d, beta_2d, reset_gap_ms=reset_gap_ms),
            "Right": _OneEuroArrayFilter(min_cutoff_2d, beta_2d, reset_gap_ms=reset_gap_ms),
        }
        self._filters_3d = {
            "Left": _OneEuroArrayFilter(min_cutoff_3d, beta_3d, reset_gap_ms=reset_gap_ms),
            "Right": _OneEuroArrayFilter(min_cutoff_3d, beta_3d, reset_gap_ms=reset_gap_ms),
        }

    def reset(self) -> None:
        for f in self._filters_2d.values():
            f.reset()
        for f in self._filters_3d.values():
            f.reset()

    def smooth(self, frame: HandFrame) -> HandFrame:
        present_sides = {h.handedness for h in frame.hands}
        for side in ("Left", "Right"):
            if side not in present_sides:
                self._filters_2d[side].reset()
                self._filters_3d[side].reset()

        if not frame.hands:
            return frame

        smoothed_hands: list[DetectedHand] = []
        for hand in frame.hands:
            side = hand.handedness
            arr_2d = _landmarks_to_np(hand.landmarks)
            f2d = self._filters_2d[side].filter(arr_2d, frame.timestamp_ms)
            lms_2d = _np_to_landmarks(f2d)

            lms_3d: list[Landmark] | None = None
            if hand.world_landmarks is not None:
                arr_3d = _landmarks_to_np(hand.world_landmarks)
                f3d = self._filters_3d[side].filter(arr_3d, frame.timestamp_ms)
                lms_3d = _np_to_landmarks(f3d)

            smoothed_hands.append(
                DetectedHand(
                    handedness=side,
                    landmarks=lms_2d,
                    score=hand.score,
                    world_landmarks=lms_3d,
                )
            )

        return HandFrame(timestamp_ms=frame.timestamp_ms, hands=smoothed_hands)
