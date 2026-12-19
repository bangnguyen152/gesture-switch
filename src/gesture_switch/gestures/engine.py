"""Unified GestureEngine with 3D One-Euro smoothing, live confidence, and grace-window matching."""

from __future__ import annotations

from dataclasses import dataclass

from gesture_switch.gestures.pose_matcher import PoseMatcher
from gesture_switch.gestures.preset_gestures import (
    classify_preset_gesture,
    preset_display_label,
)
from gesture_switch.gestures.smoother import HandLandmarkSmoother
from gesture_switch.models import AppConfig, GestureEvent, HandFrame, HoldProgress


@dataclass(slots=True)
class EngineUpdate:
    event: GestureEvent | None = None
    hold_progress: HoldProgress | None = None
    status_text: str = ""


class GestureEngine:
    def __init__(self, config: AppConfig) -> None:
        self._live_trigger_enabled: bool = True
        self._smoother = HandLandmarkSmoother()
        self._pose_matcher = PoseMatcher(
            bindings=config.bindings,
            similarity_threshold=self._pose_threshold(config.settings.pose_sensitivity),
            hold_seconds=config.settings.pose_hold_seconds,
            switch_left=config.switch_left,
            switch_right=config.switch_right,
            switch_hold_seconds=config.settings.switch_hold_seconds,
        )

    @staticmethod
    def _pose_threshold(sensitivity: float) -> float:
        return float(max(0.74, min(0.92, 0.98 - 0.18 * sensitivity)))

    def set_live_trigger_enabled(self, enabled: bool) -> None:
        self._live_trigger_enabled = bool(enabled)
        if not self._live_trigger_enabled:
            self._pose_matcher.reset()
            self._smoother.reset()

    def update_config(self, config: AppConfig) -> None:
        self._pose_matcher.update_config(
            bindings=config.bindings,
            similarity_threshold=self._pose_threshold(config.settings.pose_sensitivity),
            hold_seconds=config.settings.pose_hold_seconds,
            switch_left=config.switch_left,
            switch_right=config.switch_right,
            switch_hold_seconds=config.settings.switch_hold_seconds,
        )

    def process(self, frame: HandFrame) -> EngineUpdate:
        if not self._live_trigger_enabled:
            return EngineUpdate(status_text="Đang tạm dừng kích hoạt (đang ghi mẫu)")

        smooth_frame = self._smoother.smooth(frame)
        pose_event, hold_progress = self._pose_matcher.process(smooth_frame)

        if pose_event is not None:
            return EngineUpdate(
                event=pose_event,
                hold_progress=hold_progress,
                status_text=pose_event.label,
            )

        if hold_progress is not None:
            pct = int(round(hold_progress.progress * 100))
            return EngineUpdate(
                hold_progress=hold_progress,
                status_text=f"Đang giữ: {hold_progress.binding_name} ({pct}%)",
            )

        if not smooth_frame.hands:
            return EngineUpdate(status_text="Chưa thấy tay trong khung hình")

        has_3d = any(h.world_landmarks is not None for h in smooth_frame.hands)
        tag = "3D" if has_3d else "2D"
        sides = ", ".join(
            "Tay trái" if h.handedness == "Left" else "Tay phải"
            for h in smooth_frame.hands
        )
        best = self._pose_matcher.last_best_match
        if best is not None:
            name, score = best
            return EngineUpdate(
                status_text=f"{sides} ({tag})  •  Gần nhất: {name} ({int(round(score * 100))}%)"
            )
        for hand in smooth_frame.hands:
            preset, _ = classify_preset_gesture(hand)
            if preset is not None:
                return EngineUpdate(
                    status_text=f"{sides} ({tag})  •  Dáng tay: {preset_display_label(preset)}"
                )
        return EngineUpdate(status_text=f"Đang theo dõi: {sides} ({tag})")
