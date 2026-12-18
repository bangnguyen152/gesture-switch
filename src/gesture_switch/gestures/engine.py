"""Unified GestureEngine orchestrating custom motion swipes and static pose bindings."""

from __future__ import annotations

from dataclasses import dataclass

from gesture_switch.gestures.motion_matcher import MotionMatcher
from gesture_switch.gestures.pose_matcher import PoseMatcher
from gesture_switch.models import AppConfig, GestureEvent, HandFrame, HoldProgress


@dataclass(slots=True)
class EngineUpdate:
    event: GestureEvent | None = None
    hold_progress: HoldProgress | None = None
    status_text: str = ""


class GestureEngine:
    def __init__(self, config: AppConfig) -> None:
        self._live_trigger_enabled: bool = True
        self._pose_matcher = PoseMatcher(
            bindings=config.bindings,
            similarity_threshold=self._pose_threshold(config.settings.pose_sensitivity),
            hold_seconds=config.settings.pose_hold_seconds,
        )
        self._motion_matcher = MotionMatcher(
            switch_left=config.switch_left,
            switch_right=config.switch_right,
            sensitivity=config.settings.swipe_sensitivity,
        )

    @staticmethod
    def _pose_threshold(sensitivity: float) -> float:
        # sensitivity 0.5..0.95 maps cleanly to similarity threshold 0.90..0.78
        return float(max(0.74, min(0.92, 0.98 - 0.18 * sensitivity)))

    def set_live_trigger_enabled(self, enabled: bool) -> None:
        self._live_trigger_enabled = bool(enabled)
        if not self._live_trigger_enabled:
            self._pose_matcher.reset()
            self._motion_matcher.reset()

    def update_config(self, config: AppConfig) -> None:
        self._pose_matcher.update_config(
            bindings=config.bindings,
            similarity_threshold=self._pose_threshold(config.settings.pose_sensitivity),
            hold_seconds=config.settings.pose_hold_seconds,
        )
        self._motion_matcher.update_config(
            switch_left=config.switch_left,
            switch_right=config.switch_right,
            sensitivity=config.settings.swipe_sensitivity,
        )

    def process(self, frame: HandFrame) -> EngineUpdate:
        if not self._live_trigger_enabled:
            return EngineUpdate(status_text="Đang tạm dừng kích hoạt (đang ghi mẫu)")

        if not frame.hands:
            self._motion_matcher.process(frame)
            self._pose_matcher.process(frame)
            return EngineUpdate(status_text="Chưa thấy tay trong khung hình")

        motion_event = self._motion_matcher.process(frame)
        if motion_event is not None:
            self._pose_matcher.reset()
            return EngineUpdate(event=motion_event, status_text=motion_event.label)

        pose_event, hold_progress = self._pose_matcher.process(frame)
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

        sides = ", ".join(
            "Tay trái" if h.handedness == "Left" else "Tay phải"
            for h in frame.hands
        )
        return EngineUpdate(status_text=f"Đang theo dõi: {sides}")
