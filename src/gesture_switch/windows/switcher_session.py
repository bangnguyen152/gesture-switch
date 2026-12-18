"""Stateful swipe switcher session with wrap/stop boundary and deferred minimized restore."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from gesture_switch.models import BoundaryMode, SwitchAction
from gesture_switch.windows.window_manager import WindowInfo


@dataclass(slots=True)
class SwitcherViewState:
    active: bool = False
    windows: list[WindowInfo] = field(default_factory=list)
    selected_index: int = 0
    hit_boundary: bool = False


class SwitcherSession:
    def __init__(
        self,
        window_provider: Callable[[], list[WindowInfo]],
        focus_fn: Callable[[int, bool], bool],
        session_timeout_ms: int = 1500,
        minimized_restore_delay_ms: int = 800,
        boundary_mode: BoundaryMode = BoundaryMode.WRAP,
    ) -> None:
        self._window_provider = window_provider
        self._focus_fn = focus_fn
        self._session_timeout_ms = int(session_timeout_ms)
        self._minimized_restore_delay_ms = int(minimized_restore_delay_ms)
        self._boundary_mode = boundary_mode

        self._active: bool = False
        self._windows: list[WindowInfo] = []
        self._selected_index: int = 0
        self._last_step_ms: int = 0
        self._pending_minimized_hwnd: int | None = None

    def set_boundary_mode(self, mode: BoundaryMode) -> None:
        self._boundary_mode = mode

    def cancel(self) -> None:
        """Immediately abort active switcher session and any armed deferred minimized restore."""
        self._active = False
        self._windows = []
        self._selected_index = 0
        self._pending_minimized_hwnd = None

    def _state(self, hit_boundary: bool = False) -> SwitcherViewState:
        return SwitcherViewState(
            active=self._active,
            windows=list(self._windows),
            selected_index=self._selected_index,
            hit_boundary=hit_boundary,
        )

    def step(self, action: SwitchAction, now_ms: int) -> SwitcherViewState:
        if not self._active:
            snapshot = self._window_provider()
            if len(snapshot) <= 1:
                self._active = False
                self._windows = []
                self._selected_index = 0
                self._pending_minimized_hwnd = None
                return self._state()
            self._windows = list(snapshot)
            self._selected_index = 0
            self._active = True

        n = len(self._windows)
        if n <= 1:
            self._active = False
            return self._state()

        delta = -1 if action == SwitchAction.SWITCH_LEFT else 1
        raw_next = self._selected_index + delta
        hit_boundary = False

        if self._boundary_mode == BoundaryMode.WRAP:
            next_index = raw_next % n
        else:
            if raw_next < 0:
                next_index = 0
                hit_boundary = True
            elif raw_next >= n:
                next_index = n - 1
                hit_boundary = True
            else:
                next_index = raw_next

        self._last_step_ms = now_ms

        if hit_boundary and next_index == self._selected_index:
            return self._state(hit_boundary=True)

        self._selected_index = next_index
        target = self._windows[self._selected_index]

        if target.is_minimized:
            self._pending_minimized_hwnd = target.hwnd
        else:
            self._pending_minimized_hwnd = None
            self._focus_fn(target.hwnd, True)

        return self._state(hit_boundary=hit_boundary)

    def tick(self, now_ms: int) -> SwitcherViewState:
        if not self._active:
            return self._state()

        elapsed = now_ms - self._last_step_ms

        if (
            self._pending_minimized_hwnd is not None
            and elapsed >= self._minimized_restore_delay_ms
        ):
            hwnd = self._pending_minimized_hwnd
            self._pending_minimized_hwnd = None
            self._focus_fn(hwnd, True)

        if elapsed >= self._session_timeout_ms:
            self._active = False
            self._windows = []
            self._selected_index = 0
            self._pending_minimized_hwnd = None

        return self._state()
