"""Smooth, zero-backlog QThread webcam capture and MediaPipe 2-hand landmark tracking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from gesture_switch.gestures.features import palm_center
from gesture_switch.models import CameraPowerMode, DetectedHand, HandFrame, Landmark
from gesture_switch.vision.model_downloader import ensure_hand_landmarker_model

STEADY_TARGET_FPS = 24.0
INFERENCE_MAX_WIDTH = 480
PREVIEW_MAX_WIDTH = 480
MOTION_GATE_THRESHOLD = 2.2
_LOW_LIGHT_GAMMA_LUT = np.array(
    [min(255, int(round(((i / 255.0) ** 0.65) * 255.0))) for i in range(256)],
    dtype=np.uint8,
)


def fps_for_power_mode(mode: CameraPowerMode) -> float:
    return {
        CameraPowerMode.ECO: 15.0,
        CameraPowerMode.BALANCED: 20.0,
        CameraPowerMode.PERFORMANCE: 24.0,
    }[mode]


def filter_hands_in_roi(
    hands: Sequence[DetectedHand],
    roi: tuple[float, float, float, float],
) -> list[DetectedHand]:
    """Keep only hands whose mirrored palm center falls inside the normalized ROI [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = roi
    kept: list[DetectedHand] = []
    for hand in hands:
        if not hand.landmarks:
            continue
        cx, cy = palm_center(hand.landmarks)
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            kept.append(hand)
    return kept


def compute_frame_motion_score(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    roi_raw: tuple[float, float, float, float] | None = None,
) -> float:
    """Ultra-fast (<0.1ms) motion score on tiny 64x36 subsampled frames (optionally cropped to raw ROI)."""
    sub_a = frame_a
    sub_b = frame_b
    if roi_raw is not None:
        h, w = frame_a.shape[:2]
        x1 = max(0, min(w - 2, int(round(roi_raw[0] * w))))
        y1 = max(0, min(h - 2, int(round(roi_raw[1] * h))))
        x2 = max(x1 + 2, min(w, int(round(roi_raw[2] * w))))
        y2 = max(y1 + 2, min(h, int(round(roi_raw[3] * h))))
        sub_a = frame_a[y1:y2, x1:x2]
        sub_b = frame_b[y1:y2, x1:x2]
    ta = cv2.resize(sub_a, (64, 36), interpolation=cv2.INTER_NEAREST)
    tb = cv2.resize(sub_b, (64, 36), interpolation=cv2.INTER_NEAREST)
    return float(np.mean(np.abs(ta.astype(np.int16) - tb.astype(np.int16))))


def _boost_low_light_if_dark(bgr: np.ndarray) -> np.ndarray:
    """Fast LUT gamma lift only when the room is dim (mean luma < 75)."""
    if float(bgr[::4, ::4].mean()) < 75.0:
        return cv2.LUT(bgr, _LOW_LIGHT_GAMMA_LUT)
    return bgr


@dataclass(slots=True)
class CameraDevice:
    index: int
    name: str


def list_available_cameras(min_fallback_count: int = 3) -> list[CameraDevice]:
    """List Windows cameras with real human-readable names via QtMultimedia (instant, non-blocking)."""
    devices: list[CameraDevice] = []
    try:
        from PySide6.QtMultimedia import QMediaDevices

        for idx, dev in enumerate(QMediaDevices.videoInputs()):
            desc = (dev.description() or "").strip() or f"Camera {idx}"
            devices.append(CameraDevice(index=idx, name=desc))
    except Exception:
        pass

    if not devices:
        for idx in range(max(1, min_fallback_count)):
            label = f"Camera {idx} (Mặc định)" if idx == 0 else f"Camera {idx}"
            devices.append(CameraDevice(index=idx, name=label))
    return devices


class CameraStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    SLEEPING = "sleeping"
    RECONNECTING = "reconnecting"
    ERROR = "error"


def convert_mediapipe_result(
    mp_result: Any,
    timestamp_ms: int,
    from_mirrored_frame: bool = False,
) -> HandFrame:
    """Convert MediaPipe Tasks HandLandmarkerResult into mirrored HandFrame with true Left/Right.

    Per mediapipe>=0.10.5 / 1.4.0 HandLandmarker docs, handedness corresponds to the
    subject's anatomical hands on UNMIRRORED images, and is inverted on mirrored images.
    """
    hands: list[DetectedHand] = []
    if mp_result is None or not getattr(mp_result, "hand_landmarks", None):
        return HandFrame(timestamp_ms=timestamp_ms, hands=[])

    raw_landmarks_list = mp_result.hand_landmarks
    raw_world_list = getattr(mp_result, "hand_world_landmarks", None) or []
    raw_handedness_list = getattr(mp_result, "handedness", []) or []

    for idx, lm_list in enumerate(raw_landmarks_list):
        raw_label = "Right"
        score = 1.0
        if idx < len(raw_handedness_list) and raw_handedness_list[idx]:
            cat = raw_handedness_list[idx][0]
            raw_label = getattr(cat, "category_name", "Right")
            score = float(getattr(cat, "score", 1.0))

        world_raw = raw_world_list[idx] if idx < len(raw_world_list) else None

        if from_mirrored_frame:
            label = "Right" if raw_label == "Left" else "Left"
            lms = [Landmark(float(p.x), float(p.y), float(p.z)) for p in lm_list]
            world_lms = (
                [Landmark(float(p.x), float(p.y), float(p.z)) for p in world_raw]
                if world_raw
                else None
            )
        else:
            label = "Left" if raw_label == "Left" else "Right"
            lms = [Landmark(float(1.0 - p.x), float(p.y), float(p.z)) for p in lm_list]
            world_lms = (
                [Landmark(float(-p.x), float(p.y), float(p.z)) for p in world_raw]
                if world_raw
                else None
            )

        hands.append(
            DetectedHand(
                handedness=label,
                landmarks=lms,
                score=score,
                world_landmarks=world_lms,
            )
        )

    return HandFrame(timestamp_ms=timestamp_ms, hands=hands)


class _MediaPipeLandmarkerAdapter:
    """Wraps mediapipe.tasks.vision.HandLandmarker for 2-hand VIDEO mode."""

    def __init__(self, model_path: str) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.50,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect_for_video(self, rgb_image: np.ndarray, timestamp_ms: int) -> Any:
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_image)
        return self._landmarker.detect_for_video(mp_img, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()


def _downscale_if_wider(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


DEFAULT_WINDOWS_BACKENDS: tuple[tuple[int, bool], ...] = (
    # (OpenCV backend flag, apply 640x480 hint?) — never force MJPG so built-in/virtual cams never stall
    (cv2.CAP_MSMF, True),
    (cv2.CAP_DSHOW, True),
    (cv2.CAP_DSHOW, False),
    (cv2.CAP_ANY, False),
)


def _cv_open_backend(camera_index: int, backend: int) -> cv2.VideoCapture:
    if backend == cv2.CAP_ANY:
        return cv2.VideoCapture(camera_index)
    return cv2.VideoCapture(camera_index, backend)


def open_camera_with_fallback(
    camera_index: int,
    backends: Sequence[tuple[int, bool]] = DEFAULT_WINDOWS_BACKENDS,
    opener: Callable[[int, int], Any] = _cv_open_backend,
    warmup_reads: int = 3,
) -> Any | None:
    """Try multiple Windows OpenCV backends and verify a real frame before accepting the capture."""
    for backend, apply_res in backends:
        cap = None
        try:
            cap = opener(camera_index, backend)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue

            if apply_res:
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

            got_frame = False
            for _ in range(max(1, warmup_reads)):
                ok, frame = cap.read()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    got_frame = True
                    break
                time.sleep(0.03)

            if got_frame:
                return cap
            cap.release()
        except Exception:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return None


def _default_capture_factory(camera_index: int) -> Any | None:
    return open_camera_with_fallback(camera_index)


def _default_landmarker_factory() -> _MediaPipeLandmarkerAdapter:
    model_path = ensure_hand_landmarker_model()
    return _MediaPipeLandmarkerAdapter(str(model_path))


class CameraWorker(QThread):
    hand_frame_ready = Signal(object)
    preview_available = Signal()
    status_changed = Signal(str, str)

    def __init__(
        self,
        camera_index: int = 0,
        capture_factory: Callable[[int], Any] | None = None,
        landmarker_factory: Callable[[], Any] | None = None,
        retry_interval_sec: float = 3.0,
        target_fps: float | None = None,
        power_mode: CameraPowerMode = CameraPowerMode.BALANCED,
        motion_gate_enabled: bool = True,
        idle_sleep_seconds: float = 0.0,
        roi_enabled: bool = False,
        detection_roi: Sequence[float] = (0.15, 0.10, 0.85, 0.85),
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = int(camera_index)
        self._capture_factory = capture_factory or _default_capture_factory
        self._landmarker_factory = landmarker_factory or _default_landmarker_factory
        self._retry_interval_sec = float(retry_interval_sec)
        self._explicit_fps = float(max(5.0, target_fps)) if target_fps is not None else None
        self._power_mode = power_mode
        self._motion_gate_enabled = bool(motion_gate_enabled)
        self._idle_sleep_seconds = max(0.0, float(idle_sleep_seconds))
        self._roi_enabled = bool(roi_enabled)
        self._detection_roi: tuple[float, float, float, float] = self._clamp_roi(detection_roi)

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._running = True
        self._paused = False
        self._sleeping = False
        self._preview_enabled = False
        self._reopen_requested = False
        self._last_status: CameraStatus | None = None

        # Single-slot coalescing buffer so Qt GUI never builds up stale frame lag
        self._latest_preview: tuple[np.ndarray, HandFrame] | None = None
        self._preview_signal_pending = False

    @staticmethod
    def _clamp_roi(roi: Sequence[float]) -> tuple[float, float, float, float]:
        if len(roi) != 4:
            return (0.15, 0.10, 0.85, 0.85)
        x1 = max(0.0, min(0.85, float(roi[0])))
        y1 = max(0.0, min(0.85, float(roi[1])))
        x2 = max(x1 + 0.15, min(1.0, float(roi[2])))
        y2 = max(y1 + 0.15, min(1.0, float(roi[3])))
        return (x1, y1, x2, y2)

    def set_roi(self, enabled: bool, roi: Sequence[float]) -> None:
        with self._lock:
            self._roi_enabled = bool(enabled)
            self._detection_roi = self._clamp_roi(roi)
        self._wake_event.set()

    def set_power_settings(
        self,
        power_mode: CameraPowerMode,
        motion_gate_enabled: bool,
        idle_sleep_seconds: float,
    ) -> None:
        with self._lock:
            self._power_mode = power_mode
            self._motion_gate_enabled = bool(motion_gate_enabled)
            self._idle_sleep_seconds = max(0.0, float(idle_sleep_seconds))
            if self._idle_sleep_seconds <= 0.0 and self._sleeping:
                self._sleeping = False
                self._reopen_requested = True
        self._wake_event.set()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            if not self._paused:
                self._sleeping = False
            if self._paused:
                self._latest_preview = None
                self._preview_signal_pending = False
        self._wake_event.set()

    def set_preview_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._preview_enabled = bool(enabled)
            if not self._preview_enabled:
                self._latest_preview = None
                self._preview_signal_pending = False

    def set_camera_index(self, index: int) -> None:
        with self._lock:
            if int(index) != self._camera_index:
                self._camera_index = int(index)
                self._reopen_requested = True
                self._sleeping = False
        self._wake_event.set()

    def reconnect_now(self) -> None:
        """Force immediate camera reopen / wake from sleep (interrupts any retry backoff)."""
        with self._lock:
            self._reopen_requested = True
            self._paused = False
            self._sleeping = False
        self._wake_event.set()

    def take_latest_preview(self) -> tuple[np.ndarray, HandFrame] | None:
        """Atomically pop the newest preview frame (drops older queued frames cleanly)."""
        with self._lock:
            item = self._latest_preview
            self._latest_preview = None
            self._preview_signal_pending = False
            return item

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self._wake_event.set()

    def _emit_status(self, status: CameraStatus, message: str) -> None:
        if status != self._last_status:
            self._last_status = status
            self.status_changed.emit(status.value, message)

    @staticmethod
    def _release_cap(cap: Any) -> None:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _sleep_interruptible(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        self._wake_event.wait(timeout=seconds)
        self._wake_event.clear()

    def run(self) -> None:
        cap: Any = None
        landmarker: Any = None
        consecutive_failures = 0
        last_ts_ms = 0
        prev_thumb_bgr: np.ndarray | None = None
        last_had_hand = False
        last_activity_t = time.monotonic()

        try:
            landmarker = self._landmarker_factory()
        except Exception as exc:
            self._emit_status(CameraStatus.ERROR, f"Lỗi tải model nhận diện tay: {exc}")
            return

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    paused = self._paused
                    sleeping = self._sleeping
                    preview = self._preview_enabled
                    cam_idx = self._camera_index
                    reopen = self._reopen_requested
                    power_mode = self._power_mode
                    motion_gate = self._motion_gate_enabled
                    idle_sleep_s = self._idle_sleep_seconds
                    roi_enabled = self._roi_enabled
                    roi = self._detection_roi
                    self._reopen_requested = False

                target_fps = (
                    self._explicit_fps
                    if self._explicit_fps is not None
                    else fps_for_power_mode(power_mode)
                )
                frame_period = 1.0 / max(5.0, target_fps)

                if paused:
                    if cap is not None:
                        self._release_cap(cap)
                        cap = None
                    prev_thumb_bgr = None
                    last_had_hand = False
                    self._emit_status(CameraStatus.PAUSED, "Đang tạm dừng (đã tắt camera)")
                    self._sleep_interruptible(0.08)
                    continue

                if sleeping:
                    if cap is not None:
                        self._release_cap(cap)
                        cap = None
                    prev_thumb_bgr = None
                    last_had_hand = False
                    self._emit_status(
                        CameraStatus.SLEEPING,
                        "Camera đang nghỉ cho mát (bấm Bật lại hoặc Ctrl+Alt+G để đánh thức)",
                    )
                    self._sleep_interruptible(0.15)
                    continue

                if reopen and cap is not None:
                    self._release_cap(cap)
                    cap = None
                    prev_thumb_bgr = None
                    last_had_hand = False
                    last_activity_t = time.monotonic()

                if cap is None or not cap.isOpened():
                    self._release_cap(cap)
                    cap = None
                    try:
                        candidate = self._capture_factory(cam_idx)
                    except Exception:
                        candidate = None

                    if candidate is None or not candidate.isOpened():
                        self._release_cap(candidate)
                        self._emit_status(
                            CameraStatus.RECONNECTING,
                            "Camera đang bận hoặc chưa kết nối — đang thử lại...",
                        )
                        self._sleep_interruptible(self._retry_interval_sec)
                        continue

                    cap = candidate
                    consecutive_failures = 0
                    prev_thumb_bgr = None
                    last_activity_t = time.monotonic()
                    self._emit_status(CameraStatus.ACTIVE, "Đang lắng nghe cử chỉ tay (3D)")

                loop_start = time.monotonic()
                try:
                    ok, raw_bgr = cap.read()
                except Exception:
                    ok, raw_bgr = False, None

                if not ok or raw_bgr is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        self._release_cap(cap)
                        cap = None
                        consecutive_failures = 0
                        self._emit_status(
                            CameraStatus.RECONNECTING,
                            "Mất kết nối camera — đang tự kết nối lại...",
                        )
                        self._sleep_interruptible(self._retry_interval_sec)
                    else:
                        self._sleep_interruptible(0.015)
                    continue

                now_ms = int(time.monotonic() * 1000)
                ts_ms = max(last_ts_ms + 1, now_ms)
                last_ts_ms = ts_ms

                # Motion-gated AI cooling: skip heavy MediaPipe neural network when no hand
                # was present and the frame (or active ROI) is virtually unchanged.
                skip_inference = False
                if motion_gate and not last_had_hand and prev_thumb_bgr is not None:
                    # Convert mirrored ROI [x1, y1, x2, y2] to raw unmirrored frame coordinates
                    roi_raw = (1.0 - roi[2], roi[1], 1.0 - roi[0], roi[3]) if roi_enabled else None
                    motion = compute_frame_motion_score(prev_thumb_bgr, raw_bgr, roi_raw=roi_raw)
                    if motion < MOTION_GATE_THRESHOLD:
                        skip_inference = True

                if skip_inference:
                    prev_thumb_bgr = raw_bgr
                    hand_frame = HandFrame(timestamp_ms=ts_ms, hands=[])
                    self._emit_status(CameraStatus.ACTIVE, "❄️ Tiết kiệm AI (cảnh tĩnh — sẵn sàng)")
                else:
                    # Downscale to 480px wide + auto low-light lift for sharp MediaPipe 3D tracking
                    small_bgr = _downscale_if_wider(raw_bgr, INFERENCE_MAX_WIDTH)
                    small_bgr = _boost_low_light_if_dark(small_bgr)
                    rgb_small = np.ascontiguousarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))

                    try:
                        mp_result = landmarker.detect_for_video(rgb_small, ts_ms)
                    except Exception:
                        prev_thumb_bgr = None
                        consecutive_failures += 1
                        if consecutive_failures >= 5:
                            self._release_cap(cap)
                            cap = None
                            consecutive_failures = 0
                            self._emit_status(
                                CameraStatus.RECONNECTING,
                                "Lỗi tạm thời từ bộ nhận diện — đang kết nối lại camera...",
                            )
                            self._sleep_interruptible(self._retry_interval_sec)
                        else:
                            self._sleep_interruptible(0.02)
                        continue

                    prev_thumb_bgr = raw_bgr
                    consecutive_failures = 0
                    self._emit_status(CameraStatus.ACTIVE, "Đang lắng nghe cử chỉ tay (3D)")
                    hand_frame = convert_mediapipe_result(
                        mp_result, timestamp_ms=ts_ms, from_mirrored_frame=False
                    )

                engine_frame = (
                    HandFrame(
                        timestamp_ms=ts_ms,
                        hands=filter_hands_in_roi(hand_frame.hands, roi),
                    )
                    if roi_enabled
                    else hand_frame
                )

                last_had_hand = bool(engine_frame.hands)
                if last_had_hand:
                    last_activity_t = time.monotonic()

                self.hand_frame_ready.emit(engine_frame)

                if preview:
                    prev_bgr = _downscale_if_wider(raw_bgr, PREVIEW_MAX_WIDTH)
                    mirrored_rgb = np.ascontiguousarray(
                        cv2.cvtColor(cv2.flip(prev_bgr, 1), cv2.COLOR_BGR2RGB)
                    )
                    should_notify = False
                    with self._lock:
                        self._latest_preview = (mirrored_rgb, hand_frame)
                        if not self._preview_signal_pending:
                            self._preview_signal_pending = True
                            should_notify = True
                    if should_notify:
                        self.preview_available.emit()

                # Hardware thermal sleep: power down physical camera after idle_sleep_seconds with no hand
                if (
                    idle_sleep_s > 0.0
                    and not preview
                    and not last_had_hand
                    and (time.monotonic() - last_activity_t) >= idle_sleep_s
                ):
                    with self._lock:
                        self._sleeping = True
                    continue

                elapsed = time.monotonic() - loop_start
                sleep_s = frame_period - elapsed
                if sleep_s > 0.002:
                    self._sleep_interruptible(sleep_s)
        finally:
            self._release_cap(cap)
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
