"""Background QThread webcam capture and MediaPipe 2-hand landmark tracking."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
import threading
import time
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from gesture_switch.models import DetectedHand, HandFrame, Landmark
from gesture_switch.vision.model_downloader import ensure_hand_landmarker_model


class CameraStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    RECONNECTING = "reconnecting"
    ERROR = "error"


def compute_target_fps(
    has_hand: bool,
    ms_since_last_hand: int,
    preview_enabled: bool,
) -> float:
    """Drop to 6 FPS when idle >2s without preview; run 25 FPS when active."""
    if preview_enabled or has_hand or ms_since_last_hand < 2000:
        return 25.0
    return 6.0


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
    raw_handedness_list = getattr(mp_result, "handedness", []) or []

    for idx, lm_list in enumerate(raw_landmarks_list):
        raw_label = "Right"
        score = 1.0
        if idx < len(raw_handedness_list) and raw_handedness_list[idx]:
            cat = raw_handedness_list[idx][0]
            raw_label = getattr(cat, "category_name", "Right")
            score = float(getattr(cat, "score", 1.0))

        if from_mirrored_frame:
            # Horizontally mirrored input inverts MediaPipe's subject-handedness label
            label = "Right" if raw_label == "Left" else "Left"
            lms = [Landmark(float(p.x), float(p.y), float(p.z)) for p in lm_list]
        else:
            # Unmirrored webcam frame: keep subject's true Left/Right and mirror X for preview/direction
            label = "Left" if raw_label == "Left" else "Right"
            lms = [Landmark(float(1.0 - p.x), float(p.y), float(p.z)) for p in lm_list]

        hands.append(DetectedHand(handedness=label, landmarks=lms, score=score))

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


def _default_capture_factory(camera_index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _default_landmarker_factory() -> _MediaPipeLandmarkerAdapter:
    model_path = ensure_hand_landmarker_model()
    return _MediaPipeLandmarkerAdapter(str(model_path))


class CameraWorker(QThread):
    hand_frame_ready = Signal(object)
    preview_frame_ready = Signal(object, object)
    status_changed = Signal(str, str)

    def __init__(
        self,
        camera_index: int = 0,
        capture_factory: Callable[[int], Any] | None = None,
        landmarker_factory: Callable[[], Any] | None = None,
        retry_interval_sec: float = 3.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = int(camera_index)
        self._capture_factory = capture_factory or _default_capture_factory
        self._landmarker_factory = landmarker_factory or _default_landmarker_factory
        self._retry_interval_sec = float(retry_interval_sec)

        self._lock = threading.Lock()
        self._running = True
        self._paused = False
        self._preview_enabled = False
        self._reopen_requested = False
        self._last_status: CameraStatus | None = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)

    def set_preview_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._preview_enabled = bool(enabled)

    def set_camera_index(self, index: int) -> None:
        with self._lock:
            if int(index) != self._camera_index:
                self._camera_index = int(index)
                self._reopen_requested = True

    def stop(self) -> None:
        with self._lock:
            self._running = False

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
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running:
                    return
            time.sleep(min(0.03, max(0.0, deadline - time.monotonic())))

    def run(self) -> None:
        cap: Any = None
        landmarker: Any = None
        consecutive_failures = 0
        last_hand_ms = int(time.monotonic() * 1000)
        last_ts_ms = 0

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
                    preview = self._preview_enabled
                    cam_idx = self._camera_index
                    reopen = self._reopen_requested
                    self._reopen_requested = False

                if paused:
                    if cap is not None:
                        self._release_cap(cap)
                        cap = None
                    self._emit_status(CameraStatus.PAUSED, "Đang tạm dừng (đã tắt camera)")
                    self._sleep_interruptible(0.05)
                    continue

                if reopen and cap is not None:
                    self._release_cap(cap)
                    cap = None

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
                    self._emit_status(CameraStatus.ACTIVE, "Đang lắng nghe cử chỉ tay")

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
                        self._sleep_interruptible(0.02)
                    continue

                # Run MediaPipe on UNMIRRORED RGB so subject Left/Right is true anatomical handedness;
                # convert_mediapipe_result mirrors X to match selfie preview & intuitive swipe direction.
                rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

                now_ms = int(time.monotonic() * 1000)
                ts_ms = max(last_ts_ms + 1, now_ms)
                last_ts_ms = ts_ms

                try:
                    mp_result = landmarker.detect_for_video(rgb, ts_ms)
                except Exception:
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
                        self._sleep_interruptible(0.03)
                    continue

                consecutive_failures = 0
                self._emit_status(CameraStatus.ACTIVE, "Đang lắng nghe cử chỉ tay")

                hand_frame = convert_mediapipe_result(
                    mp_result, timestamp_ms=ts_ms, from_mirrored_frame=False
                )

                has_hand = bool(hand_frame.hands)
                if has_hand:
                    last_hand_ms = now_ms

                self.hand_frame_ready.emit(hand_frame)
                if preview:
                    mirrored_bgr = cv2.flip(raw_bgr, 1)
                    self.preview_frame_ready.emit(mirrored_bgr, hand_frame)

                target_fps = compute_target_fps(
                    has_hand=has_hand,
                    ms_since_last_hand=max(0, now_ms - last_hand_ms),
                    preview_enabled=preview,
                )
                elapsed = time.monotonic() - loop_start
                sleep_s = (1.0 / target_fps) - elapsed
                if sleep_s > 0.002:
                    self._sleep_interruptible(sleep_s)
        finally:
            self._release_cap(cap)
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
