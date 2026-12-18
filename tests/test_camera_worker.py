from types import SimpleNamespace

import numpy as np

from gesture_switch.vision.camera_worker import (
    CameraStatus,
    CameraWorker,
    compute_target_fps,
    convert_mediapipe_result,
)


def _fake_mp_result(handedness: str = "Right", x0: float = 0.25):
    lms = [SimpleNamespace(x=x0, y=0.5, z=0.0) for _ in range(21)]
    cat = SimpleNamespace(category_name=handedness, score=0.95)
    return SimpleNamespace(
        hand_landmarks=[lms],
        handedness=[[cat]],
    )


def test_handedness_preserved_with_mirrored_x():
    # Review Focus #1 (verified against mediapipe==1.4.0 HandLandmarker docstring):
    # MediaPipe Tasks HandLandmarker returns subject's true Left/Right on UNMIRRORED frames
    # and inverts Left/Right on horizontally mirrored frames.
    # 1) Unmirrored RGB input (CameraWorker live path): "Right" at x=0.25 -> stays "Right", x mirrored to 0.75.
    unmirrored = convert_mediapipe_result(
        _fake_mp_result("Right", 0.25), timestamp_ms=100, from_mirrored_frame=False
    )
    assert len(unmirrored.hands) == 1
    assert unmirrored.hands[0].handedness == "Right"
    assert abs(unmirrored.hands[0].landmarks[0].x - 0.75) < 1e-6

    # 2) Mirrored frame input: MediaPipe inverts Left/Right, so "Left" -> true "Right", x stays 0.75.
    mirrored = convert_mediapipe_result(
        _fake_mp_result("Left", 0.75), timestamp_ms=100, from_mirrored_frame=True
    )
    assert mirrored.hands[0].handedness == "Right"
    assert abs(mirrored.hands[0].landmarks[0].x - 0.75) < 1e-6


def test_camera_worker_recovers_from_read_and_inference_exceptions(qtbot):
    class RaisingCapture:
        calls = 0

        def __init__(self):
            self.opened = True

        def isOpened(self):
            return self.opened

        def set(self, *_args):
            return True

        def read(self):
            RaisingCapture.calls += 1
            if RaisingCapture.calls <= 5:
                raise RuntimeError("DirectShow transient error")
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            self.opened = False

    class FlakyLandmarker:
        calls = 0

        def detect_for_video(self, _rgb, _ts):
            FlakyLandmarker.calls += 1
            if FlakyLandmarker.calls == 1:
                raise RuntimeError("Transient MediaPipe failure")
            return _fake_mp_result("Right", 0.25)

        def close(self):
            pass

    statuses: list[str] = []
    frames = []
    worker = CameraWorker(
        camera_index=0,
        capture_factory=lambda _idx: RaisingCapture(),
        landmarker_factory=lambda: FlakyLandmarker(),
        retry_interval_sec=0.05,
    )
    worker.status_changed.connect(lambda st, _m: statuses.append(st))
    worker.hand_frame_ready.connect(lambda f: frames.append(f))
    worker.start()
    try:
        qtbot.waitUntil(lambda: CameraStatus.RECONNECTING.value in statuses, timeout=2000)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=2000)
        assert frames[0].hands[0].handedness == "Right"
        assert abs(frames[0].hands[0].landmarks[0].x - 0.75) < 1e-6
    finally:
        worker.stop()
        worker.wait(2000)


def test_adaptive_fps_drops_to_6_after_2s_idle_and_ramps_to_25_on_hand_or_preview():
    assert compute_target_fps(has_hand=False, ms_since_last_hand=2500, preview_enabled=False) == 6.0
    assert compute_target_fps(has_hand=False, ms_since_last_hand=500, preview_enabled=False) == 25.0
    assert compute_target_fps(has_hand=True, ms_since_last_hand=5000, preview_enabled=False) == 25.0
    assert compute_target_fps(has_hand=False, ms_since_last_hand=5000, preview_enabled=True) == 25.0


def test_pause_releases_capture_immediately(qtbot):
    class FakeCapture:
        def __init__(self):
            self.opened = True
            self.released = False

        def isOpened(self):
            return self.opened

        def set(self, *_args):
            return True

        def read(self):
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            self.released = True
            self.opened = False

    class FakeLandmarker:
        def detect_for_video(self, _rgb, _ts):
            return SimpleNamespace(hand_landmarks=[], handedness=[])

        def close(self):
            pass

    captures: list[FakeCapture] = []

    def cap_factory(_idx: int):
        c = FakeCapture()
        captures.append(c)
        return c

    statuses: list[str] = []
    worker = CameraWorker(
        camera_index=0,
        capture_factory=cap_factory,
        landmarker_factory=lambda: FakeLandmarker(),
        retry_interval_sec=0.05,
    )
    worker.status_changed.connect(lambda st, _msg: statuses.append(st))
    worker.start()
    try:
        qtbot.waitUntil(lambda: CameraStatus.ACTIVE.value in statuses, timeout=2000)
        worker.set_paused(True)
        qtbot.waitUntil(lambda: CameraStatus.PAUSED.value in statuses, timeout=2000)
        assert captures and captures[-1].released is True
    finally:
        worker.stop()
        worker.wait(2000)


def test_camera_disconnect_enters_retry_and_recovers(qtbot):
    class FailingThenOkCapture:
        attempt = 0

        def __init__(self):
            FailingThenOkCapture.attempt += 1
            self._my_attempt = FailingThenOkCapture.attempt
            self.opened = True
            self.released = False

        def isOpened(self):
            return self.opened

        def set(self, *_args):
            return True

        def read(self):
            if self._my_attempt == 1:
                return False, None
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            self.released = True
            self.opened = False

    class FakeLandmarker:
        def detect_for_video(self, _rgb, _ts):
            return _fake_mp_result("Left", 0.3)

        def close(self):
            pass

    statuses: list[str] = []
    frames = []
    worker = CameraWorker(
        camera_index=0,
        capture_factory=lambda _idx: FailingThenOkCapture(),
        landmarker_factory=lambda: FakeLandmarker(),
        retry_interval_sec=0.05,
    )
    worker.status_changed.connect(lambda st, _msg: statuses.append(st))
    worker.hand_frame_ready.connect(lambda f: frames.append(f))
    worker.start()
    try:
        qtbot.waitUntil(lambda: CameraStatus.RECONNECTING.value in statuses, timeout=2000)
        qtbot.waitUntil(lambda: len(frames) >= 1 and statuses[-1] == CameraStatus.ACTIVE.value, timeout=2000)
        assert frames[0].hands[0].handedness == "Left"
    finally:
        worker.stop()
        worker.wait(2000)
