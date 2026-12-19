from types import SimpleNamespace

import numpy as np

from gesture_switch.vision.camera_worker import (
    STEADY_TARGET_FPS,
    CameraDevice,
    CameraStatus,
    CameraWorker,
    convert_mediapipe_result,
    list_available_cameras,
    open_camera_with_fallback,
)


def _fake_mp_result(handedness: str = "Right", x0: float = 0.25):
    lms = [SimpleNamespace(x=x0, y=0.5, z=0.0) for _ in range(21)]
    cat = SimpleNamespace(category_name=handedness, score=0.95)
    return SimpleNamespace(
        hand_landmarks=[lms],
        handedness=[[cat]],
    )


def test_handedness_preserved_with_mirrored_x():
    unmirrored = convert_mediapipe_result(
        _fake_mp_result("Right", 0.25), timestamp_ms=100, from_mirrored_frame=False
    )
    assert len(unmirrored.hands) == 1
    assert unmirrored.hands[0].handedness == "Right"
    assert abs(unmirrored.hands[0].landmarks[0].x - 0.75) < 1e-6

    mirrored = convert_mediapipe_result(
        _fake_mp_result("Left", 0.75), timestamp_ms=100, from_mirrored_frame=True
    )
    assert mirrored.hands[0].handedness == "Right"
    assert abs(mirrored.hands[0].landmarks[0].x - 0.75) < 1e-6


def test_camera_runs_steady_fps_downscales_inference_and_coalesces_preview(qtbot):
    assert STEADY_TARGET_FPS >= 20.0
    seen_shapes: list[tuple[int, int, int]] = []

    class HighResCapture:
        def __init__(self):
            self.opened = True

        def isOpened(self):
            return self.opened

        def set(self, *_args):
            return True

        def read(self):
            return True, np.zeros((360, 640, 3), dtype=np.uint8)

        def release(self):
            self.opened = False

    class InspectLandmarker:
        def detect_for_video(self, rgb, _ts):
            seen_shapes.append(rgb.shape)
            return _fake_mp_result("Right", 0.3)

        def close(self):
            pass

    worker = CameraWorker(
        camera_index=0,
        capture_factory=lambda _idx: HighResCapture(),
        landmarker_factory=lambda: InspectLandmarker(),
        retry_interval_sec=0.05,
    )
    worker.set_preview_enabled(True)
    preview_signals = 0

    def _on_preview():
        nonlocal preview_signals
        preview_signals += 1

    worker.preview_available.connect(_on_preview)
    worker.start()
    try:
        qtbot.waitUntil(lambda: len(seen_shapes) >= 2 and preview_signals >= 1, timeout=2000)
        # MediaPipe receives downscaled lightweight RGB (width <= 480) instead of raw 640x360
        assert seen_shapes[0][1] <= 480
        # Coalesced single-slot buffer returns latest preview and empties slot
        item = worker.take_latest_preview()
        assert item is not None
        bgr, hand_frame = item
        assert bgr.ndim == 3 and len(hand_frame.hands) == 1
        assert worker.take_latest_preview() is None
    finally:
        worker.stop()
        worker.wait(2000)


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


def test_camera_disconnect_and_exceptions_recover_cleanly(qtbot):
    class FlakyCapture:
        calls = 0

        def __init__(self):
            self.opened = True

        def isOpened(self):
            return self.opened

        def set(self, *_args):
            return True

        def read(self):
            FlakyCapture.calls += 1
            if FlakyCapture.calls <= 5:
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
            return _fake_mp_result("Left", 0.3)

        def close(self):
            pass

    statuses: list[str] = []
    frames = []
    worker = CameraWorker(
        camera_index=0,
        capture_factory=lambda _idx: FlakyCapture(),
        landmarker_factory=lambda: FlakyLandmarker(),
        retry_interval_sec=0.05,
    )
    worker.status_changed.connect(lambda st, _m: statuses.append(st))
    worker.hand_frame_ready.connect(lambda f: frames.append(f))
    worker.start()
    try:
        qtbot.waitUntil(lambda: CameraStatus.RECONNECTING.value in statuses, timeout=2000)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=2000)
        assert frames[0].hands[0].handedness == "Left"
    finally:
        worker.stop()
        worker.wait(2000)


def test_open_camera_with_fallback_skips_phantom_open_backend():
    class ZombieCapture:
        def __init__(self):
            self.released = False

        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def read(self):
            return False, None

        def release(self):
            self.released = True

    class GoodCapture:
        def __init__(self):
            self.released = False

        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def read(self):
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    zombie = ZombieCapture()
    good = GoodCapture()
    attempts = [zombie, good]
    idx = 0

    def fake_opener(_cam_idx: int, _backend: int):
        nonlocal idx
        cap = attempts[idx]
        idx += 1
        return cap

    chosen = open_camera_with_fallback(
        0,
        backends=[(1, False), (2, False)],
        opener=fake_opener,
    )
    assert chosen is good
    assert zombie.released is True
    assert good.released is False


def test_switching_camera_index_wakes_worker_immediately_during_retry(qtbot):
    class DeadCapture:
        def isOpened(self):
            return False

        def release(self):
            pass

    class GoodCapture:
        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            pass

    class FakeLandmarker:
        def detect_for_video(self, _rgb, _ts):
            return _fake_mp_result("Right", 0.3)

        def close(self):
            pass

    statuses: list[str] = []
    frames = []
    worker = CameraWorker(
        camera_index=0,
        capture_factory=lambda idx: GoodCapture() if idx == 1 else DeadCapture(),
        landmarker_factory=lambda: FakeLandmarker(),
        retry_interval_sec=10.0,  # Long retry so test fails if wake-event doesn't interrupt sleep!
    )
    worker.status_changed.connect(lambda st, _m: statuses.append(st))
    worker.hand_frame_ready.connect(lambda f: frames.append(f))
    worker.start()
    try:
        qtbot.waitUntil(lambda: CameraStatus.RECONNECTING.value in statuses, timeout=1500)
        worker.set_camera_index(1)
        qtbot.waitUntil(lambda: len(frames) >= 1 and statuses[-1] == CameraStatus.ACTIVE.value, timeout=1000)
    finally:
        worker.stop()
        worker.wait(2000)


def test_list_available_cameras_returns_nonempty_list():
    cams = list_available_cameras()
    assert len(cams) >= 1
    assert all(isinstance(c, CameraDevice) for c in cams)
