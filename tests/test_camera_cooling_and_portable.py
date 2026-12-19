from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gesture_switch.app import _autostart_command, _relaunch_args
from gesture_switch.models import CameraPowerMode
from gesture_switch.storage.config_store import ConfigStore
from gesture_switch.vision.camera_worker import (
    CameraStatus,
    CameraWorker,
    compute_frame_motion_score,
    fps_for_power_mode,
)


def test_config_persists_camera_power_mode_and_idle_sleep(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    assert cfg.settings.camera_power_mode == CameraPowerMode.BALANCED
    assert cfg.settings.motion_gate_enabled is True
    assert cfg.settings.camera_idle_sleep_minutes == 0

    cfg.settings.camera_power_mode = CameraPowerMode.ECO
    cfg.settings.camera_idle_sleep_minutes = 3
    store.save(cfg)
    reloaded = store.load()
    assert reloaded.settings.camera_power_mode == CameraPowerMode.ECO
    assert reloaded.settings.camera_idle_sleep_minutes == 3


def test_fps_for_power_mode_and_motion_score():
    assert fps_for_power_mode(CameraPowerMode.ECO) == 15.0
    assert fps_for_power_mode(CameraPowerMode.BALANCED) == 20.0
    assert fps_for_power_mode(CameraPowerMode.PERFORMANCE) == 24.0

    a = np.full((120, 160, 3), 80, dtype=np.uint8)
    b = np.full((120, 160, 3), 80, dtype=np.uint8)
    c = np.full((120, 160, 3), 180, dtype=np.uint8)
    assert compute_frame_motion_score(a, b) == 0.0
    assert compute_frame_motion_score(a, c) > 50.0


def test_motion_gate_skips_mediapipe_on_static_empty_frames_and_wakes_on_motion(qtbot):
    frames_seq = [np.full((120, 160, 3), 90, dtype=np.uint8) for _ in range(8)]
    # Frame 8+ introduces clear motion
    frames_seq.extend(
        np.full((120, 160, 3), 190 if i % 2 == 0 else 40, dtype=np.uint8)
        for i in range(6)
    )
    idx = 0

    class SeqCapture:
        def __init__(self):
            self.opened = True

        def isOpened(self):
            return self.opened

        def read(self):
            nonlocal idx
            frame = frames_seq[min(idx, len(frames_seq) - 1)]
            idx += 1
            return True, frame

        def release(self):
            self.opened = False

    detect_calls = 0

    class CountingLandmarker:
        def detect_for_video(self, _rgb, _ts):
            nonlocal detect_calls
            detect_calls += 1
            return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])

        def close(self):
            pass

    worker = CameraWorker(
        camera_index=0,
        capture_factory=lambda _i: SeqCapture(),
        landmarker_factory=lambda: CountingLandmarker(),
        power_mode=CameraPowerMode.BALANCED,
        motion_gate_enabled=True,
        target_fps=60.0,
    )
    worker.start()
    try:
        qtbot.waitUntil(lambda: idx >= 12, timeout=2000)
        # Static frames 1..7 were skipped, so detect_calls must be strictly less than read frames!
        assert detect_calls < idx - 2
    finally:
        worker.stop()
        worker.wait(2000)


def test_auto_idle_sleep_releases_physical_camera(qtbot):
    class TrackingCapture:
        def __init__(self):
            self.opened = True
            self.released = False

        def isOpened(self):
            return self.opened

        def read(self):
            return True, np.full((120, 160, 3), 90, dtype=np.uint8)

        def release(self):
            self.released = True
            self.opened = False

    class EmptyLandmarker:
        def detect_for_video(self, _rgb, _ts):
            return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])

        def close(self):
            pass

    caps: list[TrackingCapture] = []
    statuses: list[str] = []

    def factory(_i):
        c = TrackingCapture()
        caps.append(c)
        return c

    worker = CameraWorker(
        camera_index=0,
        capture_factory=factory,
        landmarker_factory=lambda: EmptyLandmarker(),
        idle_sleep_seconds=0.15,
        target_fps=40.0,
    )
    worker.status_changed.connect(lambda st, _m: statuses.append(st))
    worker.start()
    try:
        qtbot.waitUntil(lambda: CameraStatus.SLEEPING.value in statuses, timeout=2000)
        assert caps and caps[-1].released is True
    finally:
        worker.stop()
        worker.wait(2000)


def test_frozen_exe_helpers_use_executable_directly(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Portable\GestureSwitch\GestureSwitch.exe")
    assert _autostart_command() == r'"C:\Portable\GestureSwitch\GestureSwitch.exe" --minimized'
    assert _relaunch_args(show_settings=True) == [r"C:\Portable\GestureSwitch\GestureSwitch.exe"]
    assert _relaunch_args(show_settings=False) == [
        r"C:\Portable\GestureSwitch\GestureSwitch.exe",
        "--minimized",
    ]
