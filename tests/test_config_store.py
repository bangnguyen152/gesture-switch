import json
from pathlib import Path

from gesture_switch.models import (
    AppBinding,
    AppTarget,
    BoundaryMode,
    HandMode,
    PoseTemplate,
    SwitchAction,
    SwitchPoseBinding,
)
from gesture_switch.storage.config_store import ConfigStore


def test_load_creates_default_config_with_wrap_and_unrecorded_switch_poses(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    assert cfg.settings.boundary_mode == BoundaryMode.WRAP
    assert cfg.settings.pose_hold_seconds == 0.5
    assert cfg.settings.switch_hold_seconds == 0.35
    assert cfg.settings.pause_hotkey == "Ctrl+Alt+G"
    assert isinstance(cfg.switch_left, SwitchPoseBinding)
    assert cfg.switch_left.action == SwitchAction.SWITCH_LEFT
    assert cfg.switch_left.pose is None
    assert cfg.switch_right.action == SwitchAction.SWITCH_RIGHT
    assert cfg.switch_right.pose is None
    assert cfg.bindings == []


def test_roundtrip_save_and_load_preserves_switch_poses_and_app_bindings(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    cfg.switch_left = SwitchPoseBinding(
        action=SwitchAction.SWITCH_LEFT,
        enabled=True,
        pose=PoseTemplate(hand_mode=HandMode.LEFT, single_vec=[0.5, 0.6]),
    )
    cfg.bindings.append(
        AppBinding(
            id="b1",
            name="Two-hand Code",
            enabled=True,
            target=AppTarget("VS Code", r"C:\Apps\Code.exe", "Code.exe"),
            pose=PoseTemplate(
                hand_mode=HandMode.BOTH,
                left_vec=[0.1, 0.2],
                right_vec=[0.3, 0.4],
                single_vec=None,
                rel_wrist_vec=[1.0, 0.0, 0.0],
            ),
        )
    )
    store.save(cfg)
    reloaded = store.load()
    assert reloaded.switch_left.pose is not None
    assert reloaded.switch_left.pose.hand_mode == HandMode.LEFT
    assert reloaded.switch_left.pose.single_vec == [0.5, 0.6]
    assert len(reloaded.bindings) == 1
    assert reloaded.bindings[0].pose.hand_mode == HandMode.BOTH


def test_migrates_legacy_motion_config_without_losing_bindings(tmp_path: Path):
    path = tmp_path / "config.json"
    legacy = {
        "version": 1,
        "settings": {"boundary_mode": "stop", "pose_hold_seconds": 0.6},
        "switch_left": {"action": "switch_left", "hand_mode": "either", "is_default": True, "single_track": None},
        "switch_right": {"action": "switch_right", "hand_mode": "either", "is_default": True, "single_track": None},
        "bindings": [
            {
                "id": "b1",
                "name": "Chrome",
                "enabled": True,
                "target": {"display_name": "Chrome", "exe_path": r"C:\chrome.exe", "process_name": "chrome.exe"},
                "pose": {"hand_mode": "either", "single_vec": [0.1, 0.2]},
            }
        ],
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    cfg = ConfigStore(path).load()
    assert cfg.settings.boundary_mode == BoundaryMode.STOP
    assert cfg.switch_left.pose is None
    assert len(cfg.bindings) == 1 and cfg.bindings[0].name == "Chrome"


def test_corrupt_config_falls_back_to_defaults_with_backup(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text("{not valid json", encoding="utf-8")
    store = ConfigStore(path)
    cfg = store.load()
    assert cfg.settings.boundary_mode == BoundaryMode.WRAP
    backups = list(tmp_path.glob("config.json.corrupt.*"))
    assert len(backups) == 1
