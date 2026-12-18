from pathlib import Path

from gesture_switch.models import (
    AppBinding,
    AppTarget,
    BoundaryMode,
    HandMode,
    PoseTemplate,
    SwitchAction,
)
from gesture_switch.storage.config_store import ConfigStore


def test_load_creates_default_config_with_wrap_and_starter_swipes(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    assert cfg.settings.boundary_mode == BoundaryMode.WRAP
    assert cfg.settings.pose_hold_seconds == 0.5
    assert cfg.settings.pause_hotkey == "Ctrl+Alt+G"
    assert cfg.switch_left.is_default is True
    assert cfg.switch_left.hand_mode == HandMode.EITHER
    assert cfg.switch_left.single_track is not None
    assert cfg.switch_left.single_track.net_dx < 0
    assert cfg.switch_right.single_track is not None
    assert cfg.switch_right.single_track.net_dx > 0
    assert cfg.bindings == []


def test_roundtrip_save_and_load_preserves_one_and_two_hand_bindings(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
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
    assert len(reloaded.bindings) == 1
    assert reloaded.bindings[0].pose.hand_mode == HandMode.BOTH
    assert reloaded.bindings[0].pose.rel_wrist_vec == [1.0, 0.0, 0.0]


def test_corrupt_config_falls_back_to_defaults_with_backup(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text("{not valid json", encoding="utf-8")
    store = ConfigStore(path)
    cfg = store.load()
    assert cfg.settings.boundary_mode == BoundaryMode.WRAP
    backups = list(tmp_path.glob("config.json.corrupt.*"))
    assert len(backups) == 1
