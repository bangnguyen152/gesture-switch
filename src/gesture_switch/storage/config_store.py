"""JSON persistence, static switch pose config, legacy migration, and corrupt-config recovery."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from gesture_switch.models import (
    AppBinding,
    AppConfig,
    AppTarget,
    BoundaryMode,
    CameraPowerMode,
    GeneralSettings,
    HandMode,
    HudEffectStyle,
    PoseTemplate,
    PresetGesture,
    SwitchAction,
    SwitchPoseBinding,
    SystemActionKind,
)

CONFIG_VERSION = 2


def default_config_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "GestureSwitch" / "config.json"
    return Path.home() / ".gesture_switch" / "config.json"


def create_default_switch_pose(action: SwitchAction) -> SwitchPoseBinding:
    return SwitchPoseBinding(action=action, enabled=True, pose=None)


def create_default_config() -> AppConfig:
    return AppConfig(
        version=CONFIG_VERSION,
        settings=GeneralSettings(),
        switch_left=create_default_switch_pose(SwitchAction.SWITCH_LEFT),
        switch_right=create_default_switch_pose(SwitchAction.SWITCH_RIGHT),
        bindings=[],
    )


def _serialize_pose(pose: PoseTemplate | None) -> dict[str, Any] | None:
    if pose is None:
        return None
    return {
        "hand_mode": pose.hand_mode.value,
        "left_vec": pose.left_vec,
        "right_vec": pose.right_vec,
        "single_vec": pose.single_vec,
        "rel_wrist_vec": pose.rel_wrist_vec,
        "space": pose.space,
        "preset": pose.preset.value if pose.preset is not None else None,
        "prototypes": pose.prototypes,
    }


def _deserialize_pose(pose: dict[str, Any] | None) -> PoseTemplate | None:
    if not isinstance(pose, dict) or "hand_mode" not in pose:
        return None
    raw_space = pose.get("space", "screen_2d")
    space = "world_3d" if raw_space == "world_3d" else "screen_2d"
    raw_preset = pose.get("preset")
    preset = PresetGesture(raw_preset) if raw_preset else None
    raw_protos = pose.get("prototypes")
    prototypes = (
        [[float(v) for v in vec] for vec in raw_protos]
        if isinstance(raw_protos, list)
        else None
    )
    return PoseTemplate(
        hand_mode=HandMode(pose["hand_mode"]),
        left_vec=[float(v) for v in pose["left_vec"]] if pose.get("left_vec") is not None else None,
        right_vec=[float(v) for v in pose["right_vec"]] if pose.get("right_vec") is not None else None,
        single_vec=[float(v) for v in pose["single_vec"]] if pose.get("single_vec") is not None else None,
        rel_wrist_vec=[float(v) for v in pose["rel_wrist_vec"]] if pose.get("rel_wrist_vec") is not None else None,
        space=space,
        preset=preset,
        prototypes=prototypes,
    )


def _serialize_switch_pose(sp: SwitchPoseBinding) -> dict[str, Any]:
    return {
        "action": sp.action.value,
        "enabled": bool(sp.enabled),
        "pose": _serialize_pose(sp.pose),
    }


def _deserialize_switch_pose(data: Any, action: SwitchAction) -> SwitchPoseBinding:
    # Migrate v1 legacy MotionTemplate (contains single_track / is_default) cleanly to empty static pose
    if not isinstance(data, dict) or "single_track" in data:
        return create_default_switch_pose(action)
    return SwitchPoseBinding(
        action=SwitchAction(data.get("action", action.value)),
        enabled=bool(data.get("enabled", True)),
        pose=_deserialize_pose(data.get("pose")),
    )


def _serialize_binding(binding: AppBinding) -> dict[str, Any]:
    return {
        "id": binding.id,
        "name": binding.name,
        "enabled": bool(binding.enabled),
        "target": {
            "display_name": binding.target.display_name,
            "exe_path": binding.target.exe_path,
            "process_name": binding.target.process_name,
            "launch_args": list(binding.target.launch_args),
            "profile_name": binding.target.profile_name,
            "profile_dir": binding.target.profile_dir,
            "system_action": (
                binding.target.system_action.value
                if binding.target.system_action is not None
                else None
            ),
            "custom_hotkey": binding.target.custom_hotkey,
        },
        "pose": _serialize_pose(binding.pose),
    }


def _deserialize_binding(data: dict[str, Any]) -> AppBinding:
    tgt = data["target"]
    pose = _deserialize_pose(data["pose"])
    if pose is None:
        raise ValueError("Binding missing valid pose template")
    raw_args = tgt.get("launch_args", [])
    raw_sys = tgt.get("system_action")
    sys_action = SystemActionKind(raw_sys) if raw_sys else None
    return AppBinding(
        id=str(data["id"]),
        name=str(data["name"]),
        enabled=bool(data.get("enabled", True)),
        target=AppTarget(
            display_name=str(tgt["display_name"]),
            exe_path=str(tgt.get("exe_path", "")),
            process_name=str(tgt.get("process_name", "")),
            launch_args=[str(a) for a in raw_args] if isinstance(raw_args, list) else [],
            profile_name=str(tgt.get("profile_name", "")),
            profile_dir=str(tgt.get("profile_dir", "")),
            system_action=sys_action,
            custom_hotkey=str(tgt.get("custom_hotkey", "")),
        ),
        pose=pose,
    )


def _sanitize_roi(raw: Any) -> list[float]:
    default = [0.15, 0.10, 0.85, 0.85]
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return default
    try:
        x1, y1, x2, y2 = [float(v) for v in raw]
    except (TypeError, ValueError):
        return default
    x1 = max(0.0, min(0.85, x1))
    y1 = max(0.0, min(0.85, y1))
    x2 = max(x1 + 0.15, min(1.0, x2))
    y2 = max(y1 + 0.15, min(1.0, y2))
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _serialize_config(config: AppConfig) -> dict[str, Any]:
    s = config.settings
    return {
        "version": int(config.version),
        "settings": {
            "camera_index": int(s.camera_index),
            "camera_power_mode": s.camera_power_mode.value,
            "motion_gate_enabled": bool(s.motion_gate_enabled),
            "camera_idle_sleep_minutes": int(s.camera_idle_sleep_minutes),
            "roi_enabled": bool(s.roi_enabled),
            "detection_roi": _sanitize_roi(s.detection_roi),
            "pose_sensitivity": float(s.pose_sensitivity),
            "pose_hold_seconds": float(s.pose_hold_seconds),
            "switch_hold_seconds": float(s.switch_hold_seconds),
            "boundary_mode": s.boundary_mode.value,
            "show_hud": bool(s.show_hud),
            "hud_effect_style": s.hud_effect_style.value,
            "sound_feedback_enabled": bool(s.sound_feedback_enabled),
            "auto_pause_on_meeting": bool(s.auto_pause_on_meeting),
            "pause_hotkey": str(s.pause_hotkey),
            "start_with_windows": bool(s.start_with_windows),
        },
        "switch_left": _serialize_switch_pose(config.switch_left),
        "switch_right": _serialize_switch_pose(config.switch_right),
        "bindings": [_serialize_binding(b) for b in config.bindings],
    }


def _deserialize_config(raw: dict[str, Any]) -> AppConfig:
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")
    s_raw = raw.get("settings", {})
    settings = GeneralSettings(
        camera_index=int(s_raw.get("camera_index", 0)),
        camera_power_mode=CameraPowerMode(
            s_raw.get("camera_power_mode", CameraPowerMode.BALANCED.value)
        ),
        motion_gate_enabled=bool(s_raw.get("motion_gate_enabled", True)),
        camera_idle_sleep_minutes=max(0, int(s_raw.get("camera_idle_sleep_minutes", 0))),
        roi_enabled=bool(s_raw.get("roi_enabled", False)),
        detection_roi=_sanitize_roi(s_raw.get("detection_roi")),
        pose_sensitivity=float(s_raw.get("pose_sensitivity", 0.78)),
        pose_hold_seconds=float(s_raw.get("pose_hold_seconds", 0.5)),
        switch_hold_seconds=float(s_raw.get("switch_hold_seconds", 0.35)),
        boundary_mode=BoundaryMode(s_raw.get("boundary_mode", BoundaryMode.WRAP.value)),
        show_hud=bool(s_raw.get("show_hud", True)),
        hud_effect_style=HudEffectStyle(
            s_raw.get("hud_effect_style", HudEffectStyle.APPLE_GLOW.value)
        ),
        sound_feedback_enabled=bool(s_raw.get("sound_feedback_enabled", True)),
        auto_pause_on_meeting=bool(s_raw.get("auto_pause_on_meeting", True)),
        pause_hotkey=str(s_raw.get("pause_hotkey", "Ctrl+Alt+G")),
        start_with_windows=bool(s_raw.get("start_with_windows", False)),
    )
    sw_left = _deserialize_switch_pose(raw.get("switch_left"), SwitchAction.SWITCH_LEFT)
    sw_right = _deserialize_switch_pose(raw.get("switch_right"), SwitchAction.SWITCH_RIGHT)
    bindings = [_deserialize_binding(b) for b in raw.get("bindings", [])]
    return AppConfig(
        version=CONFIG_VERSION,
        settings=settings,
        switch_left=sw_left,
        switch_right=sw_right,
        bindings=bindings,
    )


class ConfigStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_config_path()

    def load(self) -> AppConfig:
        if not self.path.exists():
            return create_default_config()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return _deserialize_config(raw)
        except Exception:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            backup = self.path.with_name(f"{self.path.name}.corrupt.{stamp}")
            try:
                shutil.copy2(self.path, backup)
            except OSError:
                pass
            return create_default_config()

    def save(self, config: AppConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_serialize_config(config), indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def export_to(self, config: AppConfig, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_serialize_config(config), indent=2, ensure_ascii=False)
        dest.write_text(payload, encoding="utf-8")

    def import_from(self, src: Path) -> AppConfig:
        raw = json.loads(src.read_text(encoding="utf-8"))
        return _deserialize_config(raw)
