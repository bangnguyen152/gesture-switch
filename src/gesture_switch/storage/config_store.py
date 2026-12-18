"""JSON persistence, starter motion templates, and corrupt-config recovery."""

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
    GeneralSettings,
    HandMode,
    MotionTemplate,
    MotionTrack,
    PoseTemplate,
    SwitchAction,
)

CONFIG_VERSION = 1


def default_config_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "GestureSwitch" / "config.json"
    return Path.home() / ".gesture_switch" / "config.json"


def _default_open_palm_posture() -> list[float]:
    try:
        from gesture_switch.gestures.features import canonical_open_palm_vector

        return [float(v) for v in canonical_open_palm_vector().tolist()]
    except ImportError:
        return []


def build_default_motion_template(action: SwitchAction) -> MotionTemplate:
    """Create built-in starter horizontal open-palm swipe template."""
    direction = -1.0 if action == SwitchAction.SWITCH_LEFT else 1.0
    num_points = 16
    trajectory = [
        (direction * (i / (num_points - 1)), 0.0) for i in range(num_points)
    ]
    track = MotionTrack(
        trajectory=trajectory,
        posture_vec=_default_open_palm_posture(),
        net_dx=0.30 * direction,
        net_dy=0.0,
        min_displacement=0.18,
    )
    return MotionTemplate(
        action=action,
        hand_mode=HandMode.EITHER,
        is_default=True,
        single_track=track,
        left_track=None,
        right_track=None,
    )


def create_default_config() -> AppConfig:
    return AppConfig(
        version=CONFIG_VERSION,
        settings=GeneralSettings(),
        switch_left=build_default_motion_template(SwitchAction.SWITCH_LEFT),
        switch_right=build_default_motion_template(SwitchAction.SWITCH_RIGHT),
        bindings=[],
    )


def _serialize_track(track: MotionTrack | None) -> dict[str, Any] | None:
    if track is None:
        return None
    return {
        "trajectory": [[float(x), float(y)] for x, y in track.trajectory],
        "posture_vec": [float(v) for v in track.posture_vec],
        "net_dx": float(track.net_dx),
        "net_dy": float(track.net_dy),
        "min_displacement": float(track.min_displacement),
    }


def _deserialize_track(data: dict[str, Any] | None) -> MotionTrack | None:
    if data is None:
        return None
    traj = [(float(pt[0]), float(pt[1])) for pt in data["trajectory"]]
    return MotionTrack(
        trajectory=traj,
        posture_vec=[float(v) for v in data.get("posture_vec", [])],
        net_dx=float(data["net_dx"]),
        net_dy=float(data["net_dy"]),
        min_displacement=float(data.get("min_displacement", 0.18)),
    )


def _serialize_motion(template: MotionTemplate) -> dict[str, Any]:
    return {
        "action": template.action.value,
        "hand_mode": template.hand_mode.value,
        "is_default": bool(template.is_default),
        "single_track": _serialize_track(template.single_track),
        "left_track": _serialize_track(template.left_track),
        "right_track": _serialize_track(template.right_track),
    }


def _deserialize_motion(data: dict[str, Any], action: SwitchAction) -> MotionTemplate:
    is_default = bool(data.get("is_default", False))
    if is_default:
        # Refresh starter posture vector cleanly if features module is available.
        default_tpl = build_default_motion_template(action)
        default_tpl.hand_mode = HandMode(data.get("hand_mode", HandMode.EITHER.value))
        return default_tpl
    return MotionTemplate(
        action=SwitchAction(data.get("action", action.value)),
        hand_mode=HandMode(data["hand_mode"]),
        is_default=False,
        single_track=_deserialize_track(data.get("single_track")),
        left_track=_deserialize_track(data.get("left_track")),
        right_track=_deserialize_track(data.get("right_track")),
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
        },
        "pose": {
            "hand_mode": binding.pose.hand_mode.value,
            "left_vec": binding.pose.left_vec,
            "right_vec": binding.pose.right_vec,
            "single_vec": binding.pose.single_vec,
            "rel_wrist_vec": binding.pose.rel_wrist_vec,
        },
    }


def _deserialize_binding(data: dict[str, Any]) -> AppBinding:
    tgt = data["target"]
    pose = data["pose"]
    return AppBinding(
        id=str(data["id"]),
        name=str(data["name"]),
        enabled=bool(data.get("enabled", True)),
        target=AppTarget(
            display_name=str(tgt["display_name"]),
            exe_path=str(tgt["exe_path"]),
            process_name=str(tgt["process_name"]),
        ),
        pose=PoseTemplate(
            hand_mode=HandMode(pose["hand_mode"]),
            left_vec=[float(v) for v in pose["left_vec"]] if pose.get("left_vec") is not None else None,
            right_vec=[float(v) for v in pose["right_vec"]] if pose.get("right_vec") is not None else None,
            single_vec=[float(v) for v in pose["single_vec"]] if pose.get("single_vec") is not None else None,
            rel_wrist_vec=[float(v) for v in pose["rel_wrist_vec"]] if pose.get("rel_wrist_vec") is not None else None,
        ),
    )


def _serialize_config(config: AppConfig) -> dict[str, Any]:
    s = config.settings
    return {
        "version": int(config.version),
        "settings": {
            "camera_index": int(s.camera_index),
            "swipe_sensitivity": float(s.swipe_sensitivity),
            "pose_sensitivity": float(s.pose_sensitivity),
            "pose_hold_seconds": float(s.pose_hold_seconds),
            "boundary_mode": s.boundary_mode.value,
            "show_hud": bool(s.show_hud),
            "pause_hotkey": str(s.pause_hotkey),
            "start_with_windows": bool(s.start_with_windows),
        },
        "switch_left": _serialize_motion(config.switch_left),
        "switch_right": _serialize_motion(config.switch_right),
        "bindings": [_serialize_binding(b) for b in config.bindings],
    }


def _deserialize_config(raw: dict[str, Any]) -> AppConfig:
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")
    s_raw = raw.get("settings", {})
    settings = GeneralSettings(
        camera_index=int(s_raw.get("camera_index", 0)),
        swipe_sensitivity=float(s_raw.get("swipe_sensitivity", 0.65)),
        pose_sensitivity=float(s_raw.get("pose_sensitivity", 0.78)),
        pose_hold_seconds=float(s_raw.get("pose_hold_seconds", 0.5)),
        boundary_mode=BoundaryMode(s_raw.get("boundary_mode", BoundaryMode.WRAP.value)),
        show_hud=bool(s_raw.get("show_hud", True)),
        pause_hotkey=str(s_raw.get("pause_hotkey", "Ctrl+Alt+G")),
        start_with_windows=bool(s_raw.get("start_with_windows", False)),
    )
    sw_left = (
        _deserialize_motion(raw["switch_left"], SwitchAction.SWITCH_LEFT)
        if "switch_left" in raw
        else build_default_motion_template(SwitchAction.SWITCH_LEFT)
    )
    sw_right = (
        _deserialize_motion(raw["switch_right"], SwitchAction.SWITCH_RIGHT)
        if "switch_right" in raw
        else build_default_motion_template(SwitchAction.SWITCH_RIGHT)
    )
    bindings = [_deserialize_binding(b) for b in raw.get("bindings", [])]
    return AppConfig(
        version=int(raw.get("version", CONFIG_VERSION)),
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
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
