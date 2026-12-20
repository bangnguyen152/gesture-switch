"""Core pure-Python data models for GestureSwitch."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class HandMode(str, Enum):
    EITHER = "either"
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


class BoundaryMode(str, Enum):
    WRAP = "wrap"
    STOP = "stop"


class SwitchAction(str, Enum):
    SWITCH_LEFT = "switch_left"
    SWITCH_RIGHT = "switch_right"


class HudEffectStyle(str, Enum):
    APPLE_GLOW = "apple_glow"
    AURORA_WAVE = "aurora_wave"
    CYBER_PULSE = "cyber_pulse"
    MINIMAL_GLASS = "minimal_glass"


class CameraPowerMode(str, Enum):
    ECO = "eco"
    BALANCED = "balanced"
    PERFORMANCE = "performance"


class PresetGesture(str, Enum):
    POINTING_UP = "pointing_up"
    POINT_LEFT = "point_left"
    POINT_RIGHT = "point_right"
    PEACE = "peace"
    TWO_CLOSED = "two_closed"
    THREE_FINGERS = "three_fingers"
    FOUR_FINGERS = "four_fingers"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    OK_SIGN = "ok_sign"
    PINCH = "pinch"
    ROCK_ON = "rock_on"
    LOVE_YOU = "love_you"
    SHAKA = "shaka"
    L_SHAPE = "l_shape"
    PINKY_UP = "pinky_up"
    VULCAN = "vulcan"
    ITALIAN_PINCH = "italian_pinch"


class SystemActionKind(str, Enum):
    MEDIA_PLAY_PAUSE = "media_play_pause"
    MEDIA_NEXT = "media_next"
    MEDIA_PREV = "media_prev"
    VOLUME_MUTE = "volume_mute"
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"
    TAB_NEXT = "tab_next"
    TAB_PREV = "tab_prev"
    CLOSE_TAB = "close_tab"
    SHOW_DESKTOP = "show_desktop"
    LOCK_SCREEN = "lock_screen"
    CUSTOM_HOTKEY = "custom_hotkey"


@dataclass(slots=True)
class Landmark:
    x: float
    y: float
    z: float


@dataclass(slots=True)
class DetectedHand:
    """Single detected hand; `handedness` is anatomical Left/Right, `x` is mirrored."""

    handedness: Literal["Left", "Right"]
    landmarks: list[Landmark]
    score: float = 1.0
    world_landmarks: list[Landmark] | None = None


@dataclass(slots=True)
class HandFrame:
    timestamp_ms: int
    hands: list[DetectedHand] = field(default_factory=list)


@dataclass(slots=True)
class AppTarget:
    display_name: str
    exe_path: str
    process_name: str
    launch_args: list[str] = field(default_factory=list)
    profile_name: str = ""
    profile_dir: str = ""
    system_action: SystemActionKind | None = None
    custom_hotkey: str = ""


@dataclass(slots=True)
class PoseTemplate:
    hand_mode: HandMode
    left_vec: list[float] | None = None
    right_vec: list[float] | None = None
    single_vec: list[float] | None = None
    rel_wrist_vec: list[float] | None = None
    space: Literal["world_3d", "screen_2d"] = "screen_2d"
    preset: PresetGesture | None = None
    prototypes: list[list[float]] | None = None


@dataclass(slots=True)
class AppBinding:
    id: str
    name: str
    enabled: bool
    target: AppTarget
    pose: PoseTemplate


@dataclass(slots=True)
class SwitchPoseBinding:
    action: SwitchAction
    enabled: bool = True
    pose: PoseTemplate | None = None


@dataclass(slots=True)
class MotionTrack:
    trajectory: list[tuple[float, float]]
    posture_vec: list[float]
    net_dx: float
    net_dy: float
    min_displacement: float = 0.18


@dataclass(slots=True)
class MotionTemplate:
    action: SwitchAction
    hand_mode: HandMode
    is_default: bool = True
    single_track: MotionTrack | None = None
    left_track: MotionTrack | None = None
    right_track: MotionTrack | None = None


@dataclass(slots=True)
class GeneralSettings:
    camera_index: int = 0
    camera_power_mode: CameraPowerMode = CameraPowerMode.BALANCED
    motion_gate_enabled: bool = True
    camera_idle_sleep_minutes: int = 0
    roi_enabled: bool = False
    detection_roi: list[float] = field(default_factory=lambda: [0.15, 0.10, 0.85, 0.85])
    pose_sensitivity: float = 0.78
    pose_hold_seconds: float = 0.5
    switch_hold_seconds: float = 0.35
    boundary_mode: BoundaryMode = BoundaryMode.WRAP
    show_hud: bool = True
    hud_effect_style: HudEffectStyle = HudEffectStyle.APPLE_GLOW
    sound_feedback_enabled: bool = True
    auto_pause_on_meeting: bool = True
    pause_hotkey: str = "Ctrl+Alt+G"
    start_with_windows: bool = False


@dataclass(slots=True)
class AppConfig:
    version: int
    settings: GeneralSettings
    switch_left: SwitchPoseBinding
    switch_right: SwitchPoseBinding
    bindings: list[AppBinding] = field(default_factory=list)


@dataclass(slots=True)
class HoldProgress:
    binding_id: str
    binding_name: str
    app_name: str
    exe_path: str
    progress: float


@dataclass(slots=True)
class GestureEvent:
    kind: Literal["switch_left", "switch_right", "launch_app"]
    binding_id: str | None = None
    label: str = ""
