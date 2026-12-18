from pathlib import Path

from gesture_switch.models import HudEffectStyle
from gesture_switch.storage.config_store import ConfigStore
from gesture_switch.ui.hud_effects import (
    ParticleSystem,
    SpringValue,
    clamp_refresh_rate_hz,
    timer_interval_ms_for_hz,
)


def test_config_persists_hud_effect_style_with_apple_glow_default(tmp_path: Path):
    store = ConfigStore(tmp_path / "config.json")
    cfg = store.load()
    assert cfg.settings.hud_effect_style == HudEffectStyle.APPLE_GLOW

    cfg.settings.hud_effect_style = HudEffectStyle.AURORA_WAVE
    store.save(cfg)
    reloaded = store.load()
    assert reloaded.settings.hud_effect_style == HudEffectStyle.AURORA_WAVE


def test_spring_value_converges_consistently_at_60hz_and_144hz():
    s60 = SpringValue(0.0, target=100.0, stiffness=340.0, damping=24.0)
    s144 = SpringValue(0.0, target=100.0, stiffness=340.0, damping=24.0)

    # Simulate 0.6s at 60Hz vs 144Hz -> both settle cleanly to ~100 with matching physics
    for _ in range(36):
        s60.step(1.0 / 60.0)
    for _ in range(86):
        s144.step(1.0 / 144.0)

    assert abs(s60.value - 100.0) < 1.5
    assert abs(s144.value - 100.0) < 1.5
    assert abs(s60.value - s144.value) < 2.0


def test_spring_impulse_creates_damped_bounce_and_settles():
    shake = SpringValue(0.0, target=0.0, stiffness=500.0, damping=18.0)
    shake.impulse(420.0)
    peak = 0.0
    for _ in range(120):
        shake.step(1.0 / 120.0)
        peak = max(peak, abs(shake.value))
    assert peak > 5.0
    assert shake.is_settled() is True


def test_refresh_rate_clamping_and_timer_interval():
    assert clamp_refresh_rate_hz(0.0) == 60.0
    assert clamp_refresh_rate_hz(144.0) == 144.0
    assert clamp_refresh_rate_hz(360.0) == 240.0
    assert timer_interval_ms_for_hz(60.0) == 16
    assert timer_interval_ms_for_hz(120.0) == 8
    assert timer_interval_ms_for_hz(144.0) == 6
    assert timer_interval_ms_for_hz(240.0) == 4


def test_particle_system_emits_moves_and_expires():
    ps = ParticleSystem()
    ps.emit_burst(x=100.0, y=50.0, count=10, color_hex="#38bdf8")
    assert ps.alive_count == 10
    for _ in range(100):
        ps.step(1.0 / 60.0)
    assert ps.alive_count == 0
