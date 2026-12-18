"""Frame-rate-independent spring physics, particle bursts, ripples, and refresh-rate helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math


def clamp_refresh_rate_hz(raw_hz: float) -> float:
    """Normalize screen refresh rate into a safe 60..240 Hz range."""
    if not math.isfinite(raw_hz) or raw_hz < 30.0:
        return 60.0
    return float(max(60.0, min(240.0, raw_hz)))


def timer_interval_ms_for_hz(hz: float) -> int:
    """Return high-precision Qt timer interval (ms) matching target refresh rate."""
    clamped = clamp_refresh_rate_hz(hz)
    return max(4, int(1000.0 / clamped))


class SpringValue:
    """2nd-order damped spring with fixed-substep integration for refresh-rate invariance."""

    __slots__ = ("value", "velocity", "target", "stiffness", "damping")

    def __init__(
        self,
        value: float = 0.0,
        target: float | None = None,
        stiffness: float = 340.0,
        damping: float = 24.0,
    ) -> None:
        self.value = float(value)
        self.velocity = 0.0
        self.target = float(value if target is None else target)
        self.stiffness = float(stiffness)
        self.damping = float(damping)

    def set_target(
        self,
        target: float,
        stiffness: float | None = None,
        damping: float | None = None,
    ) -> None:
        self.target = float(target)
        if stiffness is not None:
            self.stiffness = float(stiffness)
        if damping is not None:
            self.damping = float(damping)

    def snap(self, value: float) -> None:
        self.value = float(value)
        self.target = float(value)
        self.velocity = 0.0

    def impulse(self, dv: float) -> None:
        self.velocity += float(dv)

    def step(self, dt: float) -> float:
        # Clamp dt to avoid explosion after OS sleep or stall, and substep at <= 4ms
        clamped_dt = max(0.0, min(float(dt), 0.05))
        if clamped_dt <= 0.0:
            return self.value
        substeps = max(1, int(math.ceil(clamped_dt / 0.004)))
        h = clamped_dt / substeps
        k = self.stiffness
        c = self.damping
        v = self.value
        vel = self.velocity
        tgt = self.target
        for _ in range(substeps):
            acc = -k * (v - tgt) - c * vel
            vel += acc * h
            v += vel * h
        self.value = v
        self.velocity = vel
        return self.value

    def is_settled(self, pos_eps: float = 0.35, vel_eps: float = 0.5) -> bool:
        return abs(self.value - self.target) <= pos_eps and abs(self.velocity) <= vel_eps


@dataclass(slots=True)
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    radius: float
    color_hex: str


@dataclass(slots=True)
class RippleWave:
    x: float
    y: float
    radius: float
    max_radius: float
    life: float
    max_life: float
    color_hex: str


class ParticleSystem:
    """Lightweight deterministic radial particle bursts and expanding shockwave ripples."""

    def __init__(self) -> None:
        self.particles: list[Particle] = []
        self.ripples: list[RippleWave] = []

    @property
    def alive_count(self) -> int:
        return len(self.particles)

    @property
    def has_active_fx(self) -> bool:
        return bool(self.particles or self.ripples)

    def clear(self) -> None:
        self.particles.clear()
        self.ripples.clear()

    def emit_burst(
        self,
        x: float,
        y: float,
        count: int = 10,
        color_hex: str = "#38bdf8",
        secondary_hex: str | None = None,
        speed: float = 115.0,
    ) -> None:
        if count <= 0:
            return
        for i in range(count):
            angle = (2.0 * math.pi * i) / count + (0.21 if i % 2 else -0.13)
            mag = speed * (0.72 + 0.45 * ((i * 7) % 5) / 4.0)
            col = secondary_hex if (secondary_hex and i % 2 == 1) else color_hex
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(angle) * mag,
                    vy=math.sin(angle) * mag,
                    life=0.0,
                    max_life=0.42 + 0.14 * (i % 3) / 2.0,
                    radius=2.2 + 1.2 * (i % 2),
                    color_hex=col,
                )
            )

    def emit_ripple(
        self,
        x: float,
        y: float,
        max_radius: float = 48.0,
        color_hex: str = "#38bdf8",
        duration: float = 0.40,
    ) -> None:
        self.ripples.append(
            RippleWave(
                x=x,
                y=y,
                radius=6.0,
                max_radius=max_radius,
                life=0.0,
                max_life=duration,
                color_hex=color_hex,
            )
        )

    def step(self, dt: float) -> None:
        dt = max(0.0, min(float(dt), 0.05))
        if dt <= 0.0:
            return

        drag = math.exp(-3.8 * dt)
        alive_p: list[Particle] = []
        for p in self.particles:
            p.life += dt
            if p.life >= p.max_life:
                continue
            p.vx *= drag
            p.vy *= drag
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive_p.append(p)
        self.particles = alive_p

        alive_r: list[RippleWave] = []
        for r in self.ripples:
            r.life += dt
            if r.life >= r.max_life:
                continue
            t = r.life / r.max_life
            eased = 1.0 - (1.0 - t) ** 3
            r.radius = 6.0 + (r.max_radius - 6.0) * eased
            alive_r.append(r)
        self.ripples = alive_r
