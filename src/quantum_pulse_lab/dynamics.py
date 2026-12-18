"""Driven two-level control with a bounded, first-order optical power response.

Times are in seconds, frequencies in Hz and phases in radians. In the (g, e)
basis the rotation axis is (Omega cos(phi), Omega sin(phi), -Delta).
"""
from dataclasses import dataclass

import numpy as np


SEQUENCES = ("Rabi", "Ramsey", "Spin echo")
SHAPES = ("Gaussian", "Blackman", "Square")
MAX_STEPS = 30_000


@dataclass(frozen=True)
class Experiment:
    sequence: str = "Rabi"
    shape: str = "Gaussian"
    width_s: float = 12e-6
    area_pi: float = 1.0
    gap_s: float = 18e-6
    final_phase_rad: float = 0.0
    detuning_hz: float = 0.0
    rate_hz: float = 20e6
    full_scale_hz: float = 125_000.0
    full_scale_v: float = 1.0
    exponent: float = 1.6
    tau_s: float = 0.65e-6
    hold_s: float = 6e-6
    t1_s: float = 0.0
    t2_s: float = 0.0
    gain: float = 1.0
    lead_factor: float = 1.0


@dataclass(frozen=True)
class Evolution:
    rabi_hz: np.ndarray
    bloch: np.ndarray

    @property
    def population(self):
        return np.clip((1 - self.bloch[:, 2]) / 2, 0, 1)

    def fidelity(self, target):
        """Final overlap with a pure target, including for a mixed output state."""
        return float(np.clip((1 + self.bloch[-1] @ target.bloch[-1]) / 2, 0, 1))


@dataclass(frozen=True)
class Simulation:
    config: Experiment
    edges_s: np.ndarray
    phase_rad: np.ndarray
    ideal: Evolution
    direct: Evolution
    corrected: Evolution
    direct_v: np.ndarray
    corrected_v: np.ndarray
    saturated: bool

    @property
    def amplitude_only(self):
        return not np.any(self.phase_rad)

    @property
    def dt(self):
        return 1 / self.config.rate_hz


def _validate(c):
    if c.shape not in SHAPES:
        raise ValueError("Choose a supported sequence and pulse shape.")
    positive = (c.rate_hz, c.width_s, c.full_scale_hz, c.exponent, c.full_scale_v)
    nonnegative = (c.gap_s, c.tau_s, c.hold_s, c.area_pi, c.gain, c.lead_factor)
    if (not np.isfinite((*positive, *nonnegative, c.detuning_hz, c.final_phase_rad)).all()
            or min(positive) <= 0 or min(nonnegative) < 0):
        raise ValueError("Check timing, amplitude and frequency values.")


def _sequence(c):
    if c.sequence not in SEQUENCES:
        raise ValueError("Choose a supported sequence.")
    areas = {"Rabi": [c.area_pi], "Ramsey": [0.5, 0.5], "Spin echo": [0.5, 1.0, 0.5]}[c.sequence]
    n = round(c.width_s * c.rate_hz)
    gap = round(c.gap_s * c.rate_hz)
    hold = round(c.hold_s * c.rate_hz)
    total = len(areas) * n + (len(areas) - 1) * gap + hold
    if n < 8:
        raise ValueError("Use at least 8 samples per pulse. Increase width or sample rate.")
    if total > MAX_STEPS:
        raise ValueError(f"More than {MAX_STEPS:,} samples. Reduce time or sample rate.")
    x = (np.arange(n) + 0.5) / n
    if c.shape == "Gaussian":
        envelope = np.exp(-0.5 * ((x - 0.5) * 6) ** 2)
    elif c.shape == "Blackman":
        envelope = 0.42 - 0.5 * np.cos(2 * np.pi * x) + 0.08 * np.cos(4 * np.pi * x)
    else:
        envelope = np.ones(n)
    # Normalize the actual sampled area, including the last dwell interval.
    envelope *= 0.5 * c.rate_hz / envelope.sum()
    target = np.zeros(total)
    phase = np.zeros(total)
    for i, area in enumerate(areas):
        start = i * (n + gap)
        target[start:start+n] = area * envelope
    if len(areas) > 1:
        phase[start:] = c.final_phase_rad % (2 * np.pi)
    return target, phase


def evolve(rabi_hz, phase_rad, detuning_hz, dt, *, t1_s=0., t2_s=0.):
    """Exact unitary steps with optional symmetric damping. Row zero is the initial state."""
    rabi_hz, phase_rad = np.broadcast_arrays(np.asarray(rabi_hz, float), np.asarray(phase_rad, float))
    if (rabi_hz.ndim != 1 or not np.isfinite(rabi_hz).all() or not np.isfinite(phase_rad).all()
            or not np.isfinite([detuning_hz, dt]).all() or dt <= 0):
        raise ValueError("Supply finite one-dimensional fields and a positive sample interval.")
    freq = np.hypot(rabi_hz, detuning_hz)
    scale = np.pi * dt * np.sinc(freq * dt)
    a = np.cos(np.pi * dt * freq) + 1j * detuning_hz * scale
    b = -1j * rabi_hz * scale * np.exp(-1j * phase_rad)
    if not np.isfinite([t1_s, t2_s]).all() or min(t1_s, t2_s) < 0 or (t1_s and t2_s > 2*t1_s):
        raise ValueError("Require T₂ ≤ 2 T₁. Set T₂ to zero for relaxation alone.")
    if t1_s or t2_s:
        # Symmetric half-damping / unitary / half-damping steps. A zero
        # T2 setting adds no pure dephasing beyond that implied by T1.
        longitudinal = np.exp(-dt/(2*t1_s)) if t1_s else 1.
        transverse = np.exp(-dt/(2*t2_s)) if t2_s else np.sqrt(longitudinal)
        xy, z = 0j, 1.
        bloch = np.empty((len(a)+1, 3))
        bloch[0] = (0, 0, 1)
        # xy = 2 rho_eg. Propagate U rho U† using U = [[a,b],[-b*,a*]].
        terms = zip(a.conj()**2, b.conj()**2, -2*(a*b).conj(),
                    abs(a)**2 - abs(b)**2, 2*a.conj()*b)
        for i, (aa, bb, ab, zz, cross) in enumerate(terms, 1):
            xy *= transverse
            z = 1 + (z - 1) * longitudinal
            xy, z = (aa*xy - bb*xy.conjugate() + ab*z, zz*z + (cross*xy).real)
            xy *= transverse
            z = 1 + (z - 1) * longitudinal
            bloch[i] = xy.real, xy.imag, z
        return Evolution(rabi_hz, bloch)
    state = np.empty((len(freq) + 1, 2), complex)
    state[0] = g, e = 1.0, 0.0
    for i, (aa, bb, cc, dd) in enumerate(zip(a, b, -b.conj(), a.conj()), 1):
        g, e = aa * g + bb * e, cc * g + dd * e
        state[i] = g, e
    coherence = 2 * state[:, 0].conj() * state[:, 1]
    z = np.abs(state[:, 0]) ** 2 - np.abs(state[:, 1]) ** 2
    return Evolution(rabi_hz, np.column_stack((coherence.real, coherence.imag, z)))


def optical_power(command, tau_s, dt):
    """Normalized power at dwell midpoints after zero-order-held power commands."""
    if tau_s == 0:
        return command.copy()
    half = -np.expm1(-0.5 * dt / tau_s)
    full = half * (2 - half)
    power = 0.0
    result = np.empty_like(command, dtype=float)
    for i, level in enumerate(command):
        step = level - power
        result[i] = power + half * step
        power += full * step
    return result


def simulate(config=Experiment(), *, voltage_v=None):
    """Compare an ideal resonant reference with two detuned optical responses."""
    _validate(config)
    dt = 1 / config.rate_hz
    if voltage_v is None:
        target, phase = _sequence(config)
        wanted = (target / config.full_scale_hz) ** 2
    else:
        # An editor voltage is a direct command, with the linear power
        # conversion as its reference. Never normalize or pad input samples.
        values = np.asarray(voltage_v, dtype=float)
        if values.ndim != 1 or not 8 <= len(values) <= MAX_STEPS:
            raise ValueError(f"Choose an editor channel with 8–{MAX_STEPS:,} samples.")
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > config.full_scale_v:
            raise ValueError("Editor voltage must be finite and between 0 V and full scale.")
        wanted = values / config.full_scale_v
        target = config.full_scale_hz * np.sqrt(wanted)
        phase = np.zeros_like(target)
    # Direct control assumes linear V -> power. Invert the static power law
    # after adding a bounded derivative lead for the first-order low-pass.
    direct = np.clip(wanted, 0, 1)
    lead = wanted + config.lead_factor * config.tau_s / dt * np.gradient(wanted)
    command = config.gain * np.maximum(lead, 0) ** (1 / config.exponent)
    corrected = np.minimum(command, 1)

    def predict(voltage):
        p = optical_power(voltage ** config.exponent, config.tau_s, dt)
        field = config.full_scale_hz * np.sqrt(np.maximum(p, 0))
        return evolve(field, phase, config.detuning_hz, dt, t1_s=config.t1_s, t2_s=config.t2_s)

    return Simulation(config, np.arange(len(target) + 1) * dt, phase,
                      evolve(target, phase, 0.0, dt), predict(direct), predict(corrected),
                      direct * config.full_scale_v, corrected * config.full_scale_v,
                      bool(command.max() > 1 + 1e-12 or wanted.max() > 1 + 1e-12))
