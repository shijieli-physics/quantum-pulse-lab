"""Offline single-step photodiode calibration for a first-order power model."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StepFit:
    onset_s: float
    tau_s: float
    baseline_v: float
    plateau_v: float
    relative_rms: float

    def predict(self, t):
        x = np.maximum(t - self.onset_s, 0) / self.tau_s
        return self.baseline_v - (self.plateau_v - self.baseline_v) * np.expm1(-x)


def read_capture(path):
    """Read triggered scope exports and simple two-column time_s,voltage_v CSV."""
    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("Use a shorter step capture (up to 64 MiB).")
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.startswith("# mode=") and line.strip() != "# mode=triggered":
                raise ValueError("Use a triggered capture for response calibration.")
            if line.strip() and not line.startswith("#"):
                break
        else:
            raise ValueError("No CSV header found.")
        header = [s.strip() for s in line.split(",")]
        channels = header[1:]
        allowed = {"voltage_v", "CH1_V", "CH2_V", "CH3_V", "CH4_V"}
        if (header[0] != "time_s" or not channels or len(set(channels)) != len(channels)
                or not set(channels) <= allowed):
            raise ValueError("Expected time_s followed by CH1_V … CH4_V or voltage_v.")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2, max_rows=1_000_001)
    if rows.shape[0] > 1_000_000:
        raise ValueError("Use a shorter capture (up to 1,000,000 samples).")
    if rows.shape[1] != len(header) or not np.isfinite(rows).all():
        raise ValueError("Check column counts and remove missing or nonfinite values.")
    return rows[:, 0], dict(zip(channels, rows[:, 1:].T))


def fit_step(time_s, voltage_v):
    """Fit offset, gain, onset and time constant to one resolved, settled step."""
    t, v = np.asarray(time_s, float), np.asarray(voltage_v, float)
    if (t.ndim != 1 or t.shape != v.shape or t.size < 32 or not np.isfinite(t).all()
            or not np.isfinite(v).all() or not np.all(np.diff(t) > 0)):
        raise ValueError("Use at least 32 finite samples with strictly increasing time.")
    k = t.size // 10
    base, top = np.median(v[:k]), np.median(v[-k:])
    span = top - base
    noise = max(np.std(v[:k]), np.std(v[-k:]))
    if abs(span) <= max(1e-12, 10 * noise):
        raise ValueError("Need a clear step with stable initial and final plateaus.")
    y = (v - base) / span
    middle = (y > 0.10) & (y < 0.90)
    if middle.sum() < 5:
        raise ValueError("Step is under-resolved. Increase the acquisition sample rate.")
    # Regress t against -log(1-y) for a scale-independent starting estimate.
    tau, onset = np.polyfit(-np.log1p(-y[middle]), t[middle] - t[0], 1)
    total = t[-1] - t[0]
    delta = t - t[0]
    offset, gain = 0.0, 1.0
    for _ in range(12):
        if not 0 < tau < total or not 0 <= onset < total:
            raise ValueError("No single exponential step found in this window.")
        x = (delta - onset) / tau
        tail = np.exp(-np.maximum(x, 0))
        active = gain * tail * (x > 0)
        jac = np.column_stack((np.ones_like(x), 1 - tail, -active, -active * x))
        change, _, rank, _ = np.linalg.lstsq(jac, y - offset - gain * (1 - tail), rcond=None)
        if rank < 4:
            raise ValueError("Insufficient information to fit a step.")
        offset += change[0]
        gain += change[1]
        onset += tau * change[2]
        tau *= 1 + change[3]
        if np.linalg.norm(change) < 1e-8:
            break
    if (not 0 < tau < total or not delta[3] <= onset <= total - 4 * tau
            or not 0.8 < gain < 1.2 or np.count_nonzero((delta > onset) & (delta < onset + 2.3*tau)) < 5):
        raise ValueError("Include a resolved edge, baseline and at least four time constants after onset.")
    predicted = offset + gain * (-np.expm1(-np.maximum(delta - onset, 0) / tau))
    residual = y - predicted
    rms = np.sqrt(np.mean(residual**2)) / gain
    # Long plateaus can hide a poor edge fit in the full-record residual.
    edge = (delta >= onset) & (delta <= onset + 3 * tau)
    edge_rms = np.sqrt(np.mean(residual[edge]**2)) / gain
    if not np.isfinite(rms) or max(rms, edge_rms) > .05 or np.max(abs(residual)) > .25:
        raise ValueError("A single exponential describes this trace poorly. Check the channel and window.")
    return StepFit(float(t[0] + onset), float(tau), float(base + span * offset),
                   float(base + span * (offset + gain)), float(rms))
