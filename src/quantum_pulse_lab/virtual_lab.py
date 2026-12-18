"""Shot-to-shot feedback on a virtual photodiode. No instrument or network I/O."""
from dataclasses import asdict, dataclass, replace
import csv
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .dynamics import Experiment, evolve, optical_power, simulate

PROFILES = ("Nominal", "Drift", "Noisy", "Saturation")
CHALLENGES = ("Gain step", "Signal loss")
POLICIES = ("Adaptive ILC", "Fixed ILC", "Open loop")
MAX_SHOTS = 40


def bounded(value, lo, hi, name, *, integer=False):
    if (type(value) not in (int, float) or (integer and type(value) is not int)
            or not lo <= value <= hi):
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return value


@dataclass(frozen=True)
class Decision:
    gain: float
    advance_us: float
    smoothing_us: float

    def __post_init__(self):
        bounded(self.gain, 0, .95, "Update gain")
        bounded(self.advance_us, 0, 3, "Advance (µs)")
        bounded(self.smoothing_us, 0, 1, "Smoothing (µs)")


@dataclass(frozen=True)
class Shot:
    number: int
    drive: np.ndarray
    measured: np.ndarray
    rmse: float
    peak_error: float
    lag_us: float
    overlap: float
    decision: Decision
    method: str

    def summary(self):
        return dict(shot=self.number, power_rmse_fs=self.rmse, max_error_fs=self.peak_error,
                    centroid_lag_us=self.lag_us, estimated_overlap=self.overlap,
                    peak_drive_fraction=float(self.drive.max()), update=asdict(self.decision),
                    method=self.method)


def _plant(profile, seed, dt, *, evaluator=False):
    """Return a detector or a separate deterministic pre-detector replay for scoring."""
    rng = np.random.default_rng(seed)
    exponent = rng.uniform(1.35, 1.85)
    tau = rng.uniform(.35, .65)*1e-6
    delay = rng.uniform(.12, .38)*1e-6
    gain = rng.uniform(.92, 1.02)
    noise = .012 if profile == "Noisy" else .0015

    def measure(drive, number):
        # Matching shot indices across controllers get identical disturbances.
        jitter, thermal = (.065 if profile == "Noisy" else .015), (.012 if profile == "Drift" else .001)
        draw = np.random.default_rng([seed, number, 437])
        shift = max(0, delay + draw.normal(0, jitter)*1e-6) / dt
        dac = np.rint(drive * 16383) / 16383
        rf = optical_power(dac, .08e-6, dt)
        scale = gain * (1 - thermal*min(number-1, 25))
        if profile == "Gain step" and number >= 5:
            scale *= .75
        power = optical_power(scale * rf**exponent, tau, dt)
        grid = np.arange(len(drive))
        signal = np.interp(grid - shift, grid, power, left=0)
        if evaluator:
            return signal
        if profile == "Signal loss" and number >= 5:
            signal = np.zeros_like(signal)
        ceiling = .40 if profile == "Saturation" else 1.
        return np.rint(np.clip(signal + draw.normal(0, noise, len(drive)), 0, ceiling)*4095)/4095
    return measure


def _smooth(values, width):
    width = min(round(width), len(values)//4)
    if width < 1:
        return values
    kernel = np.arange(1, width+2, dtype=float)
    kernel = np.r_[kernel, kernel[-2::-1]]
    return np.convolve(values, kernel/kernel.sum(), mode="same")


def _limit(drive, dt):
    # Normalized virtual limits only. Enforce both polarities of slew and zero endpoints.
    step = min(1., dt * 3e6)
    x = np.clip(drive, 0, 1)
    x[0] = x[-1] = 0
    ramp = np.arange(len(x))*step
    for view in (x, x[::-1]):
        view[:] = np.minimum.accumulate(view - ramp) + ramp
    return np.clip(x, 0, 1)


def centroid(values, times):
    weights = np.maximum(values - .02*values.max(), 0)
    return float((weights @ times)/weights.sum()) if weights.sum() else 0.


class VirtualLab:
    """One immutable sequence and a finite sequence of observations and updates."""
    def __init__(self, config=Experiment(), *, seed=17, profile="Nominal", budget=12,
                 tolerance=.005, voltage_v=None, channel=1):
        bounded(seed, 0, 2**31-1, "Seed", integer=True)
        bounded(budget, 1, MAX_SHOTS, "Budget", integer=True)
        bounded(tolerance, 0, .2, "RMSE tolerance")
        if profile not in PROFILES + CHALLENGES or channel not in (1, 2):
            raise ValueError("Unsupported profile or channel.")
        if not 1e6 <= config.rate_hz <= 60e6:
            raise ValueError("Virtual Lab requires a sample rate between 1 and 60 MSa/s.")
        self.sim = simulate(config, voltage_v=voltage_v)
        target = (self.sim.ideal.rabi_hz/config.full_scale_hz)**2
        if target.max() > 1 + 1e-10 or target.max() < .01:
            raise ValueError("Target peak must be 1–100% of full-scale power. Adjust width or full-scale Rabi frequency.")
        self.target = np.minimum(target, 1.)
        self.target.setflags(write=False)
        self.config, self.seed, self.profile = config, seed, profile
        self.budget, self.tolerance, self.channel = budget, tolerance, channel
        self.time_us = self.sim.edges_s[:-1]*1e6
        self._measure = _plant(profile, seed, self.sim.dt)
        self.shots = []
        self.stop_reason = ""
        self.events = []
        self.started = None
        self.seconds = 0.

    @property
    def best(self):
        return min(self.shots, key=lambda shot: shot.rmse, default=None)

    def next_decision(self, method):
        if method not in POLICIES:
            raise ValueError("Unknown feedback policy.")
        if not self.shots or method == "Open loop":
            return Decision(0., 0., 0.)
        if method == "Fixed ILC":
            return Decision(.55, .4, .1)
        latest = self.shots[-1]
        advance = np.clip(self.shots[0].lag_us*.75, 0, 2.)
        worse = latest.rmse > self.best.rmse*1.08
        return Decision(.28 if worse else .72, round(float(advance), 4), .2 if worse else .10)

    def step(self, method="Adaptive ILC", decision=None):
        if self.stop_reason or len(self.shots) >= self.budget:
            raise ValueError("Run complete. Start a new sequence.")
        if decision is not None and (not self.shots or not isinstance(decision, Decision)):
            raise ValueError("Run a baseline before supplying a bounded correction.")
        if self.started is None:
            self.started = monotonic()
        action = decision or self.next_decision(method)
        if self.shots and method != "Open loop":
            previous = self.shots[-1]
            error = self.target - previous.measured
            smooth = _smooth(error, action.smoothing_us/(self.sim.dt*1e6))
            update = np.interp(self.time_us + action.advance_us, self.time_us, smooth, right=0.)
            drive = previous.drive + np.clip(action.gain*update, -.15, .15)
        else:
            drive = self.target.copy()
        drive = _limit(drive, self.sim.dt)
        number = len(self.shots) + 1
        measured = self._measure(drive, number)
        if not np.isfinite(measured).all() or measured.shape != self.target.shape:
            raise ValueError("Invalid virtual scope trace.")
        error = self.target - measured
        c = self.config
        # This is a photodiode-derived model estimate, never atomic readout.
        field = c.full_scale_hz * np.sqrt(measured)
        state = evolve(field, self.sim.phase_rad, c.detuning_hz, self.sim.dt, t1_s=c.t1_s, t2_s=c.t2_s)
        drive.setflags(write=False)
        measured.setflags(write=False)
        shot = Shot(number, drive, measured, float(np.sqrt(np.mean(error**2))), float(np.max(abs(error))),
                    centroid(measured, self.time_us) - centroid(self.target, self.time_us),
                    state.fidelity(self.sim.ideal), action, method if number > 1 else "Baseline")
        self.shots.append(shot)
        self.seconds = monotonic() - self.started
        if shot.rmse <= self.tolerance:
            self.stop_reason = "Tolerance reached"
        elif number >= self.budget:
            self.stop_reason = "Shot limit reached"
        return shot

    def run(self, method="Adaptive ILC"):
        while not self.stop_reason:
            self.step(method)
        return self.summary()

    def summary(self):
        return dict(virtual=True, budget=self.budget, tolerance_fs=self.tolerance,
                    status=self.stop_reason or ("Paused" if self.shots else "Ready"),
                    shots=len(self.shots), best=self.best.summary() if self.shots else None,
                    latest=self.shots[-1].summary() if self.shots else None)

    def preview(self):
        if self.best is None or not self.sim.amplitude_only:
            raise ValueError("Only an acquired amplitude-only drive can be staged.")
        return replace(self.sim, corrected_v=self.best.drive * self.config.full_scale_v)

    def report(self):
        return dict(format="qpl-virtual-1", simulation_only=True, config=asdict(self.config),
                    profile=self.profile, seed=self.seed, channel=self.channel,
                    elapsed_s=self.seconds, summary=self.summary(),
                    history=[s.summary() for s in self.shots], agent_events=self.events)

    def export(self, path):
        if not self.shots:
            raise ValueError("Acquire at least one shot first.")
        first, best = self.shots[0], self.best
        text = (f"# Virtual calibration · {self.profile}\n\n"
                f"Seed {self.seed}. {len(self.shots)} virtual shots. {self.stop_reason or 'Paused'}.\n\n"
                f"Power RMSE changed from {first.rmse:.4%} to {best.rmse:.4%} of full scale "
                f"at the best observed shot ({best.number}).\n\n"
                "Errors cover the full sampled window. The reported state overlap is a model "
                "estimate derived from noisy virtual power, not a gate measurement. "
                "Selecting the best observed shot can favor noise. No instrument was used.\n")
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("report.md", text)
            archive.writestr("run.json", json.dumps(self.report(), indent=2, allow_nan=False))
            with archive.open("traces.csv", "w") as out:
                out.write(b"shot,time_us,phase_rad,target_power_fs,drive_v,scope_power_fs,residual_fs\n")
                for s in self.shots:
                    rows = np.column_stack((np.full(len(self.target), s.number), self.time_us,
                                            self.sim.phase_rad, self.target, s.drive*self.config.full_scale_v,
                                            s.measured, self.target-s.measured))
                    np.savetxt(out, rows, delimiter=",", fmt="%.12g")


def benchmark(seeds=range(10), budget=12):
    """Matched final shots at an equal budget. Do not score the minimum over shots."""
    for profile in PROFILES:
        for seed in seeds:
            for method in POLICIES:
                lab = VirtualLab(seed=seed, profile=profile, budget=budget, tolerance=0.)
                lab.run(method)
                yield dict(profile=profile, seed=seed, method=method, shots=len(lab.shots),
                           first_rmse=lab.shots[0].rmse, final_rmse=lab.shots[-1].rmse,
                           final_peak_error=lab.shots[-1].peak_error, estimated_overlap=lab.shots[-1].overlap,
                           elapsed_s=lab.seconds)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compare three offline virtual calibration baselines.")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    rows = list(benchmark())
    with args.csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
