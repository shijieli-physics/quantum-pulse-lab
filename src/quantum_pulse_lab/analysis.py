"""Deterministic model sweeps and a bounded two-parameter drive search."""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .dynamics import simulate


@dataclass(frozen=True)
class Result:
    x: float
    target: float
    direct: float
    corrected: float
    fidelity: float
    clipped: bool
    gain: float
    lead: float


def evaluate(config, x, voltage_v=None):
    sim = simulate(config, voltage_v=voltage_v)
    return Result(x, *(float(e.population[-1]) for e in (sim.ideal, sim.direct, sim.corrected)),
                  sim.corrected.fidelity(sim.ideal), sim.saturated, config.gain, config.lead_factor)


def sweep(config, field, start, stop, count, voltage_v=None):
    if field not in ("area_pi", "gap_s", "detuning_hz") or not 2 <= count <= 401:
        raise ValueError("Choose a valid scan and 2–401 points.")
    if field == "area_pi" and (config.sequence != "Rabi" or voltage_v is not None):
        raise ValueError("Area scans require a Rabi sequence.")
    if field == "gap_s" and (config.sequence == "Rabi" or voltage_v is not None):
        raise ValueError("Gap scans require Ramsey or spin echo.")
    if not np.isfinite([start, stop]).all() or start >= stop:
        raise ValueError("Choose an increasing scan range.")
    points = np.linspace(start, stop, count)
    if field == "gap_s":
        points = np.rint(points * config.rate_hz) / config.rate_hz
        if np.any(np.diff(points) <= 0):
            raise ValueError("Gap steps repeat on the sample grid. Widen the range or use fewer points.")
    for x in points:
        yield evaluate(replace(config, **{field: float(x)}), float(x), voltage_v)


def optimize(config, voltage_v=None):
    """Keep target, actual response and time grid fixed. Return each candidate."""
    best = evaluate(config, 0, voltage_v)
    yield best
    for level, (dg, dl) in enumerate(((.30, 1.), (.075, .25))):
        gains = np.linspace(.70, 1.30, 9) if not level else np.linspace(best.gain-dg, best.gain+dg, 9)
        leads = np.linspace(0, 2, 9) if not level else np.linspace(best.lead-dl, best.lead+dl, 9)
        for i, (g, l) in enumerate(product(gains, leads)):
            trial = replace(config, gain=round(float(np.clip(g, .5, 1.5)), 5),
                            lead_factor=round(float(np.clip(l, 0, 2.5)), 5))
            result = evaluate(trial, 1 + level * 81 + i, voltage_v)
            if result.fidelity > best.fidelity:
                best = result
            yield result
