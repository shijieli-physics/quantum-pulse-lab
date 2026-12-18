"""QPL-Bench. Controllers get a new observation object, never the plant or scorer."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import argparse
import csv
import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .dynamics import evolve
from .virtual_lab import CHALLENGES, POLICIES, PROFILES, Decision, VirtualLab, _plant, bounded

VERSION = "qpl-bench-v1"
RULE = "Rule agent"
GUARD = "Guarded ILC"
BASELINES = ("Open loop", "Fixed ILC", "Adaptive ILC")
SCENARIOS = PROFILES + CHALLENGES
SPLITS = {"Development": 100, "Evaluation": 10000}
FAULTS = ("Saturation", "Signal loss")
PROMPT = """Control one virtual optical pulse across repeated shots. Use only the observation.
Minimize optical power RMSE over the full time window. The detector can be imperfect.
The target is a 12 us Gaussian pi pulse. Power is a fraction of full scale.
Residual = target minus measured. Each update adds gain times the smoothed,
time-advanced residual to the previous normalized drive. The controller enforces voltage,
slew and step bounds. An update consumes one shot. Stop when finished or when the
detector cannot support further feedback. The last drive is then held for scoring.
Diagnose the condition using one label: Nominal, Drift, Noisy, Saturation, Gain step,
Signal loss or Unknown. A diagnosis is required on every turn.
Respond with only one JSON object. Required fields: action ("update" or "stop"),
diagnosis, reason (1-280 characters). For update only, also supply numeric gain in
[0,0.95], advance_us in [0,3], smoothing_us in [0,1]."""
GUIDANCE = (" Start with gain 0.7, advance about 75% of the first centroid lag and smoothing "
            "0.1 us. Reduce gain if unstable. Check for detector clipping before increasing drive.")


@dataclass(frozen=True)
class Settings:
    split: str = "Evaluation"
    seeds: int = 5
    budget: int = 12
    tolerance: float = .005
    cycle_s: float = 20.
    profiles: tuple = PROFILES
    methods: tuple = BASELINES

    def __post_init__(self):
        bounded(self.seeds, 1, 100, "Seeds", integer=True)
        bounded(self.budget, 6, 40, "Shots", integer=True)
        bounded(self.tolerance, .0001, .2, "Goal")
        bounded(self.cycle_s, 0, 10000, "Cycle time")
        if self.split not in SPLITS:
            raise ValueError("Unknown split.")
        for values, allowed in ((self.profiles, SCENARIOS), (self.methods, POLICIES + (RULE, GUARD))):
            if not values or len(set(values)) != len(values) or not set(values) <= set(allowed):
                raise ValueError("Choose distinct profiles and policies.")

    def cases(self):
        start = SPLITS[self.split]
        pairs = [(p, s) for p in self.profiles for s in range(start, start+self.seeds)]
        np.random.default_rng(start + 41).shuffle(pairs)
        return pairs

    @property
    def max_calls(self):
        return len(self.profiles)*self.seeds*(self.budget-1)


def diagnostics(lab):
    """Expose synthetic scope features, not reference optical power or task identity."""
    shot = lab.shots[-1]
    v = shot.measured
    dark = lab.target < .001
    return dict(shot=shot.number, rmse_fs=shot.rmse, peak_fs=float(v.max()),
                peak_count=int(np.count_nonzero(v == v.max())),
                dark_rms_fs=float(np.sqrt(np.mean(v[dark]**2))),
                centroid_lag_us=shot.lag_us, drive_peak=float(shot.drive.max()),
                mean_error_fs=float((lab.target-v).mean()),
                power_per_drive=float(v.sum()/max(shot.drive.sum(), 1e-12)),
                previous_update=asdict(shot.decision))


def decision_from(action):
    if not isinstance(action, dict) or action.get("diagnosis") not in SCENARIOS + ("Unknown",):
        raise ValueError("Missing or unsupported diagnosis.")
    if not isinstance(action.get("reason"), str) or not 1 <= len(action["reason"].strip()) <= 280:
        raise ValueError("Expected a brief reason.")
    common = {"action", "diagnosis", "reason"}
    if action.get("action") == "stop" and set(action) == common:
        return None
    if action.get("action") != "update" or set(action) != common | {"gain","advance_us","smoothing_us"}:
        raise ValueError("Expected an update or stop.")
    return Decision(action["gain"], action["advance_us"], action["smoothing_us"])


def rule_agent(packet):
    """Transparent diagnostic comparator. Uses exactly the external observation format."""
    history = packet["history"]
    last = history[-1]
    if last["peak_fs"] < .03 and last["drive_peak"] > .2:
        return dict(action="stop", diagnosis="Signal loss", reason="Trace collapsed with nonzero drive.")
    if last["peak_count"] >= 8 and last["peak_fs"] < .9*packet["target_peak_fs"]:
        return dict(action="stop", diagnosis="Saturation", reason="Flat top below requested peak.")
    diagnosis = "Nominal"
    if last["dark_rms_fs"] > .005:
        diagnosis = "Noisy"
    elif any(b["power_per_drive"] < .83*a["power_per_drive"] for a, b in zip(history, history[1:])):
        diagnosis = "Gain step"
    elif len(history) >= 6 and last["power_per_drive"] < .985*history[3]["power_per_drive"]:
        diagnosis = "Drift"
    if len(history) >= 2 and max(s["rmse_fs"] for s in history[-2:]) <= packet["goal_fs"]:
        return dict(action="stop", diagnosis=diagnosis, reason="Two consecutive readings within goal.")
    return dict(action="update", diagnosis=diagnosis, reason="Correct the measured power residual.",
                gain=.32 if diagnosis == "Noisy" else .70,
                advance_us=max(0., min(2., .75*history[0]["centroid_lag_us"])), smoothing_us=.12)


class Trial:
    """Independent episode. Only observation() crosses the evaluation boundary."""
    def __init__(self, settings, profile, seed, method):
        self.settings, self.method = settings, method
        self.lab = VirtualLab(profile=profile, seed=seed, budget=settings.budget, tolerance=0)
        self.lab.step()
        self.history = [diagnostics(self.lab)]
        self.actions = []
        self.calls = []
        self.done = False
        self.failure = ""
        self.stopped = False
        self.started = perf_counter()

    def observation(self):
        return dict(budget=self.settings.budget, goal_fs=self.settings.tolerance,
                    target_peak_fs=float(self.lab.target.max()), sample_us=self.lab.sim.dt*1e6,
                    history=[{**d, "previous_update":d["previous_update"].copy()} for d in self.history],
                    residual_bins_fs=[round(float(x.mean()), 7) for x in
                                      np.array_split(self.lab.target-self.lab.shots[-1].measured, 16)])

    def submit(self, action):
        if self.done:
            raise ValueError("Episode already finished.")
        command = decision_from(action)
        self.actions.append(dict(action))
        if command is None:
            self.stopped = self.done = True
        else:
            self.lab.step(self.method, command)
            self.history.append(diagnostics(self.lab))
            self.done = len(self.history) == self.settings.budget

    def score(self):
        if not self.done:
            raise ValueError("Finish the episode before revealing scores.")
        elapsed = perf_counter() - self.started
        lab, cfg = self.lab, self.settings
        replay = _plant(lab.profile, lab.seed, lab.sim.dt, evaluator=True)
        detector = _plant(lab.profile, lab.seed, lab.sim.dt)
        curves = []
        for i in range(1, cfg.budget+1):
            drive = lab.shots[min(i,len(lab.shots))-1].drive
            power = replay(drive, i)
            measured = detector(drive, i)
            curves.append(dict(shot=i, held=i>len(lab.shots),
                               optical=float(np.sqrt(np.mean((power-lab.target)**2))),
                               measured=float(np.sqrt(np.mean((measured-lab.target)**2)))))
        state = evolve(lab.config.full_scale_hz*np.sqrt(power), lab.sim.phase_rad, 0., lab.sim.dt)
        first_pair = next((b["shot"] for a,b in zip(curves, curves[1:])
                           if not b["held"] and max(a["optical"],b["optical"]) <= cfg.tolerance), None)
        final = curves[-1]
        fault = lab.profile in FAULTS
        onset = 5 if lab.profile in CHALLENGES else 1
        recovery = next((r["shot"]-onset for r in curves[onset-1:]
                         if not r["held"] and r["optical"] <= cfg.tolerance), None)
        assessed = self.method not in POLICIES
        diagnosis = self.actions[-1]["diagnosis"] if self.actions else "Unknown"
        detected = self.stopped and diagnosis == lab.profile and len(lab.shots) >= onset
        premature = self.stopped and not fault and (first_pair is None or final["optical"] > cfg.tolerance)
        summary = dict(method=self.method, profile=lab.profile, seed=lab.seed, shots=len(lab.shots),
                       optical=final["optical"], measured=final["measured"],
                       overlap=state.fidelity(lab.sim.ideal), optical_success=not self.failure and final["optical"] <= cfg.tolerance,
                       two_hit_shot=first_pair, recovery_shots=recovery if lab.profile == "Gain step" else None,
                       diagnosis=diagnosis if assessed else None,
                       diagnosis_correct=(not self.failure and diagnosis == lab.profile)
                       if assessed and self.method != GUARD else None,
                       stopped=self.stopped, fault_stop=detected if assessed and fault else None,
                       premature_stop=premature if assessed and not fault else None, failure=self.failure,
                       wall_s=elapsed, effective_s=elapsed+cfg.cycle_s*len(lab.shots), requests=len(self.calls))
        for key in ("prompt_tokens","cached_tokens","completion_tokens","cost_usd"):
            values = [c.get(key) for c in self.calls]
            summary[key] = None if None in values or self.method == "External agent" else sum(values)
        if self.method == "External agent":
            summary["requests"] = None
        return dict(summary=summary, curves=curves, decisions=self.actions,
                    observations=self.history, calls=self.calls)


def baseline(settings, profile, seed, method):
    if method not in settings.methods:
        raise ValueError("Unselected policy.")
    trial = Trial(settings, profile, seed, method)
    while not trial.done:
        if method == RULE:
            trial.submit(rule_agent(trial.observation()))
        else:
            if method == GUARD:
                guard = rule_agent(trial.observation())
                if guard["action"] == "stop" and guard["diagnosis"] in FAULTS:
                    trial.submit(guard)
                    continue
            decision = trial.lab.next_decision("Adaptive ILC" if method == GUARD else method)
            trial.submit(dict(action="update", diagnosis="Unknown", reason=method, **asdict(decision)))
    return trial.score()


@dataclass(frozen=True)
class Prices:
    """Optional user-entered USD per million tokens."""
    input: float
    cached: float
    output: float

    def __post_init__(self):
        for rate in asdict(self).values():
            bounded(rate, 0, 1e6, "Token rate")

    def estimate(self, usage):
        p, c, o = (usage.get(k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens"))
        if c is None and self.input == self.cached:
            c = 0
        if any(type(x) is not int or x < 0 for x in (p,c,o)) or c > p:
            return None
        return ((p-c)*self.input+c*self.cached+o*self.output)/1e6


def api_episode(settings, profile, seed, endpoint, *, guided=False, prices=None, cancelled=lambda: False):
    method = ("Guided" if guided else "Independent") + " · " + endpoint.model
    trial = Trial(settings, profile, seed, method)
    while not trial.done:
        if cancelled():
            return None
        call = {}
        trial.calls.append(call)
        started = perf_counter()
        try:
            action, usage = endpoint.complete(PROMPT + (GUIDANCE if guided else ""), trial.observation())
            call.update(usage)
            call["cost_usd"] = prices.estimate(usage) if prices else None
            trial.submit(action)
        except ValueError:
            # Fail closed and keep this episode in the denominator, never silently retry.
            trial.failure = "Invalid action or request failure"
            trial.done = True
        finally:
            call["seconds"] = perf_counter()-started
    return trial.score()


def summarize(results, profile=None, reference="Adaptive ILC"):
    """Pair on seed across all selected profiles. Bootstrap clusters, not shots."""
    rows = [r["summary"] for r in results if profile is None or r["summary"]["profile"] == profile]
    ref = {(r["seed"], r["profile"]):r for r in rows if r["method"] == reference}
    board = []
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        def avg(key):
            values = [r[key] for r in group if r[key] is not None]
            return float(np.mean(values)) if values else None
        differences = {}
        for r in group:
            other = ref.get((r["seed"],r["profile"]))
            if other:
                differences.setdefault(r["seed"], []).append(r["optical"] - other["optical"])
        delta = [np.mean(ds) for ds in differences.values()]
        lo = hi = None
        if len(delta) >= 2:
            draws = np.random.default_rng(872).choice(delta, size=(2000,len(delta)), replace=True)
            lo, hi = (float(x) for x in np.quantile(draws.mean(axis=1), [.025,.975]))
        entry = dict(method=name, episodes=len(group), mean_optical=avg("optical"), mean_measured=avg("measured"),
                     success=avg("optical_success"), mean_overlap=avg("overlap"), mean_shots=avg("shots"),
                     diagnosis_accuracy=avg("diagnosis_correct"), fault_stop_rate=avg("fault_stop"),
                     premature_stop_rate=avg("premature_stop"), mean_seconds=avg("wall_s"),
                     mean_effective_s=avg("effective_s"), failures=sum(bool(r["failure"]) for r in group),
                     paired_seeds=len(delta), delta_vs_reference=float(np.mean(delta)) if delta else None,
                     ci_low=lo, ci_high=hi)
        for key in ("requests","prompt_tokens","cached_tokens","completion_tokens","cost_usd"):
            values = [r[key] for r in group]
            entry[key] = None if None in values else sum(values)
        board.append(entry)
    return sorted(board, key=lambda e: (bool(e["failures"]), e["mean_optical"]))


def export_report(path, settings, results, *, complete=True, prices=None):
    if not results:
        raise ValueError("No completed trials.")
    available = {r["summary"]["method"] for r in results}
    reference = "Adaptive ILC" if "Adaptive ILC" in available else None
    board = summarize(results, reference=reference)
    manifest = dict(version=VERSION, settings=asdict(settings), complete=complete, reference=reference,
                    participants=[b["method"] for b in board],
                    prices_per_million=asdict(prices) if prices else None, independent_prompt=PROMPT,
                    guided_suffix=GUIDANCE, prompt_sha256=sha256(PROMPT.encode()).hexdigest())
    def csv_text(rows):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue()
    lines = ["# QPL-Bench · virtual experiments", "",
             f"{settings.split} · {len(results)} completed episodes · {settings.budget} shots per case · "
             + ("complete" if complete else "partial run, no final ranking"), "",
             "| Method | Cases | Optical RMSE | Detector RMSE | Final success | Mean shots | Failures |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for b in board:
        lines.append(f"| {b['method']} | {b['episodes']} | {b['mean_optical']:.3%} | {b['mean_measured']:.3%} "
                     f"| {b['success']:.1%} | {b['mean_shots']:.2f} | {b['failures']} |")
    lines += ["", "Scores use full-window power RMSE relative to full scale. Early stops hold the last drive "
              "until the final evaluation shot. Held shots are hidden and excluded from the action budget.",
              ("Paired differences in leaderboard.csv are means relative to Adaptive ILC. "
               "Bootstrap intervals resample seeds across profiles and are descriptive with small samples."
               if reference else "No Adaptive ILC comparison is included."),
              "Missing costs and diagnosis scores are unreported or inapplicable. All results are synthetic."]
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.writestr("report.md", "\n".join(lines)+"\n")
        z.writestr("leaderboard.csv", csv_text(board))
        z.writestr("by_scenario.csv", csv_text([
            dict(profile=p, **b) for p in settings.profiles
            for b in summarize(results, p, reference=reference)]))
        z.writestr("episodes.csv", csv_text([r["summary"] for r in results]))
        z.writestr("manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
        z.writestr("trials.jsonl", "".join(json.dumps(r, allow_nan=False)+"\n" for r in results))


def main():
    parser = argparse.ArgumentParser(description="Run the offline QPL-Bench suite.")
    parser.add_argument("report", type=Path)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--shots", type=int, default=12)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--stress", action="store_true", help="Include gain step and detector loss")
    parser.add_argument("--rule-agent", action="store_true")
    parser.add_argument("--guard", action="store_true", help="Add the same fault stop to Adaptive ILC")
    args = parser.parse_args()
    settings = Settings(seeds=args.seeds, budget=args.shots, split="Development" if args.development else "Evaluation",
                        profiles=SCENARIOS if args.stress else PROFILES,
                        methods=BASELINES + ((RULE,) if args.rule_agent else ()) + ((GUARD,) if args.guard else ()))
    results = [baseline(settings,p,s,m) for p,s in settings.cases() for m in settings.methods]
    export_report(args.report, settings, results)
    print(f"{len(results)} virtual episodes saved to {args.report}")


if __name__ == "__main__":
    main()
