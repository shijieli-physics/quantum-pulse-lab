"""Headless checks for QPL-Bench. No provider or instrument I/O."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from zipfile import ZipFile


from quantum_pulse_lab.bench import (
    BASELINES, GUARD, GUIDANCE, PROMPT, RULE, SCENARIOS, Prices, Settings,
    Trial, api_episode, baseline, decision_from, export_report, rule_agent, summarize,
)


class BenchTests(unittest.TestCase):
    def test_matched_budget_and_disjoint_splits(self):
        cfg = Settings()
        self.assertEqual(cfg.max_calls, 220)
        self.assertEqual(len(cfg.cases()), 20)
        self.assertTrue(set(cfg.cases()).isdisjoint(Settings(split="Development").cases()))
        self.assertEqual(Settings(profiles=SCENARIOS).max_calls, 330)
        for options in (dict(budget=5),dict(methods=()),dict(methods=("Fake",)),dict(seeds=0)):
            with self.assertRaises(ValueError):
                Settings(**options)
        for p in SCENARIOS:
            rows = [baseline(cfg,p,10000,m) for m in BASELINES]
            self.assertEqual(len({r["curves"][0]["measured"] for r in rows}), 1)
            self.assertEqual(len({r["curves"][0]["optical"] for r in rows}), 1)
            self.assertTrue(all(r["summary"]["shots"] == 12 for r in rows))
            for result in rows:
                self.assertEqual([c["measured"] for c in result["curves"]],
                                 [d["rmse_fs"] for d in result["observations"]])

    def test_detector_failure_does_not_switch_off_the_laser(self):
        cfg = Settings()
        a = baseline(cfg, "Nominal", 114, "Open loop")
        b = baseline(cfg, "Signal loss", 114, "Open loop")
        self.assertEqual([s["optical"] for s in a["curves"]],[s["optical"] for s in b["curves"]])
        self.assertEqual(a["curves"][:4],b["curves"][:4])
        self.assertGreater(b["summary"]["measured"], b["summary"]["optical"])
        c = baseline(cfg, "Saturation", 114, "Open loop")
        self.assertEqual(a["summary"]["optical"], c["summary"]["optical"])
        self.assertNotEqual(a["summary"]["measured"], c["summary"]["measured"])

    def test_blind_packet_and_stop_hold(self):
        trial = Trial(Settings(), "Drift", 137, "External agent")
        packet = trial.observation()
        self.assertNotIn("Drift",json.dumps(packet))
        for key in ("profile", "seed", "optical", "plant", "overlap", "split", "method"):
            self.assertNotIn(key, json.dumps(packet))
        packet["history"][0]["previous_update"]["gain"] = 42
        self.assertEqual(trial.observation()["history"][0]["previous_update"]["gain"],0.)
        with self.assertRaises(ValueError):
            trial.score()
        trial.submit(dict(action="stop", diagnosis="Unknown", reason="Stop"))
        result = trial.score()
        self.assertTrue(result["summary"]["premature_stop"])
        self.assertEqual(result["summary"]["shots"],1)
        self.assertTrue(all(c["held"] for c in result["curves"][1:]))
        self.assertNotEqual(result["curves"][0]["optical"],result["curves"][-1]["optical"])
        self.assertIsNone(result["summary"]["cost_usd"])
        with self.assertRaises(ValueError):
            trial.submit(rule_agent(packet))

    def test_guard_identifies_effect_of_stop_alone(self):
        cfg = Settings(methods=BASELINES+(RULE,GUARD))
        guard = baseline(cfg, "Signal loss", 10000, GUARD)
        plain = baseline(cfg, "Signal loss", 10000, "Adaptive ILC")
        self.assertEqual(guard["curves"][:5],plain["curves"][:5])
        self.assertEqual(guard["summary"]["shots"],5)
        self.assertTrue(guard["summary"]["fault_stop"])
        self.assertLess(guard["summary"]["optical"],plain["summary"]["optical"])
        self.assertIsNone(plain["summary"]["diagnosis_correct"])
        self.assertIsNone(guard["summary"]["diagnosis_correct"])
        self.assertEqual(guard["summary"]["measured"],plain["summary"]["measured"])

    def test_api_prompt_ablation_usage_cost_and_failure(self):
        ep = Mock(model="fixture")
        action = dict(action="update",diagnosis="Unknown",reason="Try",gain=.5,advance_us=.5,smoothing_us=.1)
        usage = dict(prompt_tokens=100, cached_tokens=60, completion_tokens=10)
        ep.complete.return_value = action, usage
        cfg = Settings(budget=6)
        row = api_episode(cfg,"Nominal",102,ep,prices=Prices(2,1,8))
        self.assertEqual(ep.complete.call_count,5)
        self.assertEqual(ep.complete.call_args.args[0],PROMPT)
        self.assertNotIn(GUIDANCE,PROMPT)
        self.assertNotIn("0.7",PROMPT)
        self.assertAlmostEqual(row["summary"]["cost_usd"],5*(40*2+60+80)/1e6)
        self.assertEqual(row["summary"]["cached_tokens"],300)
        self.assertIsNone(Prices(2,1,8).estimate(dict(prompt_tokens=100,completion_tokens=10)))
        ep.complete.return_value = {"action": "write"}, {}
        failed = api_episode(cfg,"Nominal",102,ep,guided=True)
        self.assertIn(GUIDANCE,ep.complete.call_args.args[0])
        self.assertTrue(failed["summary"]["failure"])
        self.assertFalse(failed["summary"]["optical_success"])
        self.assertIsNone(failed["summary"]["prompt_tokens"])
        ep.reset_mock()
        self.assertIsNone(api_episode(cfg,"Nominal",102,ep,cancelled=lambda:True))
        ep.complete.assert_not_called()
        for bad in ({"gain":float("nan")},{"gain":True},{"action":"upload"},{"diagnosis":"other"}):
            with self.assertRaises(ValueError):
                decision_from({**action,**bad})

    def test_bootstrap_counts_seed_clusters_and_export(self):
        cfg = Settings(seeds=3,profiles=("Nominal","Noisy"))
        rows = [baseline(cfg,p,s,m) for p,s in cfg.cases() for m in cfg.methods]
        board = summarize(rows)
        self.assertEqual(len(board),3)
        for item in board:
            self.assertEqual(item["paired_seeds"],3)
            self.assertEqual(item["episodes"],6)
            self.assertLessEqual(item["ci_low"],item["ci_high"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"batch.zip"
            export_report(path,cfg,rows)
            with ZipFile(path) as z:
                self.assertEqual(len(z.read("trials.jsonl").splitlines()),18)
                self.assertTrue(json.loads(z.read("manifest.json"))["complete"])
                self.assertEqual(len(list(csv.DictReader(io.StringIO(z.read("by_scenario.csv").decode())))),6)
                self.assertNotIn("api_key",z.read("trials.jsonl").decode())
