"""Virtual experiment regressions. All network and physical devices stay offline."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from quantum_pulse_lab.agent import Endpoint, apply_update, observe, validate_response
from quantum_pulse_lab.dynamics import Experiment
from quantum_pulse_lab.virtual_lab import Decision, POLICIES, PROFILES, VirtualLab, benchmark


class VirtualLabTests(unittest.TestCase):
    def test_reproducible_baseline_and_update_without_plant_access(self):
        a, b = VirtualLab(), VirtualLab()
        first = a.step()
        np.testing.assert_array_equal(first.measured, b.step().measured)
        packet = observe(a)
        for key in ("seed", "profile", "tau_s", "exponent", "measured", "config"):
            self.assertNotIn(key, json.dumps(packet))
        second = a.step()
        other = b.step("Open loop")
        self.assertLess(second.rmse, first.rmse)
        np.testing.assert_array_equal(first.drive, other.drive)
        self.assertFalse(np.array_equal(first.drive, second.drive))
        self.assertAlmostEqual(first.rmse, np.sqrt(np.mean((first.measured-a.target)**2)))

    def test_converges_or_stops_and_respects_limits(self):
        for profile in PROFILES:
            lab = VirtualLab(profile=profile)
            result = lab.run()
            self.assertLessEqual(len(lab.shots), lab.budget)
            self.assertEqual(result["best"]["power_rmse_fs"], min(s.rmse for s in lab.shots))
            for shot in lab.shots:
                self.assertTrue(np.all((shot.drive >= 0) & (shot.drive <= 1)))
                self.assertLessEqual(abs(np.diff(shot.drive)).max(), .15+1e-10)
                self.assertEqual(shot.drive[0], 0.)
                self.assertEqual(shot.drive[-1], 0.)
            if profile == "Nominal":
                self.assertLessEqual(lab.shots[-1].rmse, .005)
            if profile == "Saturation":
                self.assertEqual(result["status"], "Shot limit reached")
                self.assertGreater(lab.best.rmse, .05)
            with self.assertRaises(ValueError):
                lab.step()

    def test_invalid_settings_and_phase_only(self):
        for options in (dict(seed=-1), dict(budget=41), dict(budget=2.5),
                        dict(profile="hardware"), dict(tolerance=float("nan"))):
            with self.assertRaises(ValueError):
                VirtualLab(**options)
        for cfg in (Experiment(width_s=1e-6), Experiment(rate_hz=80e6), Experiment(area_pi=0)):
            with self.assertRaises(ValueError):
                VirtualLab(cfg)
        lab = VirtualLab(Experiment(sequence="Ramsey", final_phase_rad=.5))
        lab.step()
        with self.assertRaises(ValueError):
            lab.preview()

    def test_report_contains_all_shots_and_no_credentials(self):
        lab = VirtualLab(seed=37, budget=4, tolerance=0)
        lab.run()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"report.zip"
            lab.export(path)
            with ZipFile(path) as z:
                data = json.loads(z.read("run.json"))
                self.assertTrue(data["simulation_only"])
                self.assertEqual(len(data["history"]), 4)
                self.assertNotIn("key", data)
                samples = np.genfromtxt(io.BytesIO(z.read("traces.csv")), names=True, delimiter=",")
            self.assertEqual(len(samples), 4*len(lab.target))
            np.testing.assert_allclose(samples["drive_v"][samples["shot"]==lab.best.number],
                                       lab.preview().corrected_v)

    def test_matched_budget_and_seeds(self):
        rows = list(benchmark([1, 7], 4))
        self.assertEqual(len(rows), 2*len(POLICIES)*len(PROFILES))
        self.assertTrue(all(row["shots"] == 4 for row in rows))
        for i in range(0, len(rows), 3):
            self.assertEqual(len({r["first_rmse"] for r in rows[i:i+3]}), 1)


class AgentTests(unittest.TestCase):
    def test_response_rejection_and_stale_shot(self):
        valid = dict(action="update", reason="Advance the correction.", gain=.65,
                     advance_us=.45, smoothing_us=.12)
        for invalid in ({"gain": True}, {"gain": float("nan")}, {"gain": 2},
                        {"action": "upload"}, {"scpi": "command"}, {"advance_us": -1}):
            with self.assertRaises(ValueError):
                validate_response({**valid, **invalid}, False)
        action, _ = validate_response(valid, False)
        lab = VirtualLab()
        lab.step()
        apply_update(lab, 1, action)
        with self.assertRaises(ValueError):
            apply_update(lab, 1, action)
        self.assertEqual(len(lab.shots), 2)
        apply_update(lab, 2, None)
        self.assertEqual(lab.stop_reason, "Stopped by agent")

    def test_api_mock_and_endpoint_checks(self):
        for url in ("http://example.com", "file:///tmp/model", "https://key@host",
                    "https://example.org/?token=private"):
            with self.assertRaises(ValueError):
                Endpoint(url, "model", "test-secret")
        ep = Endpoint("https://example.org/v1", "model", "test-secret")
        self.assertNotIn("test-secret", repr(ep))
        result = {"sequence": "Ramsey", "shape": "Blackman", "width_us": 14., "area_pi": 1.,
                  "gap_us": 17., "detuning_khz": 3., "full_scale_khz": 125., "reason": "Test"}
        reply = {"choices": [{"message": {"content": json.dumps(result)}}],
                 "usage": {"prompt_tokens": 34, "completion_tokens": 75}}
        with patch("quantum_pulse_lab.agent.build_opener") as builder:
            api = builder.return_value.open
            api.return_value = io.BytesIO(json.dumps(reply).encode())
            cfg, _, usage = ep.request("Try Ramsey")
            self.assertEqual(cfg.sequence, "Ramsey")
            self.assertAlmostEqual(cfg.width_s, 14e-6)
            self.assertEqual(usage["completion_tokens"], 75)
            req = api.call_args.args[0]
            self.assertEqual(req.full_url, "https://example.org/v1/chat/completions")
            self.assertNotIn(b"test-secret", req.data)
            self.assertEqual(req.get_header("Authorization"), "Bearer test-secret")
            api.return_value = io.BytesIO(b'{"choices":[]}')
            with self.assertRaises(ValueError):
                ep.request("Test")
