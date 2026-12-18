from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from quantum_pulse_lab.calibration import fit_step, read_capture
from quantum_pulse_lab.dynamics import Experiment, SHAPES, evolve, optical_power, simulate


class QuantumDynamicsTests(unittest.TestCase):
    def test_detuned_square_matches_analytic_solution_at_all_edges(self):
        f, delta, dt = 104e3, -46e3, 5e-8
        frequency = np.hypot(f, delta)
        evo = evolve(np.full(800, f), 0, delta, dt)
        times = np.arange(801) * dt
        expected = (f / frequency * np.sin(np.pi * frequency * times)) ** 2
        np.testing.assert_allclose(evo.population, expected, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(evo.bloch, axis=1), 1, atol=1e-12)

    def test_axis_sign_and_phase(self):
        x = evolve([.25], 0, 0, 1)
        y = evolve([.25], np.pi / 2, 0, 1)
        np.testing.assert_allclose(x.bloch[-1], [0, -1, 0], atol=1e-14)
        np.testing.assert_allclose(y.bloch[-1], [1, 0, 0], atol=1e-14)
        self.assertAlmostEqual(x.fidelity(y), .5)
        # A positive detuning rotates about -z during a dark interval.
        free = evolve([.25, 0], 0, 0, 1)
        np.testing.assert_allclose(free.bloch[-1], x.bloch[-1], atol=1e-14)
        detuned = evolve([.25, 0], 0, .25, 1)
        u, v, w = detuned.bloch[1]
        np.testing.assert_allclose(detuned.bloch[-1], [v, -u, w], atol=1e-14)

    def test_sampled_area_and_optical_limit_for_all_shapes(self):
        for shape in SHAPES:
            for area in (0, .5, 1, 2):
                sim = simulate(Experiment(width_s=12.01e-6, shape=shape, area_pi=area,
                                          full_scale_hz=300e3, tau_s=0, exponent=1))
                self.assertAlmostEqual(sim.ideal.rabi_hz.sum() * sim.dt, area / 2)
                self.assertAlmostEqual(sim.ideal.population[-1], np.sin(area*np.pi/2)**2)
                self.assertAlmostEqual(sim.direct.fidelity(sim.ideal), 1)
                self.assertAlmostEqual(sim.corrected.fidelity(sim.ideal), 1)
                self.assertEqual(len(sim.edges_s), len(sim.corrected_v) + 1)

    def test_ramsey_phase_and_echo_refocusing(self):
        c = Experiment(sequence="Ramsey", width_s=1e-6, gap_s=100e-6, shape="Square",
                       full_scale_hz=600e3, hold_s=0, tau_s=0, exponent=1)
        for angle in (0, np.pi / 2, np.pi):
            sim = simulate(replace(c, final_phase_rad=angle))
            self.assertAlmostEqual(sim.ideal.population[-1], np.cos(angle / 2)**2)
        # 5 kHz for 100 us gives a pi phase slip between the two pulses.
        c = replace(c, detuning_hz=5000)
        self.assertLess(simulate(c).direct.population[-1], .001)
        for gap in (10e-6, 50e-6, 100e-6):
            echo = simulate(replace(c, sequence="Spin echo", gap_s=gap))
            self.assertAlmostEqual(echo.ideal.population[-1], 0)
            self.assertGreater(echo.direct.fidelity(echo.ideal), .999)

    def test_optical_step_and_no_hidden_peak_renormalization(self):
        t = (np.arange(25) + .5) * 1e-7
        np.testing.assert_allclose(optical_power(np.ones(25), 4e-7, 1e-7), 1-np.exp(-t/4e-7))
        clipped = simulate(Experiment(full_scale_hz=1e3, full_scale_v=2.3))
        self.assertTrue(clipped.saturated)
        self.assertEqual(clipped.corrected_v.max(), 2.3)
        self.assertLess(clipped.corrected.population[-1], .01)

    def test_default_case_improves_and_converges(self):
        sim = simulate()
        fine = simulate(replace(sim.config, rate_hz=60e6))
        self.assertGreater(sim.corrected.fidelity(sim.ideal), sim.direct.fidelity(sim.ideal))
        self.assertLess(abs(sim.corrected.population[-1] - fine.corrected.population[-1]), .0001)

    def test_invalid_configuration_and_sample_guard(self):
        for edits in (dict(width_s=1e-9), dict(rate_hz=np.nan), dict(exponent=0),
                      dict(tau_s=-1), dict(sequence="other"), dict(hold_s=10),
                      dict(full_scale_v=0), dict(shape="triangle")):
            with self.assertRaises(ValueError):
                simulate(Experiment(**edits))


class CalibrationTests(unittest.TestCase):
    def test_triggered_multichannel_file_and_negative_photodiode_gain(self):
        t = np.linspace(-2, 15, 1001) * 1e-6
        step = np.maximum(0, t - .35e-6)
        v = 2.5 + 1.3 * np.expm1(-step / 1.2e-6)
        v += np.random.default_rng(21).normal(0, .002, len(v))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.csv"
            np.savetxt(path, np.column_stack((t, t >= 0, v)), delimiter=",",
                       header="# mode=triggered\n# capture=1\ntime_s,CH1_V,CH3_V", comments="")
            times, columns = read_capture(path)
            result = fit_step(times, columns["CH3_V"])
            self.assertAlmostEqual(result.tau_s * 1e6, 1.2, delta=.01)
            self.assertAlmostEqual(result.onset_s * 1e6, .35, delta=.01)
            self.assertLess(result.relative_rms, .003)
            np.testing.assert_allclose(result.predict(t), v, atol=.01)

    def test_rejects_ambiguous_captures(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for text in ("# mode=live\ntime_s,CH1_V\n0,0", "time_s,CH1_V,CH1_V\n0,0,0",
                         "time_s,voltage_v\n0,nan", "t,v\n0,1", "time_s,CH2_V\n0,0,0"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_capture(path)
        t = np.linspace(-1, 6, 300)
        for v in (t, np.ones_like(t), t > 0, np.sin(t), np.clip(t, 0, 1)):
            with self.assertRaises(ValueError):
                fit_step(t, v)
