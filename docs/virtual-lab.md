# Virtual optical path and feedback

The default target is a resonant Gaussian π pulse over 12 µs with a 6 µs readout wait, 20 MSa/s, a 1 V voltage scale and a 125 kHz full-scale Rabi frequency. The target power fraction is (f / fmax)², where f is the desired Rabi frequency. The first drive assumes linear voltage-to-power conversion. Each new run starts at zero optical power, and the virtual RF and optical filters reset between shots.

## What changes between shots

A seeded virtual instrument models 14-bit command quantization, a first-order RF filter, nonlinear power conversion, finite optical bandwidth, delay, jitter, gain drift and a noisy 12-bit detector. The four standard profiles are Nominal, Drift, Noisy and Saturation. [QPL-Bench](qpl-bench.md) adds two stress scenarios. These are illustrative response families, with no claim of reproducing a particular instrument. Hidden coefficients are withheld from controller observations. Anyone with the source and seed can reproduce the plant.

The error is target power minus the measured power fraction. Iterative learning control (ILC) smooths this residual with a triangular kernel, advances it and adds a scaled correction to the previous voltage command. The correction is bounded to ±0.15 of voltage full scale before projection. The virtual constraints are 0–1 of full scale, zero first and last commands and a slew limit of three full scales per µs. They are simulation parameters, not device limits.

- **Open loop** repeats the baseline voltage.
- **Fixed ILC** uses gain 0.55, advance 0.4 µs and smoothing 0.1 µs.
- **Adaptive ILC** uses 75% of the baseline centroid lag, limited to 0–2 µs. It reduces gain and increases smoothing when the latest error exceeds the best observed error by more than 8%.

RMSE is the root mean square of power residuals over the whole sampled sequence, including gaps and wait. Divide by detector full scale, never by a separate peak for each shot. The centroid uses weights above a 2% peak floor. The estimated overlap applies a square-root conversion to noisy virtual power with the configured phase and atomic parameters. It describes one initial state. It cannot establish measured gate fidelity. Noise in dark intervals can bias this estimate. The objective is power RMSE.

The ZIP report stores settings, decisions, available token counts, per-shot scores, and voltage and scope traces. Times identify the start of each dwell. Photodiode estimates use midpoint samples. The best observed shot may have benefited from noise. An independent validation run is needed before any performance claim.

## Matched baseline experiment

The included [results](../examples/virtual-lab/benchmark.csv) use the default pulse, seeds 0–9, four profiles and 12 shots per policy with early stopping disabled. The table gives median final-shot power RMSE as a percentage of full scale across ten seeds. Each policy gets matching jitter and noise for each seed and shot index.

| Profile | Open loop | Fixed ILC | Adaptive ILC |
|---|---:|---:|---:|
| Nominal | 12.006% | 0.352% | 0.239% |
| Drift | 13.193% | 0.663% | 0.751% |
| Noisy | 12.054% | 1.254% | 1.145% |
| Saturation | 12.089% | 6.709% | 6.637% |

These are numerical baselines only. There are no live provider results. The drift case favors the fixed update. The detector ceiling in the saturation case limits what any control algorithm can observe. Elapsed times depend on the host.

## Use an external agent

Install the optional SDK, then test with an actual MCP client over stdio.

```sh
python -m pip install -e '.[mcp]'
python examples/virtual-lab/mcp_smoke.py
```

Configure an MCP client to launch the absolute path to the installed `qpl-mcp` executable with no arguments. Each process owns one independent virtual session. It cannot operate an instrument. The server does not use a model key. The external client controls what it sends to its own model provider.

1. Call `design_pulse` to reset the target. Check `get_current_sequence` and `simulate_sequence`.
2. Call `run_virtual_experiment` for a baseline. Request `analyze_waveform_error` or page through `get_oscilloscope_trace`.
3. Call `optimize_waveform` with the latest shot number as `expected_shot`, gain from 0 to 0.95, advance in 0–3 µs and smoothing in 0–1 µs. Each accepted call consumes one shot. Reusing a stale number fails.
4. Check `compare_iterations` and `generate_report`. No tool writes a file. A new design or process starts a fresh budget.

The optional [API client](../src/quantum_pulse_lab/agent.py) also accepts an explicit provider endpoint and model. A design request returns a proposed experiment. Feedback requests should use `observe(lab)` and `apply_update` with a finite call limit. Only validated numbers or a stop decision can change this virtual loop. No arbitrary code or SCPI execution is available.
