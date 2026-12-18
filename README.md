# Quantum Pulse Lab

[![CI](https://github.com/shijieli-physics/quantum-pulse-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shijieli-physics/quantum-pulse-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-306998)](https://www.python.org/)
[![License MIT](https://img.shields.io/badge/license-MIT-147765)](LICENSE)

**What happens when a feedback controller loses its detector signal while the laser is still on?** Quantum Pulse Lab lets you run that experiment in Python. Shape an optical pulse, read a virtual photodiode and adjust the next shot. QPL-Bench scores the controller against both the detector reading and the optical power hidden behind it.

The core runs locally with Python and NumPy. No hardware, credentials or network access are needed to run the examples after installation. This alpha includes a Python library, command-line tools and two optional MCP servers. It contains no instrument drivers or desktop application.

![A virtual Gaussian pi pulse with target, first shot and eighth shot, alongside a chart of full-scale tracking error over eight shots](docs/images/feedback.png)

In this [reproducible run](examples/feedback.py), adaptive iterative learning control (ILC) reduces power RMSE from **12.67% to 0.37% of full scale** over eight virtual shots. The target is a 12 µs Gaussian π pulse with a 6 µs wait. The error includes that wait. All results shown here are simulated.

## Quick start

Use Python 3.11 or newer. From a terminal, clone the repository and create an isolated environment.

```sh
git clone https://github.com/shijieli-physics/quantum-pulse-lab.git
cd quantum-pulse-lab
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the example.

```sh
python -m pip install -e .
python examples/feedback.py --report feedback.zip
```

The script prints one row per shot. Open `feedback.zip` for a short report, a JSON history of decisions and a CSV containing every waveform sample. To reproduce the figure above, install the optional plotting dependency.

```sh
python -m pip install -e ".[plot]"
python examples/feedback.py --plot feedback.png
```

## Design a sequence

Compare a resonant target with a detuned, filtered drive. Frequencies use Hz, times use seconds and phases use radians.

```python
from quantum_pulse_lab.dynamics import Experiment, simulate

pulse = Experiment(sequence="Ramsey", gap_s=18e-6, detuning_hz=35e3,
                   t1_s=600e-6, t2_s=120e-6)
run = simulate(pulse)

print(f"Direct overlap:    {run.direct.fidelity(run.ideal):.3%}")
print(f"Corrected overlap: {run.corrected.fidelity(run.ideal):.3%}")
```

The solver supports Rabi, Ramsey and spin echo with Gaussian, Blackman and square envelopes. It propagates a two-level system from the ground state. The overlap describes this particular input state. A photodiode cannot establish gate fidelity.

## Follow the feedback loop

```mermaid
flowchart LR
    T[Target power] --> C[Controller]
    C --> V[Voltage waveform]
    V --> P[Virtual RF and optical response]
    P --> D[Photodiode and digitizer]
    D -->|Next shot| C
    P -. Hidden optical power .-> S[Evaluator]
    D -. Detector reading .-> S
    T -. Reference .-> S
```

The virtual instrument combines nonlinear power conversion, finite response time, delay, jitter and detector noise. A controller can use the measured residual to update the next waveform. Read the [virtual lab guide](docs/virtual-lab.md) for assumptions and baseline data.

## Benchmark a controller or agent

```sh
qpl-bench stress.zip --stress --rule-agent --guard
```

This runs 150 episodes across six scenarios, five seeds and five policies. Open `by_scenario.csv` inside the report and look at **Signal loss**. At shot 5 the detector loses its signal. The simulated light remains on.

| Controller | Optical RMSE | Detector RMSE | Mean shots used |
| --- | ---: | ---: | ---: |
| Adaptive ILC | 22.01% | 23.85% | 12 |
| Guarded ILC | 0.85% | 23.85% | 5 |

Both controllers see the same failed detector. The guard stops updates and holds the last command. The evaluator replays both drives through shot 12. The table reports mean final-shot RMSE across five paired seeds, relative to full scale. Neither controller reached the 0.5% optical goal in this scenario. The example uses deterministic policies and no language model.

See the [QPL-Bench protocol](docs/qpl-bench.md) for scoring, stopping rules, timing, uncertainty and limitations. The seeds are public. A blind evaluation requires isolating the contestant from the evaluator's source and files.

## Connect an external agent

Install the optional [Model Context Protocol](https://modelcontextprotocol.io/) dependencies and run two local client checks.

```sh
python -m pip install -e ".[mcp]"
python examples/virtual-lab/mcp_smoke.py
python examples/virtual-lab/bench_smoke.py
```

| Command | Purpose |
| --- | --- |
| `qpl-mcp` | Practice with nine tools for virtual design, acquisition, analysis and correction. |
| `qpl-bench-mcp` | Evaluate an agent using only observations and bounded actions. The scorer releases results after the suite. |
| `qpl-bench` | Compare offline policies and export a ZIP report. |
| `qpl-benchmark` | Reproduce the original three-controller detector comparison as CSV. |

The MCP servers communicate over standard input and output. Neither server needs an API key. If you connect a hosted model through a client, review what that client sends to its provider.

## Development and citation

Run `python -m unittest discover -s tests -v` to check the core. See [Contributing](CONTRIBUTING.md) for the test matrix and guidance on new tasks.

If you use this project in research, cite the [software](CITATION.cff) and record the version, seed set, controller, shot budget and scoring convention. Released under the [MIT License](LICENSE).
