# Contributing to Quantum Pulse Lab

For a behavior change, open an issue with the experimental question, a minimal example and the expected output. Small documentation and test fixes can go directly to a pull request.

## Local checks

Use Python 3.11 or newer and an isolated environment. Run these commands from the repository root.

```sh
python -m pip install -e ".[mcp,plot]"
python -m unittest discover -s tests -v
python examples/feedback.py --plot feedback.png
qpl-bench stress.zip --stress --rule-agent --guard
python examples/virtual-lab/mcp_smoke.py
python examples/virtual-lab/bench_smoke.py
```

The CI matrix covers Linux, macOS and Windows with Python 3.11 and 3.13. The core tests use NumPy. The two stdio checks use the optional MCP SDK. Keep the test suite offline and independent of any physical device or paid model account.

## Scientific changes

- Define the units, time origin, reference state and normalization. Include a limiting case with an analytic answer or a numerical convergence check.
- For a controller, describe the observations it receives, the allowed actions and the stopping rule. Include an imperfect-sensor case.
- Keep the optical truth, hidden coefficients and scenario identity outside the agent observation. Test both the controlled quantity and the detector reading.
- Develop against the development split. Document any changes to the evaluation population, scoring or prompt. Give incompatible protocols a new version.
- When reporting a comparison, name the baseline, scenario, seeds, shot budget and aggregation method. Separate simulated quantities from measurements.

## Pull requests

Keep changes focused. Explain the motivation, tests run and any numerical results that changed. Use synthetic fixtures that can be redistributed. Omit credentials, personal paths, device addresses, private lab records and unpublished data. Disclose relevant automated assistance and identify the checks you performed. Contributions must be yours to share under the [MIT License](LICENSE).
