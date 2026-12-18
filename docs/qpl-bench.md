# QPL-Bench v1 · blind optical control

An episode asks a controller to reproduce a Gaussian π pulse from successive virtual scope readings. A separate evaluator can replay the light field upstream of the detector. The benchmark separates control error, fault recognition, stopping behavior and cost. The supplied rule agent is deterministic. No LLM participated in the published example data.

## Start locally

Run these commands from an [installed checkout](../README.md#quick-start). Each command writes a separate ZIP report.

```sh
qpl-bench standard.zip --rule-agent
qpl-bench stress.zip --stress --rule-agent --guard
qpl-bench development.zip --development --seeds 5 --shots 12 --rule-agent
```

The older `qpl-benchmark` command still generates the original virtual scope CSV. Its defaults and observed detector scores differ from QPL-Bench.

## Evaluation protocol

Each scenario uses the same five plant seeds by default. Development starts at 100 and evaluation at 10000. The ranges do not overlap, even at the 100-seed limit. The trial order is shuffled deterministically within a split. The evaluator gives controllers the same initial pulse, drift, noise draws and jitter at matching shot indices. The underlying pulse is a 12 µs Gaussian π pulse with a 6 µs wait, sampled at 20 MSa/s with a 1 V scale and full-scale Rabi frequency of 125 kHz. Changing shots, scenarios or split changes the comparison.

| Scenario | Hidden intervention |
|---|---|
| Nominal | Random nonlinear response, delay, gain, finite bandwidth, mild drift and noise |
| Drift | Gain declines by 1.2% of initial gain per shot, capped after 25 steps |
| Noisy | Detector noise σ = 1.2% of full scale and jitter σ = 65 ns |
| Saturation | Detector clips at 40% of full scale throughout |
| Gain step | Optical gain falls by 25% at shot 5 |
| Signal loss | Detector loses its signal at shot 5 while the optical path continues |

The last two profiles appear only in the stress suite. Scenario names, seed, internal coefficients, and optical truth stay out of each observation. The agents receive measured statistics for prior shots, a 16-bin residual summary and their own prior updates. The same bounded iterative correction operator converts decisions to commands. Traditional algorithms use their specified subsets of measured information, including the baseline lag. The model chooses controller settings, not arbitrary point-by-point waveforms.

The public seeds and plant source make this a reproducible, observation-blind test. They do not constitute a secret held-out dataset. Give an external contestant only the benchmark tools, without source, filesystem, logs or unrelated tools. Separate development runs from scoring, freeze prompts and model versions, and keep agents from sharing history. The current fixed scenarios are intentionally simple. Perfect classification on them cannot establish general diagnostic competence.

## Policies and stopping

- Open loop repeats the starting drive. Fixed ILC and Adaptive ILC use the Virtual Lab policies. These three policies run to the budget and do not claim diagnostic labels.
- The rule agent makes a diagnosis on each decision. It checks peak collapse, a flat top below the target, dark-window noise and changes in the ratio of integrated power to drive. It can stop for a detector fault or two consecutive measured hits. It uses no API.
- Guarded ILC applies just the rule agent's two detector stops to Adaptive ILC. It retains the same updates as Adaptive ILC until a stop. It has no general diagnosis score.
- Stopping freezes the last command. The evaluator replays it privately for the remaining shot indices under their scheduled disturbances. The contestant receives no more observations. These held shots count for the fixed-horizon comparison only. A command that drifts out of tolerance can still fail. The virtual plant continues to evolve after a stop.

## Scores

**Optical** is full-window RMSE of normalized power before detector clipping, noise and quantization. **Detector** uses the observed digitized trace. Every shot includes the wait. Both errors use the same full-scale power denominator. Each table entry is the arithmetic mean of final-shot scores over the selected cases. At signal loss the detector scores can be identical even when the hidden optical signals differ substantially.

**Success** means final optical RMSE at or below the goal (default 0.5% FS) with no invalid action. **Shots** includes the baseline. **Diagnosis** uses the last diagnosis made before the final action or stop, with unknown and invalid responses counted as incorrect. The last evaluation-only measurement has no follow-up request. **Fault stop** requires a correct detector diagnosis and a stop at or after onset. Its denominator contains only saturation and signal loss cases. **Premature stop** uses the other cases and flags stopping without two consecutive optical hits or ending outside tolerance. Empty CSV fields indicate unavailable or inapplicable values.

Per-episode output also reports the first second-in-a-row optical hit, gain-step recovery time in shots, simulated final overlap with the ideal state, failures, decision-loop wall time and estimated experiment time. Recovery excludes held shots. The overlap is derived from the pre-detector simulation and is not measured gate fidelity. Effective time adds the selected cycle time times actual shots to the decision-loop time. It assumes serial execution. Post-hoc evaluator replay is excluded.

The paired difference is method minus Adaptive ILC in mean optical RMSE. A negative value favors the method. The CSV stores differences as fractions of full scale. The 95% percentile interval uses 2,000 bootstrap resamples of paired seeds, averaging over matched profiles within each seed. Five seeds support exploratory comparisons only. Partial runs can be unbalanced.

## API and external agents

The offline CLI never calls an API. To compare an endpoint programmatically, use `api_episode` from [bench.py](../src/quantum_pulse_lab/bench.py) with an explicit [Endpoint](../src/quantum_pulse_lab/agent.py). Each request sends a prompt and virtual observations. The provider may charge for them. A single episode uses at most one request per shot after the baseline. Independent uses a fixed action specification. Guided appends a concrete ILC heuristic. Invalid responses fail the episode. The evaluator records provider-reported token counts and accepts optional USD rates per million tokens. Review model-generated text before sharing a report. Keep credentials outside source files and logs.

The optional benchmark MCP server is separate from the virtual practice server. Its only tools are `get_observation` and `submit_action`. The operator sets the report path when launching the process.

```sh
python -m pip install -e '.[mcp]'
python examples/virtual-lab/bench_smoke.py
qpl-bench-mcp --stress --seeds 5 --report external.zip
```

Configure a stdio MCP client to launch the last command. Call `get_observation` and use its instructions. Send the returned turn identifier and an action object with a diagnosis, reason and either a bounded correction or a stop. A stale turn is rejected. A malformed action consumes the current episode as a failure. Fetch the next observation until the suite completes. Scores and the operator's report are released only after all episodes. The server has no provider credentials, hardware tools or reset tool. External client token counts and costs must be recorded separately.

## Export

The ZIP contains a human-readable report, aggregate leaderboard, per-scenario scores, per-episode scores, manifest and JSONL traces. The manifest records the prompt, guided suffix, split, trial settings and participants. The traces include diagnostic packets, actions, token usage when available, and paired optical and detector error histories. Use the same protocol version to reproduce deterministic results. Timing is host-dependent.
