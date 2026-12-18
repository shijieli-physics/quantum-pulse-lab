"""Separate, observation-only QPL-Bench server for external agent evaluation."""
import argparse
from pathlib import Path
from secrets import token_hex

from mcp.server.fastmcp import FastMCP

from .bench import PROMPT, SCENARIOS, Settings, Trial, export_report, summarize


def build_server(settings, output=None):
    server = FastMCP("QPL-Bench")
    cases = settings.cases()
    results = []
    trial = None
    current_id = None

    @server.tool()
    def get_observation() -> dict:
        """Start or resume the current blind task. Follow instructions and use the returned turn ID."""
        nonlocal trial, current_id
        if len(results) == len(cases):
            return {"complete": True, "summary": summarize(results, reference=None)}
        if trial is None:
            trial = Trial(settings, *cases[len(results)], "External agent")
            current_id = token_hex(12)
        return {"complete": False, "turn": current_id, "instructions": PROMPT, "observation": trial.observation()}

    @server.tool()
    def submit_action(turn: str, action: dict) -> dict:
        """Submit one update or stop for this turn. A malformed decision ends the episode."""
        nonlocal trial, current_id
        if trial is None or turn != current_id:
            raise ValueError("Unknown or expired turn. Call get_observation.")
        try:
            trial.submit(action)
        except ValueError:
            trial.failure = "Invalid action"
            trial.done = True
        if trial.done:
            results.append(trial.score())
            trial = None
            if output and len(results) == len(cases):
                export_report(output, settings, results)
        current_id = token_hex(12)
        return {"episode_finished": trial is None, "complete": len(results) == len(cases)}

    return server


def main():
    parser = argparse.ArgumentParser(description="Isolated QPL-Bench stdio server for external agents.")
    parser.add_argument("--report", type=Path, help="Evaluator-selected ZIP destination, never agent-controlled.")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error("Choose a new report path.")
    settings = Settings(seeds=args.seeds, split="Development" if args.development else "Evaluation",
                        **({"profiles": SCENARIOS} if args.stress else {}))
    build_server(settings, args.report).run(transport="stdio")


if __name__ == "__main__":
    main()
