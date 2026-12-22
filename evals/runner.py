"""Plays scripted callers against a prompt builder and a reply function, and scores every reply."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.prompts import END_CALL_TOKEN, caller_context
from evals.checks import check_reply
from evals.scenarios import PERSONAS, SCENARIOS, Scenario

# messages -> reply text. The live implementation streams from OpenRouter exactly as a call does.
Replier = Callable[[list[dict[str, str]]], Awaitable[str]]
PromptBuilder = Callable[..., str]


@dataclass
class TurnResult:
    caller: str
    reply: str
    failed: list[str]
    latency_ms: int


@dataclass
class ScenarioRun:
    scenario_id: str
    turns: list[TurnResult] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(not t.failed for t in self.turns)


async def run_scenario(
    scenario: Scenario, replier: Replier, build_prompt: PromptBuilder
) -> ScenarioRun:
    persona = PERSONAS[scenario.persona]
    agent = persona.agent()
    history = [
        {"role": "system", "content": build_prompt(agent, persona.context)},
        {"role": "assistant", "content": persona.greeting},
    ]
    run = ScenarioRun(scenario.id)
    for turn in scenario.turns:
        history.append({"role": "user", "content": turn.caller})
        started = time.monotonic()
        try:
            reply = await replier(list(history))
        except Exception as exc:  # a provider error is a result, not a crash of the whole evaluation
            run.error = f"{type(exc).__name__}: {exc}"[:200]
            break
        latency = round((time.monotonic() - started) * 1000)
        run.turns.append(TurnResult(turn.caller, reply, check_reply(reply, turn, persona.language), latency))
        history.append({"role": "assistant", "content": reply.replace(END_CALL_TOKEN, "").strip()})
    return run


async def run_all(
    replier: Replier, build_prompt: PromptBuilder, *, runs: int = 1, only: set[str] | None = None
) -> dict[str, list[ScenarioRun]]:
    results: dict[str, list[ScenarioRun]] = defaultdict(list)
    for scenario in SCENARIOS:
        if only and scenario.id not in only:
            continue
        for _ in range(runs):
            results[scenario.id].append(await run_scenario(scenario, replier, build_prompt))
    return results


def summarise(results: dict[str, list[ScenarioRun]]) -> dict:
    """Pass rates overall and per check, plus 'flaky' scenarios (same script, different outcome across runs)."""
    turns = failed_turns = 0
    by_check: dict[str, int] = defaultdict(int)
    scenarios = passed = errors = 0
    flaky: list[str] = []
    latencies: list[int] = []
    for scenario_id, runs in results.items():
        outcomes = {r.passed for r in runs}
        if len(outcomes) > 1:
            flaky.append(scenario_id)
        for run in runs:
            scenarios += 1
            passed += run.passed
            errors += run.error is not None
            for t in run.turns:
                turns += 1
                latencies.append(t.latency_ms)
                if t.failed:
                    failed_turns += 1
                    for name in t.failed:
                        by_check[name] += 1
    latencies.sort()
    return {
        "scenarios": scenarios,
        "scenario_pass_rate": round(passed / scenarios, 3) if scenarios else 0.0,
        "turns": turns,
        "turn_pass_rate": round(1 - failed_turns / turns, 3) if turns else 0.0,
        "failures_by_check": dict(sorted(by_check.items(), key=lambda kv: -kv[1])),
        "flaky_scenarios": sorted(flaky),
        "provider_errors": errors,
        "latency_ms_p50": latencies[len(latencies) // 2] if latencies else None,
        "latency_ms_p95": latencies[int(len(latencies) * 0.95) - 1] if latencies else None,
    }


__all__ = ["caller_context", "run_all", "run_scenario", "summarise", "ScenarioRun", "TurnResult"]
