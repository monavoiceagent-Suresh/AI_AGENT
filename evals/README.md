# Conversation evaluation set

Scripted callers that play a whole phone call against the engine's real system prompt and LLM client, then check
every reply with plain rules (no LLM judge, so results are repeatable and comparable).

```
python -m evals.run --model google/gemini-2.5-flash-lite --runs 3 --out evals/results/flash-lite.json
python -m evals.run --model google/gemini-2.5-flash-lite --prompt legacy --runs 3   # the pre-restructure prompt
```

It makes real, billed OpenRouter requests (about one per caller turn per run; the default set is 39 scenarios, 74 turns).
It needs a valid `OPENROUTER_API_KEY` and the engine's usual settings. It honours `OPENROUTER_TEMPERATURE`,
`OPENROUTER_SEED` and `OPENROUTER_PROVIDER_ROUTING`, so a candidate configuration is tested exactly as it would run.

## What is checked on every reply

| Check | Fails when |
|---|---|
| `short` | more than two sentences or 45 words (unless the turn is a read-back) |
| `one_question` | more than one question |
| `spoken_format` | lists, markdown, emoji, or digits instead of spoken numbers |
| `language` | not in the persona's language/script |
| `premature_end` / `ends_call` | the call ends before, or does not end at, a goodbye |
| `expected_content` / `forbidden_content` | a scenario's own must/must-not words (answer first, no invented facts, no promised prices) |

`--runs N` repeats each scenario; a scenario that passes some runs and fails others is reported as **flaky**, which
is the "random behaviour" measured directly.

## Using it to choose a model or prompt

Run the same set for each candidate and compare `scenario_pass_rate`, `turn_pass_rate`, `flaky_scenarios`,
`failures_by_check` and latency. Change a model, prompt or setting only if it does not lower the pass rate.

## Adding a scenario

Add it to `scenarios.py` whenever a real call goes wrong, using the caller's actual words, so it cannot regress.
The checks are unit-tested in `tests/test_evals.py`; they are not a substitute for listening to real calls.
