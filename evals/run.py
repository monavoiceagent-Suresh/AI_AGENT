"""Live evaluation against OpenRouter, using the engine's own LLM client, settings and prompt.

    python -m evals.run --model google/gemini-2.5-flash-lite --runs 3 --out evals/results/flash-lite.json
    python -m evals.run --model openai/gpt-4o-mini --prompt legacy      # the pre-restructure prompt

Needs OPENROUTER_API_KEY (and the engine's other required settings) in the environment or .env. It makes real,
billed requests: about one per caller turn, per run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

from app import prompts
from app.config import get_settings
from app.main import _llm_client
from evals.legacy_prompt import legacy_system_prompt
from evals.runner import run_all, summarise


def _prompt_builder(name: str):
    return legacy_system_prompt if name == "legacy" else prompts.system_prompt


def _write(out: Path, payload: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


async def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="OpenRouter model id to evaluate")
    ap.add_argument("--runs", type=int, default=1, help="repeat each scenario N times (measures consistency)")
    ap.add_argument("--prompt", choices=["current", "legacy"], default="current")
    ap.add_argument("--only", help="comma-separated scenario ids")
    ap.add_argument("--out", help="write the full transcript + summary as JSON")
    args = ap.parse_args(argv)

    settings = get_settings()
    async with httpx.AsyncClient() as http:
        llm = _llm_client(http, settings, "openrouter", primary=True)

        async def replier(messages: list[dict[str, str]]) -> str:
            text = ""
            async for item in llm.stream(messages, args.model, timeout_s=30, max_retries=1):
                if isinstance(item, str):
                    text += item
            return text

        only = set(args.only.split(",")) if args.only else None
        results = await run_all(replier, _prompt_builder(args.prompt), runs=args.runs, only=only)

    summary = summarise(results)
    print(json.dumps({"model": args.model, "prompt": args.prompt, "runs": args.runs, **summary}, indent=2))
    for scenario_id, runs in results.items():
        for i, run in enumerate(runs):
            for t in run.turns:
                if t.failed:
                    print(f"FAIL {scenario_id}#{i} {t.failed} caller={t.caller[:50]!r} reply={t.reply[:120]!r}")
            if run.error:
                print(f"ERROR {scenario_id}#{i} {run.error}")
    if args.out:
        payload = {
            "model": args.model, "prompt": args.prompt, "runs": args.runs, "summary": summary,
            "results": {
                sid: [
                    {"passed": r.passed, "error": r.error,
                     "turns": [{"caller": t.caller, "reply": t.reply, "failed": t.failed, "ms": t.latency_ms}
                               for t in r.turns]}
                    for r in runs
                ]
                for sid, runs in results.items()
            },
        }
        await asyncio.to_thread(_write, Path(args.out), payload)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
