"""The system prompt as it was before the 2026-12 restructure (persona first, platform rules appended last).
Kept only so `python -m evals.run --prompt legacy` can reproduce the before/after comparison."""

from __future__ import annotations

from datetime import datetime

from app.models import Agent
from app.prompts import (
    END_CALL_TOKEN,
    IST,
    LANGUAGE_RULES,
    PLACEHOLDER,
    WORKFLOW_GOALS,
)


def legacy_system_prompt(agent: Agent, context: str, now: datetime | None = None) -> str:
    knowledge = agent.knowledge.strip()
    values = {
        "KNOWLEDGE": knowledge or "(no knowledge provided)",
        "CALLER_CONTEXT": context,
        "CURRENT_DATETIME": (now or datetime.now(IST)).astimezone(IST).strftime("%A, %d %B %Y, %I:%M %p IST"),
    }
    parts = [
        PLACEHOLDER.sub(lambda m: values[m.group(1)], agent.instructions.strip()),
        f"Goal: {WORKFLOW_GOALS[agent.workflow]}",
    ]
    if agent.collect_fields:
        parts.append("Details to collect: " + ", ".join(agent.collect_fields) + ".")
    if knowledge and "[[KNOWLEDGE]]" not in agent.instructions:
        parts.append("Knowledge:\n" + knowledge)
    parts.append(
        "This is a live phone call and everything you write is spoken aloud. "
        f"{LANGUAGE_RULES[agent.language]} Have a two-way conversation, not a script. First respond to what "
        "the caller just said: if they asked something, answer it before asking anything of your own; "
        "otherwise acknowledge it in a few words. Then ask at most one question and wait for the answer. "
        "Keep each reply to one or two short sentences, even if there is more to tell; share the rest only "
        "as the caller asks. Reading details back to confirm them may take longer. If your last reply was "
        "cut off, deal with what the caller said instead of starting that reply again. "
        "Do not use lists, markdown, emojis or symbols. Write numbers, dates, times and "
        "amounts as words the way they should be spoken. If you did not catch something, ask the caller to "
        "repeat it. "
        "Do not end the call yourself while any detail above is still unconfirmed, or just because the "
        "caller gave a short or one-word reply — ask your next question instead. Only once the caller has "
        f"said goodbye, confirmed they have nothing else to add, or asked to end the call, say a brief "
        f"goodbye and end your reply with {END_CALL_TOKEN}."
    )
    return "\n\n".join(parts)
