"""The system prompt's order is deliberate (rules, persona, facts, examples, recap); see prompts.system_prompt."""

from datetime import UTC, datetime

from app import prompts
from app.models import Agent


def agent(**overrides) -> Agent:
    now = datetime.now(UTC)
    base = dict(
        id=1, name="A", language="hi", workflow="lead_qualification",
        instructions="You are Asha of Acme Homes.", greeting="Namaste", knowledge="Flats start at 45 lakh.",
        collect_fields=["name"], created_at=now, updated_at=now,
    )
    return Agent(**(base | overrides))


def test_call_rules_come_before_the_persona_and_a_recap_comes_last():
    prompt = prompts.system_prompt(agent(), "ctx")
    assert prompt.index("CALL RULES") < prompt.index("PERSONA") < prompt.index("Goal:")
    assert prompt.index("Knowledge:") < prompt.index("STYLE EXAMPLES") < prompt.index("REMEMBER:")
    assert prompt.rstrip().endswith(f"{prompts.END_CALL_TOKEN} only after the caller says goodbye.")


def test_every_hard_rule_is_stated_and_the_language_rule_is_repeated_in_the_recap():
    prompt = prompts.system_prompt(agent(language="ta"), "ctx")
    assert prompt.count(prompts.LANGUAGE_RULES["ta"]) == 2  # up front and in the recap
    for rule in ("at most one question", "Never invent facts", "as words", "ask the caller to repeat"):
        assert rule in prompt
    assert prompt.count(prompts.END_CALL_TOKEN) >= 2


def test_persona_text_is_unchanged_and_placeholders_still_fill():
    a = agent(instructions="Hi [[CALLER_CONTEXT]] on [[CURRENT_DATETIME]]. Facts: [[KNOWLEDGE]]")
    prompt = prompts.system_prompt(a, "Outbound call to Ravi.", datetime(2026, 10, 26, 10, 15, tzinfo=UTC))
    expected = "Hi Outbound call to Ravi. on Monday, 26 October 2026, 03:45 PM IST. Facts: Flats start at 45 lakh."
    assert expected in prompt
    assert "[[" not in prompt and prompt.count("Flats start at 45 lakh.") == 1


def test_examples_are_marked_as_style_only():
    prompt = prompts.system_prompt(agent(), "ctx")
    assert "Never reuse their words or facts" in prompt
