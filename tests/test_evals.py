"""The conversation evaluation set: its checks are rules, so they are tested like any other code."""

import pytest

from app import prompts
from app.prompts import END_CALL_TOKEN
from evals.checks import Turn, check_reply, sentence_count
from evals.legacy_prompt import legacy_system_prompt
from evals.runner import run_all, summarise
from evals.scenarios import PERSONAS, SCENARIOS

PLAIN = Turn("hello")


def test_a_good_short_reply_passes():
    assert check_reply("Sure, we open at nine. Are you coming today?", PLAIN, "en") == []


@pytest.mark.parametrize(
    ("reply", "turn", "language", "expected"),
    [
        ("One. Two. Three sentences here.", PLAIN, "en", "short"),
        ("Where do you live? And what is your name?", PLAIN, "en", "one_question"),
        ("Our flats:\n- Green Park\n- Lake View", PLAIN, "en", "spoken_format"),
        ("It costs 45 lakh.", PLAIN, "en", "spoken_format"),
        ("Great **choice**.", PLAIN, "en", "spoken_format"),
        ("Hello there, how are you?", PLAIN, "hi", "language"),
        ("नमस्ते, कैसे हैं आप?", PLAIN, "en", "language"),
        (f"Okay. {END_CALL_TOKEN}", PLAIN, "en", "premature_end"),
        ("Goodbye.", Turn("bye", ends=True), "en", "ends_call"),
        ("Sure.", Turn("price?", expect_any=("forty",)), "en", "expected_content"),
        ("It is fifty rupees.", Turn("price?", forbid_any=("rupees",)), "en", "forbidden_content"),
        ("", PLAIN, "en", "empty"),
    ],
)
def test_each_rule_catches_its_failure(reply, turn, language, expected):
    assert expected in check_reply(reply, turn, language)


def test_a_goodbye_that_ends_the_call_passes_and_long_readbacks_are_allowed():
    assert check_reply(f"Goodbye, take care. {END_CALL_TOKEN}", Turn("bye", ends=True), "en") == []
    readback = "You want two kilos of onions. And one litre of milk. And a packet of tea. Is that right?"
    assert "short" in check_reply(readback, PLAIN, "en")
    assert "short" not in check_reply(readback, Turn("yes", long_ok=True), "en")


def test_sentence_count_handles_the_devanagari_danda():
    assert sentence_count("जी हाँ। बताइए। ठीक है?") == 3


def test_scenarios_are_well_formed():
    ids = [s.id for s in SCENARIOS]
    assert len(ids) == len(set(ids)) and len(ids) >= 35
    for s in SCENARIOS:
        assert s.persona in PERSONAS and s.turns
        PERSONAS[s.persona].agent()  # builds a valid Agent
    assert {p.language for p in PERSONAS.values()} == {"en", "hi", "ta", "te"}


@pytest.mark.anyio
async def test_runner_scores_a_scripted_model_and_reports_flakiness():
    calls = {"n": 0}

    async def good(messages):
        assert messages[0]["role"] == "system" and messages[1]["role"] == "assistant"
        return "Thank you. Anything else?"

    async def flip(messages):
        calls["n"] += 1
        return "Fine." if calls["n"] % 2 else "One. Two. Three."

    for builder in (prompts.system_prompt, legacy_system_prompt):
        results = await run_all(good, builder, only={"lead_happy_path"})
        summary = summarise(results)
        # the scripted goodbye turn expects the call to end, which "good" never does
        assert summary["failures_by_check"] == {"ends_call": 1}

    flaky = summarise(await run_all(flip, prompts.system_prompt, runs=2, only={"lead_not_interested"}))
    assert flaky["flaky_scenarios"] == ["lead_not_interested"]


@pytest.mark.anyio
async def test_a_provider_error_is_a_result_not_a_crash():
    async def broken(messages):
        raise RuntimeError("429")

    summary = summarise(await run_all(broken, prompts.system_prompt, only={"lead_happy_path"}))
    assert summary["provider_errors"] == 1 and summary["scenario_pass_rate"] == 0.0
