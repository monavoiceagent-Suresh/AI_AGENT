"""Backchannels never cut the agent off, stop words always do (app/backchannel.py and its use in VoiceSession)."""

import asyncio

import pytest

from app.backchannel import classify
from app.interfaces import CommittedTranscript, PartialTranscript
from tests.fakes import FakeLLM
from tests.test_call_reliability import make, reply_playing, speak_over, wait_for

pytestmark = pytest.mark.anyio

REPLY = "Our flats start at forty lakhs. They are ready to move in. We also have villas available now."


@pytest.mark.parametrize(
    "text",
    ["Okay.", "okay okay", "Mm-hmm", "yes, sure", "haan ji", "हाँ जी", "ठीक है।", "சரி சரி", "ஆமா", "సరే", "అవును"],
)
def test_backchannels(text):
    assert classify(text) == "backchannel"


@pytest.mark.parametrize(
    "text",
    ["No.", "wait wait", "okay stop", "hold on", "नहीं", "रुकिए", "வேண்டாம்", "இருங்க", "వద్దు", "ఆగండి"],
)
def test_stop_words(text):
    assert classify(text) == "stop"


@pytest.mark.parametrize(
    "text",
    ["", "...", "okay what is the price", "nothing", "I know", "हाँ लेकिन कीमत क्या है", "சரி விலை என்ன"],
)
def test_other_speech(text):
    assert classify(text) == "other"


def test_an_unfinished_backchannel_counts_only_in_a_partial():
    assert classify("haan acc", partial=True) == "backchannel"
    assert classify("haan acc") == "other"


async def playing_reply(replies):
    session, media, asr = make(FakeLLM(replies))
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1, timeout=8)
    asr.say("Tell me about prices")
    await wait_for(lambda: reply_playing(session, media))
    return session, media, asr, task


async def test_a_long_backchannel_does_not_interrupt_and_is_still_answered():
    session, media, asr, task = await playing_reply([REPLY, "Shall I book a visit?"])

    await speak_over(asr, "okay okay haan okay", seconds=0.6)  # well past the length and duration gates
    asr.queue.put_nowait(CommittedTranscript("okay okay haan okay"))
    await wait_for(lambda: len(session.turns) == 3, timeout=15)
    media.hang_up()
    await task

    assert media.clears == 0
    assert session.turns[1]["agent_text"] == REPLY and not session.turns[1]["interrupted"]
    assert session.turns[2]["user_text"] == "okay okay haan okay"


@pytest.mark.parametrize("word", ["no", "रुको", "వద్దు"])
async def test_a_short_stop_word_interrupts_at_once(word):
    session, media, asr, task = await playing_reply([REPLY, "Sure, go ahead."])

    asr.queue.put_nowait(PartialTranscript(word))  # one partial: no duration has built up yet
    await wait_for(lambda: media.clears == 1, timeout=2)
    asr.queue.put_nowait(CommittedTranscript(word))
    await wait_for(lambda: session.history[-1]["content"] == "Sure, go ahead.", timeout=8)
    media.hang_up()
    await task

    assert all("villas" not in turn["agent_text"] for turn in session.turns)  # the reply was cut off
    assert session.turns[-1]["user_text"].endswith(word)  # and the stop word itself was answered
