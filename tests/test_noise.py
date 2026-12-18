"""Background noise and echo: the recogniser settings, the echo guard and resuming after a false interruption."""

import asyncio
from urllib.parse import parse_qs, urlsplit

import pytest

from app.backchannel import repeats
from app.interfaces import CommittedTranscript, PartialTranscript
from app.providers import scribe
from tests.fakes import FakeLLM, make_settings
from tests.test_call_reliability import make, reply_playing, speak_over, wait_for

pytestmark = pytest.mark.anyio

REPLY = "Our flats start at forty lakhs. They are ready to move in. We also have villas available now."


def test_repeats():
    assert repeats("flats start at forty", REPLY) == 4
    assert repeats("Ready to mo", REPLY, partial=True) == 3
    assert repeats("Ready to mo", REPLY) == 0
    assert repeats("forty flats start", REPLY) == 0  # same words, not the agent's order
    assert repeats("", REPLY) == 0


async def playing_reply(replies, **overrides):
    llm = FakeLLM(replies)
    session, media, asr = make(llm, **overrides)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1, timeout=8)
    asr.say("Tell me about prices")
    await wait_for(lambda: reply_playing(session, media))
    return llm, session, media, asr, task


async def test_the_agents_own_words_heard_back_are_ignored():
    llm, session, media, asr, task = await playing_reply([REPLY])

    await speak_over(asr, "Our flats start at forty lakhs", seconds=0.6)
    asr.queue.put_nowait(CommittedTranscript("Our flats start at forty lakhs"))
    await wait_for(lambda: len(session.turns) == 2, timeout=15)
    await asyncio.sleep(0.2)
    media.hang_up()
    await task

    assert media.clears == 0 and len(llm.requests) == 1
    assert session.turns[1]["agent_text"] == REPLY and len(session.turns) == 2


@pytest.mark.parametrize("ending", ["empty commit", "no commit"])
async def test_an_interruption_with_no_words_behind_it_is_resumed(ending):
    llm, session, media, asr, task = await playing_reply([REPLY], false_interruption_resume_seconds=1.0)

    await speak_over(asr, "crackle from the road outside", seconds=0.6)
    await wait_for(lambda: media.clears == 1)
    if ending == "empty commit":
        asr.queue.put_nowait(CommittedTranscript(""))
    await wait_for(lambda: any("villas" in turn["agent_text"] for turn in session.turns), timeout=20)
    media.hang_up()
    await task

    assert len(llm.requests) == 1  # the rest of the reply is replayed, not generated again


async def test_a_real_interruption_is_not_resumed():
    llm, session, media, asr, task = await playing_reply(
        [REPLY, "Sure, go ahead."], false_interruption_resume_seconds=1.0
    )

    await speak_over(asr, "actually I have a different question", seconds=0.6)
    asr.queue.put_nowait(CommittedTranscript("actually I have a different question"))
    await wait_for(lambda: session.history[-1]["content"] == "Sure, go ahead.", timeout=10)
    await asyncio.sleep(2.2)
    media.hang_up()
    await task

    assert all("villas" not in turn["agent_text"] for turn in session.turns)


async def test_resuming_can_be_switched_off():
    llm, session, media, asr, task = await playing_reply([REPLY], false_interruption_resume_seconds=0)

    asr.queue.put_nowait(PartialTranscript("wait"))
    await wait_for(lambda: media.clears == 1)
    asr.queue.put_nowait(CommittedTranscript(""))
    await asyncio.sleep(1.5)
    media.hang_up()
    await task

    assert all("villas" not in turn["agent_text"] for turn in session.turns)


@pytest.mark.parametrize("configured", [False, True])
async def test_scribe_noise_settings_are_sent_only_when_configured(monkeypatch, configured):
    urls = []

    class Socket:
        async def close(self):
            pass

    async def fake_connect(url, **_):
        urls.append(url)
        return Socket()

    monkeypatch.setattr(scribe, "connect", fake_connect)
    settings = make_settings(**({"asr_filter_background_audio": True, "asr_vad_threshold": 0.6} if configured else {}))
    client = scribe.ScribeRealtime(
        api_key="k",
        model_id="m",
        silence_ms=300,
        connect_timeout_ms=1000,
        filter_background_audio=settings.asr_filter_background_audio,
        vad_threshold=settings.asr_vad_threshold,
    )
    async with client.connect(language="en", sample_rate=8000):
        pass

    query = parse_qs(urlsplit(urls[0]).query)
    assert query.get("filter_background_audio") == (["true"] if configured else None)
    assert query.get("vad_threshold") == (["0.6"] if configured else None)
