import asyncio

import pytest

from app.interfaces import CallAudio, CommittedTranscript, LLMUsage, TTSError, Voice
from app.session import SentenceSplitter, SessionConfig, VoiceSession
from tests.fakes import FakeASR, FakeLLM, FakeMedia, FakeTTS

pytestmark = pytest.mark.anyio

CONFIG = SessionConfig(
    system_prompt="You are a test agent.",
    greeting="Hello, how can I help?",
    fallback="Sorry, say that again?",
    language="en",
    voice=Voice(voice_id="voice", model_id="m1"),
    fallback_voice=Voice(voice_id="backup", model_id="eleven_flash_v2_5"),
    llm_model="model",
    barge_in=True,
    idle_timeout_seconds=60,
    max_duration_seconds=60,
    log_transcripts=False,
)


def make_session(llm: FakeLLM, tts=None, fallback_tts=None, **overrides) -> tuple[VoiceSession, FakeMedia, FakeASR]:
    media, asr = FakeMedia(), FakeASR()
    config = SessionConfig(**{**CONFIG.__dict__, **overrides})
    session = VoiceSession(config, media=media, asr=asr, llm=llm, tts=tts or FakeTTS(), fallback_tts=fallback_tts)
    return session, media, asr


async def wait_for(predicate, timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


def test_splitter_emits_sentences_and_long_clauses():
    splitter = SentenceSplitter()
    assert splitter.push("Hello there. How") == ["Hello there."]
    assert splitter.push(" are you? I am") == ["How are you?"]
    assert splitter.push(" fine") == []
    assert splitter.finish() == ["I am fine"]
    # Hindi danda ends a sentence; decimals don't.
    assert splitter.push("कीमत 3.5 लाख है। ठीक") == ["कीमत 3.5 लाख है।"]
    splitter.finish()
    long_clause = "We have flats in Chennai, Coimbatore and Madurai, all ready to move in"
    assert splitter.push(long_clause) == ["We have flats in Chennai, Coimbatore and Madurai,"]


async def test_greeting_then_answer_records_turns_and_history():
    session, media, asr = make_session(FakeLLM(["Sure. We open at nine."]))
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    media.inbox.put_nowait(CallAudio(bytes(1600)))
    asr.say("When do you open?")
    await wait_for(lambda: len(session.turns) == 2)
    media.hang_up()

    assert await task == "caller:callended"
    greeting, answer = session.turns
    assert greeting["user_text"] is None and greeting["agent_text"] == "Hello, how can I help?"
    assert answer["user_text"] == "When do you open?"
    assert answer["agent_text"] == "Sure. We open at nine."
    assert not answer["interrupted"]
    assert answer["llm_ttft_ms"] is not None and answer["response_latency_ms"] is not None
    assert [m["role"] for m in session.history] == ["system", "assistant", "user", "assistant"]
    assert session.asr_bytes == 1600
    assert session.llm_usage.completion_tokens == 20
    assert session.tts_characters == len("Hello, how can I help?") + len("Sure.") + len("We open at nine.")


async def test_barge_in_clears_playback_and_keeps_only_heard_text():
    llm = FakeLLM(["First sentence here. Second sentence that is long. Third one.", "Okay."])
    tts = FakeTTS(chunk_delay=0.05)
    session, media, asr = make_session(llm, tts)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("Tell me everything")
    await wait_for(lambda: len(media.marks) >= 2)  # greeting + first sentence played
    asr.say("Stop, I have a question")
    await wait_for(lambda: len(session.turns) == 3)
    media.hang_up()
    await task

    interrupted = session.turns[1]
    assert interrupted["interrupted"]
    assert interrupted["agent_text"] == "First sentence here."
    assert media.clears >= 1
    assert session.turns[2]["user_text"] == "Stop, I have a question"
    assert session.history[-3]["content"] == "First sentence here.…"


async def test_interruption_before_any_audio_merges_caller_text():
    llm = FakeLLM(["This reply is never heard.", "Got it."], token_delay=0.2)
    session, media, asr = make_session(llm)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("I want to book")
    await asyncio.sleep(0.05)
    asr.say("an appointment for Monday")
    await wait_for(lambda: len(session.turns) == 2, timeout=5)
    media.hang_up()
    await task

    assert session.turns[1]["user_text"] == "I want to book an appointment for Monday"
    assert session.turns[1]["agent_text"] == "Got it."
    assert llm.requests[1][-1]["content"] == "I want to book an appointment for Monday"


async def test_end_call_token_is_not_spoken_and_ends_the_call():
    tts = FakeTTS()
    session, media, asr = make_session(FakeLLM(["Thank you, goodbye! <end_call>"]), tts)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("That's all, bye")

    assert await asyncio.wait_for(task, 2) == "agent_ended"
    assert tts.texts[-1] == "Thank you, goodbye!"
    assert session.turns[-1]["agent_text"] == "Thank you, goodbye!"


async def test_without_barge_in_caller_speech_is_answered_after_the_response():
    llm = FakeLLM(["One. Two. Three.", "Answer."])
    session, media, asr = make_session(llm, FakeTTS(chunk_delay=0.05), barge_in=False)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("Count please")
    await wait_for(lambda: len(media.marks) >= 2)
    asr.say("And then?")
    await wait_for(lambda: len(session.turns) == 3, timeout=5)
    media.hang_up()
    await task

    assert media.clears == 0
    assert session.turns[1]["agent_text"] == "One. Two. Three." and not session.turns[1]["interrupted"]
    assert session.turns[2]["user_text"] == "And then?"


async def test_missing_marks_fall_back_to_playback_clock():
    session, media, asr = make_session(FakeLLM([]))
    media.ack_marks = False
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1, timeout=4)
    media.hang_up()
    await task
    assert session.turns[0]["agent_text"] == "Hello, how can I help?"


async def test_empty_commit_resets_the_speech_clock():
    """A VAD/endpointing boundary with nothing transcribed (noise, a breath) must not leave a stale
    speech-start time running: a later real partial would otherwise inherit its age as speech_ms, making a
    brief utterance look like it had been going on for however long ago the noise happened."""
    session, _media, _asr = make_session(FakeLLM([]))
    await session._on_partial("um")
    assert session._speech_started_at is not None
    await session._on_committed("")
    assert session._speech_started_at is None
    assert session._last_partial_at is None


async def test_idle_caller_ends_the_call():
    session, media, asr = make_session(FakeLLM([]), idle_timeout_seconds=1)
    assert await asyncio.wait_for(session.run(), 5) == "idle_timeout"


async def test_silence_nudge_speaks_once_then_idle_timeout_still_ends_the_call():
    session, media, asr = make_session(
        FakeLLM([]),
        idle_timeout_seconds=3,
        silence_nudge_seconds=1,
        silence_nudge_phrase="Are you still there?",
    )
    assert await asyncio.wait_for(session.run(), 8) == "idle_timeout"
    # greeting, then exactly one nudge before the call ends
    assert [t["agent_text"] for t in session.turns] == ["Hello, how can I help?", "Are you still there?"]


async def test_no_nudge_when_disabled():
    session, media, asr = make_session(FakeLLM([]), idle_timeout_seconds=1, silence_nudge_seconds=0)
    assert await asyncio.wait_for(session.run(), 5) == "idle_timeout"
    assert [t["agent_text"] for t in session.turns] == ["Hello, how can I help?"]


async def test_caller_speech_before_the_nudge_threshold_pre_empts_it():
    session, media, asr = make_session(
        FakeLLM(["Sure, we're open."]),
        idle_timeout_seconds=60,
        silence_nudge_seconds=2,
        silence_nudge_phrase="Are you still there?",
    )
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)  # greeting
    await asyncio.sleep(0.3)  # well under silence_nudge_seconds: no nudge should fire
    media.inbox.put_nowait(CallAudio(bytes(1600)))
    asr.say("When do you open?")
    await wait_for(lambda: len(session.turns) == 2)
    media.hang_up()
    await task
    assert [t["agent_text"] for t in session.turns] == ["Hello, how can I help?", "Sure, we're open."]


class FailingLLM(FakeLLM):
    async def stream(self, messages, model):
        self.requests.append(messages)
        raise RuntimeError("upstream 429")
        yield  # pragma: no cover - makes this an async generator


async def test_a_redelivered_committed_transcript_is_not_answered_twice():
    """A websocket/ASR retransmit of the same committed utterance must not cost a second LLM request."""
    llm = FakeLLM(["We open at nine."])
    session, media, asr = make_session(llm, llm_dedup_window_ms=5000)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("When do you open?")
    await wait_for(lambda: len(session.turns) == 2)
    asr.queue.put_nowait(CommittedTranscript("When do you open?"))  # the exact same event, redelivered
    await asyncio.sleep(0.05)
    media.hang_up()
    await task

    assert len(session.turns) == 2  # the redelivery did not create a third turn
    assert len(llm.requests) == 1  # and never reached the LLM


async def test_an_unrelated_committed_transcript_within_the_dedup_window_still_answers():
    """The dedup window only drops an exact repeat; a genuinely different utterance is always answered."""
    llm = FakeLLM(["We open at nine.", "We're open till six."])
    session, media, asr = make_session(llm, llm_dedup_window_ms=5000)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("When do you open?")
    await wait_for(lambda: len(session.turns) == 2)
    asr.say("When do you close?")
    await wait_for(lambda: len(session.turns) == 3)
    media.hang_up()
    await task

    assert len(llm.requests) == 2
    assert session.turns[2]["agent_text"] == "We're open till six."


async def test_the_call_ends_after_too_many_consecutive_failed_responses():
    """Repeated failures end the call instead of apologising forever, and each one still counts toward
    its own call's LLM request budget via the FailingLLM.requests it appends to."""
    llm = FailingLLM([])
    session, media, asr = make_session(llm, max_consecutive_llm_failures=2)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)

    asr.say("Hello?")
    await wait_for(lambda: len(session.turns) == 2)
    asr.say("Hello? Anyone there?")

    end_reason = await asyncio.wait_for(task, 5)

    assert end_reason == "response_failures"  # the agent hung up itself instead of trying forever, and says why
    assert len(llm.requests) == 2  # exactly the configured limit of attempts, not an unbounded number
    assert session.turns[-1]["agent_text"] == "Sorry, say that again?"


class FlakyLLM(FakeLLM):
    """Fails on the given 1-based attempt numbers, replies normally otherwise."""

    def __init__(self, fail_on: set[int], replies: list[str]) -> None:
        super().__init__(replies)
        self.fail_on = fail_on
        self.attempt = 0

    async def stream(self, messages: list[dict[str, str]], model: str):
        self.attempt += 1
        self.requests.append(messages)
        if self.attempt in self.fail_on:
            raise RuntimeError("flaky")
        for word in self.replies.pop(0).split(" "):
            yield word + " "
        yield LLMUsage(prompt_tokens=1, completion_tokens=1, cost_usd=0.0)


async def test_a_successful_response_resets_the_consecutive_failure_count():
    """Fails, then succeeds, then fails again: never two failures in a row, so the call must survive
    both failures instead of being ended by the consecutive-failure guard."""
    llm = FlakyLLM(fail_on={1, 3}, replies=["We're open."])
    session, media, asr = make_session(llm, max_consecutive_llm_failures=2)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)

    asr.say("Hi")  # attempt 1: fails
    await wait_for(lambda: len(session.turns) == 2)
    asr.say("When do you open?")  # attempt 2: succeeds, resetting the counter
    await wait_for(lambda: len(session.turns) == 3)
    asr.say("And tomorrow?")  # attempt 3: fails again, but it's the first failure since the reset
    await wait_for(lambda: len(session.turns) == 4)
    media.hang_up()

    assert await task == "caller:callended"  # ended by the hangup, not by the failure guard
    assert session.turns[1]["agent_text"] == "Sorry, say that again?"
    assert session.turns[2]["agent_text"] == "We're open."
    assert session.turns[3]["agent_text"] == "Sorry, say that again?"


async def test_llm_failure_apologises_to_the_caller():
    tts = FakeTTS()
    session, media, asr = make_session(FailingLLM([]), tts)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("What are your timings?")
    await wait_for(lambda: "Sorry, say that again?" in tts.texts)
    await asyncio.sleep(0.1)
    media.hang_up()
    await task

    failed = session.turns[1]
    assert failed["user_text"] == "What are your timings?"
    assert failed["agent_text"] == "Sorry, say that again?" and not failed["interrupted"]


class FailingTTS:
    """Raises TTSError after yielding `chunks_before_error` chunks of silence."""

    def __init__(self, chunks_before_error: int = 0) -> None:
        self.chunks_before_error = chunks_before_error
        self.calls = 0

    async def stream(self, text, **_):
        self.calls += 1
        for _chunk in range(self.chunks_before_error):
            yield bytes(1600)
        raise TTSError("provider down")


async def test_tts_failure_before_audio_falls_back_to_the_second_provider():
    fallback = FakeTTS()
    primary = FailingTTS()
    session, media, asr = make_session(FakeLLM(["Sure."]), primary, fallback)
    task = asyncio.create_task(session.run())
    await wait_for(lambda: len(session.turns) == 1)
    asr.say("Hello")
    await wait_for(lambda: len(session.turns) == 2)
    media.hang_up()
    await task

    assert fallback.texts == ["Hello, how can I help?", "Sure."]
    assert session.tts_characters == 0
    assert session.fallback_tts_characters == len("Hello, how can I help?") + len("Sure.")
    assert session.turns[0]["tts_ttfb_ms"] is not None


async def test_tts_failure_after_audio_started_is_not_repeated_on_the_fallback():
    fallback = FakeTTS()
    session, media, asr = make_session(FakeLLM([]), FailingTTS(chunks_before_error=1), fallback)
    task = asyncio.create_task(session.run())
    await asyncio.sleep(0.3)
    media.hang_up()
    await task

    assert fallback.texts == []  # the caller already heard part of the sentence
    assert session.tts_characters > 0 and session.fallback_tts_characters == 0


async def test_tts_failure_without_a_fallback_does_not_end_the_call():
    session, media, asr = make_session(FakeLLM([]), FailingTTS())
    task = asyncio.create_task(session.run())
    await asyncio.sleep(0.3)
    assert not task.done()
    media.hang_up()
    assert await task == "caller:callended"


class FailingSendMedia(FakeMedia):
    """A media transport whose every send_audio call fails, standing in for the Exotel WebSocket send
    failures that app/providers/exotel.py now raises as ExotelSendError instead of swallowing silently."""

    def __init__(self) -> None:
        super().__init__()
        self.send_attempts = 0

    async def send_audio(self, pcm: bytes) -> None:
        self.send_attempts += 1
        raise RuntimeError("exotel send failed")


async def test_media_send_failures_end_the_call_instead_of_going_silently_deaf():
    """Reproduces the production symptom end to end: the LLM replies and TTS produces valid audio, but
    every attempt to actually deliver it over the media transport fails. Before the exotel.py fix such a
    failure was swallowed with no log and no signal, so the call would stay "connected" and the caller
    would hear nothing for the rest of it. It must instead be treated like any other response failure:
    an apology attempt (which also fails to be heard), counted against the consecutive-failure budget,
    and the call ended deterministically rather than left silently open."""
    media, asr = FailingSendMedia(), FakeASR()
    config = SessionConfig(**{**CONFIG.__dict__, "max_consecutive_llm_failures": 2})
    session = VoiceSession(config, media=media, asr=asr, llm=FakeLLM(["Sure, one moment."]), tts=FakeTTS())
    task = asyncio.create_task(session.run())
    await wait_for(lambda: media.send_attempts >= 1)  # the greeting failed to be delivered
    asr.say("Hello?")

    end_reason = await asyncio.wait_for(task, 5)

    assert end_reason == "response_failures"  # ended deterministically, not left "connected" and silent forever
    assert session.turns == []  # no response's audio ever actually reached the caller
    assert bytes(media.audio) == b""


async def test_a_network_recording_ends_an_outbound_call_without_a_reply():
    llm = FakeLLM([])
    session, media, asr = make_session(llm, detect_unreachable=True)
    task = asyncio.create_task(session.run())
    asr.say("The number you are calling")
    asr.say("is currently switched off.")
    # The first fragment alone is not a verdict, so it may be answered; the second must end the call.
    llm.replies.append("Hello")
    assert await asyncio.wait_for(task, 3) == "unreachable:switched_off"
