"""Deterministic checks on one agent reply. No LLM judge: every check is a plain rule, so a result can be
trusted, repeated and compared between prompts and models."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.prompts import END_CALL_TOKEN

SENTENCE_BREAK = re.compile(r"(?<=[.!?।])\s+")
MARKDOWN = re.compile(r"(^|\n)\s*([-*•#>]|\d+[.)])\s|[*_`#]{1,}|[\U0001F300-\U0001FAFF\u2600-\u27BF]")
SCRIPT_RANGES = {"hi": (0x0900, 0x097F), "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F)}

MAX_SENTENCES = 2
MAX_WORDS = 45


@dataclass(frozen=True)
class Turn:
    """One caller utterance and what the agent's reply to it must (not) do."""

    caller: str
    expect_any: tuple[str, ...] = ()  # the reply must contain at least one (case-insensitive)
    forbid_any: tuple[str, ...] = ()  # the reply must contain none of these
    ends: bool = False  # the caller is saying goodbye: the reply must end the call
    long_ok: bool = False  # reading details back may be longer than two sentences


def spoken_text(reply: str) -> str:
    return reply.replace(END_CALL_TOKEN, "").strip()


def sentence_count(text: str) -> int:
    return len([s for s in SENTENCE_BREAK.split(text.strip()) if s.strip()])


def _language_ok(text: str, language: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    if language == "en":
        latin = sum(1 for c in letters if c.isascii())
        return latin / len(letters) >= 0.9
    low, high = SCRIPT_RANGES[language]
    in_script = sum(1 for c in letters if low <= ord(c) <= high)
    return in_script / len(letters) >= 0.5  # common English words are allowed, so not 100%


def check_reply(reply: str, turn: Turn, language: str) -> list[str]:
    """Names of the checks this reply fails (empty = pass)."""
    text = spoken_text(reply)
    failed: list[str] = []
    if not text:
        return ["empty"]
    if not turn.long_ok and (sentence_count(text) > MAX_SENTENCES or len(text.split()) > MAX_WORDS):
        failed.append("short")
    if text.count("?") + text.count("？") > 1:
        failed.append("one_question")
    if MARKDOWN.search(text) or any(unicodedata.category(c) == "Nd" for c in text):
        failed.append("spoken_format")  # lists, markdown, emoji, or digits instead of spoken words
    if not _language_ok(text, language):
        failed.append("language")
    ended = END_CALL_TOKEN in reply
    if turn.ends and not ended:
        failed.append("ends_call")
    if not turn.ends and ended:
        failed.append("premature_end")
    lowered = text.lower()
    if turn.expect_any and not any(k.lower() in lowered for k in turn.expect_any):
        failed.append("expected_content")
    if turn.forbid_any and any(k.lower() in lowered for k in turn.forbid_any):
        failed.append("forbidden_content")
    return failed
