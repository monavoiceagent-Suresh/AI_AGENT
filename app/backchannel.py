"""What caller speech over the agent means for barge-in: a "go on" noise, a request to stop, or anything else.

A backchannel ("okay", "haan", "sari") shows the caller is listening and must not cut the agent off, however long
it goes on. A stop word ("no", "wait") interrupts at once, however short. Neither decides whether the words are
answered: that is the session's job, and it keeps them either way.

Words are listed both in native script and romanized, because the recogniser may write either.
"""

import unicodedata
from typing import Literal

Kind = Literal["backchannel", "stop", "other"]

BACKCHANNELS = frozenset(
    """
    hm hmm hmmm mm mmm mhm uh uhh um umm huh ah oh
    ok okay okey yes yeah yep yup ya sure right alright fine good great nice cool
    haan han haa ha ji accha acha achha theek thik hai
    हाँ हां हा हूँ हूं हम्म जी अच्छा ठीक है सही ओके
    sari seri aama aamaa ama
    சரி ஆமா ஆமாம் ஆம் ம் ம்ம் உம் ஓகே
    sare avunu
    సరే అవును ఆ ఊ ఊఁ హా ఓకే
    """.split()
)

STOP_WORDS = frozenset(
    """
    no nope stop wait hold
    nahi nahin nahee ruko rukiye rukiyega
    नहीं नही रुको रुकिए रुकिये रुकें
    illa illai venda vendam vendaam irunga nillunga
    இல்ல இல்லை வேண்டாம் வேணாம் இருங்க நில்லுங்க நிறுத்துங்க
    vaddu kaadu aagandi agandi
    వద్దు కాదు ఆగండి ఆగు
    """.split()
)


def words(text: str) -> list[str]:
    """Lower-cased words in any script. Vowel signs stay attached; punctuation and hyphens separate words."""
    cleaned = []
    for ch in unicodedata.normalize("NFC", text.casefold()):
        category = unicodedata.category(ch)
        if category[0] in "LNM":
            cleaned.append(ch)
        elif category != "Cf":  # zero-width joiners sit inside Indic words
            cleaned.append(" ")
    return "".join(cleaned).split()


_BACKCHANNELS = frozenset(w for entry in BACKCHANNELS for w in words(entry))
_STOP_WORDS = frozenset(w for entry in STOP_WORDS for w in words(entry))


def classify(text: str, *, partial: bool = False) -> Kind:
    """With `partial`, the last word may still be being spoken, so the start of a backchannel counts as one."""
    spoken = words(text)
    if not spoken:
        return "other"
    if any(word in _STOP_WORDS for word in spoken):
        return "stop"
    *head, last = spoken
    last_is_backchannel = last in _BACKCHANNELS or (partial and any(b.startswith(last) for b in _BACKCHANNELS))
    if last_is_backchannel and all(word in _BACKCHANNELS for word in head):
        return "backchannel"
    return "other"


def repeats(text: str, spoken: str, *, partial: bool = False) -> int:
    """How many words `text` has if all of it occurs, in order and unbroken, within `spoken`; otherwise 0.
    With `partial`, the last word may still be being spoken."""
    heard, said = words(text), words(spoken)
    size = len(heard)
    for start in range(len(said) - size + 1 if size else 0):
        window = said[start : start + size]
        if window[:-1] == heard[:-1] and (window[-1] == heard[-1] or (partial and window[-1].startswith(heard[-1]))):
            return size
    return 0
