"""Spots a carrier announcement or voicemail greeting on an outbound call, from what the recogniser heard.

The phone network often "answers" a call that reached nobody and plays a recording ("the number you are calling is
switched off"). The words are all there is to go on, so matching is deliberately narrow: a state such as "switched
off" only counts together with wording a recording uses ("the number you have dialled"), because a person can say
"my phone was switched off yesterday".
"""

import re

SWITCHED_OFF = "switched_off"
NOT_REACHABLE = "not_reachable"
VOICEMAIL = "voicemail"
BUSY = "busy"

OUTCOMES = frozenset({SWITCHED_OFF, NOT_REACHABLE, VOICEMAIL, BUSY})

# Words only a network recording uses about the person being called.
_RECORDING = re.compile(
    r"(number|person|subscriber|customer|user|mobile|phone) (that )?you (are |have )?(trying|calling|call|dial|dialled|dialed|reach)"
    r"|(number|person|subscriber|customer) you have (dialled|dialed|called)"
    r"|(dialled|dialed|called) (number|subscriber|customer)"
    r"|the (subscriber|number) is"
    r"|please (try|call) (again|after)"
    # Hindi
    r"|डायल किय|जिस (नंबर|व्यक्ति|उपभोक्ता)|आपके द्वारा|कृपया .{0,30}(प्रयास|कोशिश|कॉल)"
    # Tamil, Telugu, Kannada, Malayalam
    r"|நீங்கள் (அழைத்த|தொடர்பு)|வாடிக்கையாளர்|மீண்டும் முயற்சி"
    r"|మీరు (డయల్|కాల్) చేసిన|వినియోగదారు|మళ్ళీ ప్రయత్నించ|మళ్లీ ప్రయత్నించ"
    r"|ನೀವು ಕರೆ ಮಾಡಿದ|ಚಂದಾದಾರ|ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ"
    r"|നിങ്ങൾ വിളി|വരിക്കാര"
)

# Checked in order; each needs _RECORDING as well.
_STATES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (SWITCHED_OFF, re.compile(
        r"switch(ed)? off|powered off|स्विच ?(ऑफ|आफ)|बंद (है|किया)|அணைத்து|ஸ்விட்ச் ஆஃப்|స్విచ్ ?ఆఫ్|ಸ್ವಿಚ್ ?ಆಫ್|സ്വിച്ച് ?ഓഫ്"
    )),
    (NOT_REACHABLE, re.compile(
        r"(not|un) ?reachable|(out of|outside)( the)?( network)? (coverage|reach|service)|not in (the )?(network )?coverage"
        r"|out of network|not (currently )?in service|does not exist"
        r"|(पहुँच|पहुंच|कवरेज)( क्षेत्र)? से बाहर|संपर्क (क्षेत्र )?से बाहर"
        r"|தொடர்பு எல்லைக்கு|கவரேஜ்|కవరేజ్|అందుబాటులో లే|ವ್ಯಾಪ್ತಿ|സേവന പരിധി|പരിധിക്ക് പുറത്ത്"
    )),
    (BUSY, re.compile(
        r"(is )?(currently |presently )?(busy|on another call)|not (answering|responding)|did not (answer|respond)"
        r"|व्यस्त|उत्तर नहीं दे|जवाब नहीं दे|பிஸியாக|பதிலளிக்கவில்லை|బిజీ|స్పందించ|ಕಾರ್ಯನಿರತ|തിരക്കില"
    )),
)

# Wording that is a voicemail greeting on its own.
_VOICEMAIL = re.compile(
    r"(leave|record) (a |your |me a )?(voice )?message (after|at) the (beep|tone)"
    r"|(after|at) the (beep|tone)"
    r"|(forwarded|transferred|diverted) to (a |the )?voice ?mail"
    r"|you have reached (the )?voice ?mail"
    r"|(बीप|टोन) के बाद .{0,30}संदेश|वॉइस ?मेल (पर|में) (भेज|ट्रांसफर)"
)


def detect(text: str) -> str | None:
    """The kind of unreachable announcement `text` is, or None if it sounds like a person."""
    text = " ".join(re.sub(r"[.,!?;:।\-]+", " ", text.lower()).split())
    if _VOICEMAIL.search(text):
        return VOICEMAIL
    if not _RECORDING.search(text):
        return None
    return next((kind for kind, pattern in _STATES if pattern.search(text)), None)
