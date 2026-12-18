import pytest

from app.unreachable import detect


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("The number you are calling is currently switched off.", "switched_off"),
        ("The subscriber you have dialled is not reachable at the moment.", "not_reachable"),
        ("The person you are trying to reach is out of coverage area, please try again later", "not_reachable"),
        ("The number you have dialed is busy. Please try again later.", "busy"),
        ("Please leave a message after the beep.", "voicemail"),
        ("Your call has been forwarded to voicemail", "voicemail"),
        ("आपके द्वारा डायल किया गया नंबर अभी स्विच ऑफ है", "switched_off"),
        ("जिस व्यक्ति को आप कॉल कर रहे हैं वह कवरेज क्षेत्र से बाहर है", "not_reachable"),
    ],
)
def test_recordings_are_recognised(text, kind):
    assert detect(text) == kind


@pytest.mark.parametrize(
    "text",
    [
        "Hello, who is this?",
        "Sorry, my phone was switched off yesterday.",
        "I am busy right now, call me later.",
        "I was out of coverage in the village.",
        "हाँ बोलिए, मेरा फोन बंद है क्या?",
        "",
    ],
)
def test_people_are_not(text):
    assert detect(text) is None
