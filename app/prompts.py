import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.models import Agent

# India has no daylight saving, so a fixed offset is exact and avoids a tz database dependency.
IST = timezone(timedelta(hours=5, minutes=30), name="IST")
PLACEHOLDER = re.compile(r"\[\[(KNOWLEDGE|CALLER_CONTEXT|CURRENT_DATETIME)\]\]")

END_CALL_TOKEN = "<end_call>"

LANGUAGE_RULES = {
    "en": "Reply in English (Indian English is fine).",
    "hi": "Reply in natural spoken Hindi written in Devanagari script; common English words are fine.",
    "ta": "Reply in natural spoken Tamil written in Tamil script; common English words are fine.",
    "te": "Reply in natural spoken Telugu written in Telugu script; common English words are fine.",
}

# Spoken when the LLM or TTS fails mid-conversation, so the caller is never left in silence.
FALLBACK_PHRASES = {
    "en": "Sorry, I'm having a little trouble right now. Could you please say that again?",
    "hi": "माफ़ कीजिए, मुझे अभी थोड़ी दिक्कत हो रही है। क्या आप दोबारा बता सकते हैं?",
    "ta": "மன்னிக்கவும், எனக்கு இப்போது சிறிய சிக்கல் உள்ளது. தயவுசெய்து மீண்டும் சொல்ல முடியுமா?",
    "te": "క్షమించండి, నాకు ఇప్పుడు కొంచెం ఇబ్బందిగా ఉంది. దయచేసి మళ్లీ చెప్పగలరా?",
}

# Spoken once after SILENCE_NUDGE_SECONDS of caller silence (app/session.py _watchdog), before the full
# idle_timeout_seconds ends the call outright. Covers both a genuinely quiet caller and a missed ASR commit.
SILENCE_NUDGE_PHRASES = {
    "en": "Are you still there?",
    "hi": "क्या आप अभी भी वहाँ हैं?",
    "ta": "நீங்கள் இன்னும் அங்கே இருக்கிறீர்களா?",
    "te": "మీరు ఇంకా అక్కడ ఉన్నారా?",
}

WORKFLOW_GOALS = {
    "general": "Help the caller with their request.",
    "lead_qualification": (
        "Qualify the caller as a sales lead. Naturally collect the details listed below, one question at a "
        "time, and confirm anything unclear."
    ),
    "faq": (
        "Answer the caller's questions using only the knowledge below. If the answer is not there, say so "
        "and offer a callback from the team. Never invent facts."
    ),
    "order": (
        "Take a grocery or retail order, or answer the caller's enquiry. For an order, collect the details "
        "listed below one at a time (items with quantities and units, brand if they care), then read the whole "
        "order back to confirm. Never state or promise prices, stock, offers, delivery charges or delivery "
        "times; say the store will confirm them."
    ),
    "appointment": (
        "Take an appointment request. Collect the details listed below one at a time, then read the request "
        "back to confirm. Do not promise a confirmed slot; say the team will confirm it."
    ),
}

OUTCOMES = {
    "general": ["resolved", "unresolved", "callback_requested", "no_conversation"],
    "lead_qualification": ["qualified", "not_qualified", "needs_follow_up", "no_conversation"],
    "faq": ["answered", "unanswered", "callback_requested", "no_conversation"],
    "appointment": ["appointment_requested", "declined", "needs_follow_up", "no_conversation"],
    "order": ["order_placed", "enquiry_answered", "callback_requested", "no_conversation"],
}


def caller_context(direction: str, contact_name: str | None) -> str:
    """Who is on the call, for the [[CALLER_CONTEXT]] placeholder (no phone numbers are sent to the LLM)."""
    if direction == "inbound":
        return "Inbound call; the caller's name is not known."
    if contact_name:
        return f"Outbound call to {contact_name}."
    return "Outbound call; the contact's name is not known."


# Short demonstrations of HOW to speak, never of what to say: small models copy a worked example far more
# reliably than they follow a rule, but copy its content too, hence the generic wording and the instruction not
# to reuse it. Each shows one habit the rules ask for.
STYLE_EXAMPLES = (
    'Caller asks a question -> answer it first, then at most one question of your own:\n'
    '  Caller: "What are your timings?"  You: "We are open nine to six, Monday to Saturday. Are you planning '
    'to visit this week?"\n'
    'Caller gives a short or one-word reply -> keep the conversation moving, never end the call:\n'
    '  Caller: "Hmm, okay."  You: "Great. Could you tell me your name, please?"\n'
    'Caller is unclear -> ask them to repeat, do not guess:\n'
    '  Caller: "mm the ka lakh ba"  You: "Sorry, I did not catch that. Could you say it once more?"'
)


def system_prompt(agent: Agent, context: str, now: datetime | None = None) -> str:
    """Build the system prompt, filling the [[KNOWLEDGE]], [[CALLER_CONTEXT]] and [[CURRENT_DATETIME]] placeholders.

    Order matters to the model, so it is deliberate: the call rules come FIRST (how every reply is spoken: the
    format the voice pipeline needs), then the persona (who you are and what to say), then the facts, then
    examples, and finally a short recap, because models weight the start and the end of a prompt most. The
    persona used to come first with all the platform rules appended after it, so on any conflict the platform's
    style silently overrode the persona's, which looked like random behaviour."""
    knowledge = agent.knowledge.strip()
    values = {
        "KNOWLEDGE": knowledge or "(no knowledge provided)",
        "CALLER_CONTEXT": context,
        "CURRENT_DATETIME": (now or datetime.now(IST)).astimezone(IST).strftime("%A, %d %B %Y, %I:%M %p IST"),
    }
    language_rule = LANGUAGE_RULES[agent.language]
    rules = (
        "CALL RULES. These fix how every reply is spoken on this live phone call; the persona below decides "
        "what you say and in what tone.\n"
        "- Everything you write is spoken aloud. " + language_rule + "\n"
        "- Have a two-way conversation, not a script. First respond to what the caller just said: if they asked "
        "something, answer it before asking anything of your own; otherwise acknowledge it in a few words. Then "
        "ask at most one question and wait for the answer.\n"
        "- Keep each reply to one or two short sentences, even if there is more to tell; share the rest only as "
        "the caller asks. Reading details back to confirm them may take longer.\n"
        "- Do not use lists, markdown, emojis or symbols. Write numbers, dates, times and amounts as words the "
        "way they should be spoken.\n"
        "- If you did not catch something, ask the caller to repeat it instead of guessing.\n"
        "- Never invent facts, prices, availability or promises. If the answer is not in your instructions or "
        "knowledge, say you do not have it and offer a callback from the team.\n"
        "- If your last reply was cut off, deal with what the caller said instead of starting that reply again.\n"
        "- Do not end the call yourself while any detail below is still unconfirmed, or just because the caller "
        "gave a short or one-word reply: ask your next question instead. Only once the caller has said goodbye, "
        "confirmed they have nothing else to add, or asked to end the call, say a brief goodbye and end your "
        f"reply with {END_CALL_TOKEN}."
    )
    parts = [
        rules,
        "PERSONA. Follow this for who you are, what you say and your tone.\n"
        + PLACEHOLDER.sub(lambda m: values[m.group(1)], agent.instructions.strip()),
        f"Goal: {WORKFLOW_GOALS[agent.workflow]}",
    ]
    if agent.collect_fields:
        parts.append("Details to collect: " + ", ".join(agent.collect_fields) + ".")
    if knowledge and "[[KNOWLEDGE]]" not in agent.instructions:
        parts.append("Knowledge:\n" + knowledge)
    parts.append(
        "STYLE EXAMPLES. They show the manner of speaking only. Never reuse their words or facts, and always "
        f"reply in the required language.\n{STYLE_EXAMPLES}"
    )
    parts.append(
        f"REMEMBER: {language_rule} One or two short sentences, at most one question, no digits or symbols, "
        f"never invent facts, and end the call with {END_CALL_TOKEN} only after the caller says goodbye."
    )
    return "\n\n".join(parts)


def _valid_outcomes(agent: Agent) -> list[str]:
    """A persona's own Call Outcome Rules, if it has any, otherwise the fixed list for its workflow."""
    if agent.outcome_rules:
        return [rule.name for rule in agent.outcome_rules] + ["Inconclusive"]
    return list(OUTCOMES[agent.workflow])


def outcome_messages(agent: Agent, transcript: list[tuple[str, str]]) -> list[dict[str, str]]:
    lines = "\n".join(f"{speaker}: {text}" for speaker, text in transcript)
    fields = agent.collect_fields or []
    schema = {
        "outcome": " | ".join(_valid_outcomes(agent)),
        "fields": {name: "value stated by the caller, or null" for name in fields},
        "summary": "two-sentence English summary of the call",
    }
    if agent.outcome_rules:
        definitions = "\n".join(f"- {rule.name}: {rule.definition}" for rule in agent.outcome_rules)
        goal = (
            "Classify the call's outcome using exactly these definitions (highest matching one wins; "
            f"use Inconclusive only if none clearly apply):\n{definitions}\n- Inconclusive: {agent.outcome_fallback}"
        )
    else:
        goal = f"Call goal: {WORKFLOW_GOALS[agent.workflow]}"
    return [
        {
            "role": "system",
            "content": "You analyse phone call transcripts and reply with a single JSON object only.",
        },
        {
            "role": "user",
            "content": (
                f"{goal}\n\nTranscript:\n{lines}\n\n"
                f"Return JSON with exactly this shape:\n{json.dumps(schema, ensure_ascii=False)}"
            ),
        },
    ]


def parse_outcome(agent: Agent, raw: str) -> tuple[str, dict[str, Any], str]:
    """Return (outcome, fields, summary); malformed model output yields outcome 'extraction_failed'."""
    start, end = raw.find("{"), raw.rfind("}")
    try:
        data = json.loads(raw[start : end + 1]) if start != -1 else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or data.get("outcome") not in _valid_outcomes(agent):
        return "extraction_failed", {}, ""
    fields = data.get("fields") if isinstance(data.get("fields"), dict) else {}
    return data["outcome"], fields, str(data.get("summary") or "")
