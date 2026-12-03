"""GET /voices proxies the configured TTS provider's real voice list; it never hardcodes one."""

import httpx
import pytest

from app.voices import VoicesUnavailable, list_voices
from tests.fakes import make_settings

pytestmark = pytest.mark.anyio


def client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_bakbak_voices_are_fetched_with_the_api_key_and_parsed():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["x-api-key"]))
        return httpx.Response(
            200,
            json=[
                {"voice_id": "v1", "name": "Anitha", "language": "ta", "model_id": "standard"},
                {"voice_id": "v2", "name": "Rahul", "language": "en", "model_id": "m1"},
                {"id": "not-malformed-just-missing-voice_id-key"},  # skipped: no usable voice_id
            ],
        )

    settings = make_settings(tts_provider="bakbak", bakbak_base_url="https://bakbak.test/v1")
    result = await list_voices(client(handler), settings)

    assert seen == [("https://bakbak.test/v1/voices", "b")]
    assert result.provider == "bakbak"
    assert [v.voice_id for v in result.voices] == ["v1", "v2"]
    assert result.voices[0].name == "Anitha" and result.voices[0].model_id == "standard"


async def test_bakbak_voices_accepts_a_wrapped_list_too():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"voices": [{"voice_id": "v1", "name": "Anitha"}]})

    settings = make_settings(tts_provider="bakbak")
    result = await list_voices(client(handler), settings)

    assert [v.voice_id for v in result.voices] == ["v1"]
    assert result.voices[0].language is None and result.voices[0].model_id is None


async def test_elevenlabs_voices_use_the_xi_api_key_header_and_the_label_language():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["xi-api-key"]))
        return httpx.Response(
            200,
            json={"voices": [{"voice_id": "e1", "name": "Rachel", "labels": {"language": "en", "age": "young"}}]},
        )

    settings = make_settings(tts_provider="elevenlabs_standard")
    result = await list_voices(client(handler), settings)

    assert seen == [("https://api.elevenlabs.io/v1/voices", "e")]
    assert result.provider == "elevenlabs"
    assert result.voices[0].voice_id == "e1"
    assert result.voices[0].name == "Rachel"
    assert result.voices[0].language == "en"
    assert result.voices[0].model_id is None  # ElevenLabs voices are not tied to one model


async def test_elevenlabs_voices_normalize_language_names_and_default_untagged_ones_to_english():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "voices": [
                    {"voice_id": "e1", "name": "Anitha", "labels": {"language": "tamil"}},
                    {"voice_id": "e2", "name": "Priya", "labels": {"language": "hindi"}},
                    {"voice_id": "e3", "name": "Lakshmi", "labels": {"language": "telugu"}},
                    {"voice_id": "e4", "name": "Rachel", "labels": {"age": "young"}},  # no language label at all
                ]
            },
        )

    settings = make_settings(tts_provider="elevenlabs_standard")
    result = await list_voices(client(handler), settings)

    assert [v.language for v in result.voices] == ["ta", "hi", "te", "en"]


async def test_elevenlabs_premium_tier_uses_the_same_vendor_voice_list():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"voices": [{"voice_id": "e1", "name": "Rachel"}]})

    result = await list_voices(client(handler), make_settings(tts_provider="elevenlabs_premium"))

    assert result.provider == "elevenlabs" and result.voices[0].voice_id == "e1"


async def test_cartesia_voices_walk_every_page_so_later_languages_are_not_dropped():
    """Cartesia's own default page size (10) stops well before non-English voices start appearing in
    practice, so a single unpaginated request would silently drop every Hindi/Tamil/Telugu voice."""
    pages = {
        None: {"has_more": True, "next_page": "cursor-1", "data": [{"id": "e1", "name": "Skylar", "language": "en"}]},
        "cursor-1": {"has_more": False, "next_page": None, "data": [{"id": "t1", "name": "Indhu", "language": "ta"}]},
    }
    seen_cursors = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer c"
        assert request.headers["cartesia-version"]
        cursor = request.url.params.get("starting_after")
        seen_cursors.append(cursor)
        return httpx.Response(200, json=pages[cursor])

    settings = make_settings(tts_provider="cartesia", cartesia_api_key="c", cartesia_tts_voices={"ta": "t1"})
    result = await list_voices(client(handler), settings)

    assert seen_cursors == [None, "cursor-1"]
    assert result.provider == "cartesia"
    assert [v.voice_id for v in result.voices] == ["e1", "t1"]
    assert result.voices[1].language == "ta"


async def test_cartesia_voices_unavailable_when_a_later_page_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("starting_after"):
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"has_more": True, "next_page": "cursor-1", "data": []})

    settings = make_settings(tts_provider="cartesia", cartesia_api_key="c", cartesia_tts_voices={"ta": "t1"})
    with pytest.raises(VoicesUnavailable):
        await list_voices(client(handler), settings)


async def test_deepgram_aura_returns_its_fixed_english_voice_catalogue_with_no_http_call():
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Deepgram Aura has no list-voices endpoint; this should never be called")

    result = await list_voices(client(handler), make_settings(tts_provider="deepgram_aura"))

    assert result.provider == "deepgram"
    assert all(v.voice_id.startswith("aura-2-") and v.voice_id.endswith("-en") for v in result.voices)
    assert all(v.language == "en" for v in result.voices)
    assert len(result.voices) > 30


async def test_a_connection_failure_becomes_voicesunavailable_not_a_crash():
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(VoicesUnavailable):
        await list_voices(client(handler), make_settings(tts_provider="bakbak"))


async def test_an_error_response_becomes_voicesunavailable():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "bad key"})

    with pytest.raises(VoicesUnavailable):
        await list_voices(client(handler), make_settings(tts_provider="bakbak"))


async def test_an_unreadable_body_becomes_voicesunavailable():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    with pytest.raises(VoicesUnavailable):
        await list_voices(client(handler), make_settings(tts_provider="bakbak"))


async def test_a_malformed_entry_with_no_name_is_skipped_not_fabricated():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"voice_id": "v1"}, {"voice_id": "v2", "name": "Rahul"}])

    settings = make_settings(tts_provider="bakbak")
    result = await list_voices(client(handler), settings)

    assert [v.voice_id for v in result.voices] == ["v2"]


async def test_extra_elevenlabs_voice_ids_are_added_with_their_own_name_and_deduplicated():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/v1/voices":
            return httpx.Response(200, json={"voices": [{"voice_id": "e1", "name": "Rachel"}]})
        voice = {"voice_id": "OUBMjq0LvBjb07bhwD3H", "name": "Library Voice", "labels": {"language": "hi"}}
        return httpx.Response(200, json=voice)

    extra = "OUBMjq0LvBjb07bhwD3H, e1, bad id!, OUBMjq0LvBjb07bhwD3H"
    settings = make_settings(tts_provider="elevenlabs_standard", elevenlabs_extra_voice_ids=extra)
    result = await list_voices(client(handler), settings)

    assert [(v.voice_id, v.name, v.language) for v in result.voices] == [
        ("e1", "Rachel", "en"),
        ("OUBMjq0LvBjb07bhwD3H", "Library Voice", "hi"),
    ]
    assert seen == ["/v1/voices", "/v1/voices/OUBMjq0LvBjb07bhwD3H"]


async def test_an_extra_voice_elevenlabs_cannot_describe_is_still_offered():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/voices":
            return httpx.Response(200, json={"voices": []})
        return httpx.Response(404, json={})

    settings = make_settings(tts_provider="elevenlabs_standard", elevenlabs_extra_voice_ids="OUBMjq0LvBjb07bhwD3H")
    result = await list_voices(client(handler), settings)

    assert [(v.voice_id, v.name) for v in result.voices] == [("OUBMjq0LvBjb07bhwD3H", "Custom voice OUBMjq")]

