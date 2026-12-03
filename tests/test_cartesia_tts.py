import json

import httpx
import pytest

from app.providers.cartesia_tts import CARTESIA_VERSION, CartesiaTTS


@pytest.mark.anyio
async def test_stream_sends_bearer_auth_version_header_and_voice_id():
    seen_headers = {}
    seen_body = {}

    def respond(request: httpx.Request) -> httpx.Response:
        seen_headers.update(request.headers)
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, content=b"\x00\x01")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        tts = CartesiaTTS(http, api_key="test-key")
        chunks = [
            chunk
            async for chunk in tts.stream(
                "Hello.",
                voice_id="voice-id",
                model_id="sonic-3.6",
                language="hi",
                sample_rate=16000,
                previous_text="",
            )
        ]
    assert b"".join(chunks) == b"\x00\x01"
    assert seen_headers["authorization"] == "Bearer test-key"
    assert seen_headers["cartesia-version"] == CARTESIA_VERSION
    assert seen_body == {
        "model_id": "sonic-3.6",
        "transcript": "Hello.",
        "voice": {"mode": "id", "id": "voice-id"},
        "language": "hi",
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 16000},
    }


@pytest.mark.anyio
async def test_stream_raises_tts_error_on_http_failure():
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=b"bad request")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        tts = CartesiaTTS(http, api_key="test-key")
        with pytest.raises(Exception, match="Cartesia TTS failed"):
            async for _ in tts.stream(
                "Hello.", voice_id="voice-id", model_id="sonic-3.6", language="en", sample_rate=16000,
                previous_text="",
            ):
                pass
