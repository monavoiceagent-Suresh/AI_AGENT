"""Cartesia (Sonic) streaming text-to-speech, returning raw PCM for the telephony leg.

Reference: https://docs.cartesia.ai/api-reference/tts/bytes (fetched 2026-12-03). Auth is a bearer token
(`Authorization: Bearer <key>`), unlike ElevenLabs' `xi-api-key` header, and every request must also carry a
`Cartesia-Version` header. `output_format` of `{"container": "raw", "encoding": "pcm_s16le", "sample_rate": ...}`
matches this engine's TTS.stream contract directly (uncompressed little-endian PCM), same idea as Deepgram's
`encoding=linear16`. Sonic 3.6 speaks all four of this engine's languages (en/hi/ta/te), unlike ElevenLabs (no
Telugu on an allowed model) or Deepgram Aura (English only).

Every failure surfaces as a TTSError naming its category (HTTP status, timeout, connection), never as a bare
transport exception, so the session can log and record exactly why a sentence produced no audio.
"""

from collections.abc import AsyncIterator

import httpx

from app.interfaces import TTSError

# Connect quickly or give up (the session then tries its fallback TTS before any audio); between audio chunks
# allow longer, since a long sentence legitimately streams for a while.
CONNECT_TIMEOUT_SECONDS = 3.0
CARTESIA_VERSION = "2026-08-14"
CARTESIA_VOICES_URL = "https://api.cartesia.ai/voices"
CARTESIA_TTS_URL = "https://api.cartesia.ai/tts/bytes"


class CartesiaTTS:
    def __init__(self, http: httpx.AsyncClient, *, api_key: str, read_timeout_s: float = 5.0):
        self._http = http
        self._headers = {"Authorization": f"Bearer {api_key}", "Cartesia-Version": CARTESIA_VERSION}
        self._timeout = httpx.Timeout(read_timeout_s, connect=CONNECT_TIMEOUT_SECONDS)

    async def stream(
        self,
        text: str,
        *,
        voice_id: str,
        model_id: str,
        language: str,
        sample_rate: int,
        previous_text: str,  # Cartesia has no continuity context across requests; kept for the shared interface
        voice_settings: dict | None = None,  # Cartesia has no tone controls; kept for the shared TTS interface
    ) -> AsyncIterator[bytes]:
        body = {
            "model_id": model_id,
            "transcript": text,
            "voice": {"mode": "id", "id": voice_id},
            "language": language,
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": sample_rate},
        }
        try:
            async with self._http.stream(
                "POST", CARTESIA_TTS_URL, headers=self._headers, json=body, timeout=self._timeout
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread())[:300]
                    raise TTSError(f"Cartesia TTS failed (HTTP {response.status_code}, model {model_id}): {detail!r}")
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise TTSError(f"Cartesia TTS timed out ({type(exc).__name__}, model {model_id})") from exc
        except httpx.TransportError as exc:
            raise TTSError(f"Cartesia TTS connection failed ({type(exc).__name__}, model {model_id})") from exc
