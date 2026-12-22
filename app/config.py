from functools import lru_cache
from typing import Any, Literal, Self

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.interfaces import Voice

# eleven_v3 is not allowed (latency and cost); whatever chose it gets the default model instead.
DEFAULT_ELEVENLABS_MODEL = "eleven_flash_v2_5"
DISALLOWED_TTS_MODELS = frozenset({"eleven_v3"})


def normalize_tts_model(model_id: str | None) -> str | None:
    """The TTS model to actually use for `model_id`: itself, or the default if it is a disallowed model."""
    if model_id in DISALLOWED_TTS_MODELS:
        return DEFAULT_ELEVENLABS_MODEL
    return model_id


TTSProvider = Literal["bakbak", "elevenlabs_premium", "elevenlabs_standard", "deepgram_aura", "sarvam", "cartesia"]
ASRProvider = Literal["elevenlabs_scribe", "deepgram_nova3"]
LLMProvider = Literal["openrouter", "groq"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    # Bearer token required by the management API (agents, calls).
    app_secret_key: SecretStr
    # Public HTTPS base URL that Exotel can reach (tunnel in local development).
    public_base_url: str

    exotel_account_sid: str
    exotel_api_key: SecretStr
    exotel_api_token: SecretStr
    exotel_api_base_url: str = "https://api.exotel.com"
    exotel_caller_id: str
    # App Bazaar flow ID containing the Voicebot applet; required for outbound calls.
    exotel_app_id: str = ""
    # Shared secret appended to the StatusCallback URL (Exotel does not sign webhooks).
    exotel_webhook_secret: SecretStr

    enable_inbound_calls: bool = True
    enable_outbound_calls: bool = False
    max_concurrent_calls: int = 1
    max_call_duration_seconds: int = 1800

    elevenlabs_api_key: SecretStr
    elevenlabs_asr_model_id: str = "scribe_v2_realtime"
    # Both ElevenLabs tiers default to Flash v2.5 (lowest latency and cost). eleven_multilingual_v2 is the optional
    # alternative a campaign or agent may choose explicitly. eleven_v3 is not allowed (latency/cost; not meant for
    # real-time): a configured eleven_v3 is replaced by Flash v2.5. Note no allowed model speaks Telugu.
    elevenlabs_tts_model_id: str = "eleven_flash_v2_5"
    elevenlabs_premium_model_id: str = "eleven_flash_v2_5"
    # Needed only when ElevenLabs is a configured TTS provider (primary or fallback, either tier).
    elevenlabs_tts_voice_id: str = ""
    # Comma-separated ElevenLabs voice IDs added to the voice picker and its preview even when they are not in the
    # account's own voice list (GET /v1/voices). Empty (the default) lists only the account's voices.
    elevenlabs_extra_voice_ids: str = ""
    elevenlabs_tts_stability: float = 0.5
    elevenlabs_tts_similarity_boost: float = 0.75

    deepgram_api_key: SecretStr | None = None
    # Aura has no Hindi/Tamil/Telugu voices; this must be an "-en" voice (see app/providers/deepgram_tts.py).
    deepgram_tts_voice: str = "aura-2-thalia-en"

    sarvam_api_key: SecretStr | None = None
    # Sarvam's only streaming model as of 2026-11-20; see app/providers/sarvam_tts.py.
    sarvam_tts_model: str = "bulbul:v4-flash"
    # One speaker per engine language (app/models.py Language), from Sarvam's documented bulbul:v4-flash
    # catalogue (docs.sarvam.ai, Voices page, fetched 2026-11-20). Unlike ElevenLabs/Deepgram, Sarvam speaks
    # all four of this engine's languages, so this is the only TTS provider usable for Telugu outside eleven_v3.
    sarvam_tts_speakers: dict[str, str] = Field(
        default_factory=lambda: {
            "en": "simran_en_customer",
            "hi": "shubh_hi_customer",
            "ta": "gokul_ta_narration",
            "te": "kavitha_te_conversation",
        }
    )

    # Independent primary/fallback choice for ASR and TTS. The fallback is used only when its own credentials
    # are configured; None disables that fallback entirely. Primary and fallback must differ.
    asr_provider: ASRProvider = "elevenlabs_scribe"
    asr_fallback_provider: ASRProvider | None = "deepgram_nova3"
    tts_provider: TTSProvider = "elevenlabs_premium"
    tts_fallback_provider: TTSProvider | None = "bakbak"

    cartesia_api_key: SecretStr | None = None
    # Sonic 3.6, Cartesia's current flagship model as of 2026-12-03; see app/providers/cartesia_tts.py.
    cartesia_tts_model: str = "sonic-3.6"
    # One voice ID per engine language (app/models.py Language), from the account's own voices
    # (GET https://api.cartesia.ai/voices). Unlike ElevenLabs/Deepgram, Cartesia Sonic 3.6 speaks all four of
    # this engine's languages, so this is usable for Telugu outside eleven_v3 (like Sarvam).
    cartesia_tts_voices: dict[str, str] = Field(default_factory=dict)

    bakbak_api_key: SecretStr | None = None
    bakbak_base_url: str = "https://hub.getraya.app/v1"
    # Agent language (en, hi, ta, te) -> voice and model. Voice IDs are tied to one model and one language;
    # list them with GET {BAKBAK_BASE_URL}/voices.
    bakbak_voices: dict[str, Voice] = Field(default_factory=dict)

    # OpenRouter is the only LLM gateway. The setting remains so an old LLM_PROVIDER=OPENROUTER value still loads;
    # "groq" is rejected at startup rather than silently honoured.
    llm_provider: Literal["openrouter", "groq"] = "openrouter"

    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # OPENROUTER_FALLBACK_MODEL is the name this setting had when OpenRouter was always the fallback; it still works.
    openrouter_model: str | None = Field(
        None, validation_alias=AliasChoices("openrouter_model", "openrouter_fallback_model")
    )
    # A different OpenRouter model answering when the primary fails before replying (rate limit, upstream error,
    # timeout). Empty disables the fallback. Ideally served by a different upstream than the primary, so one
    # upstream's rate limit cannot take out both.
    llm_fallback_model: str | None = "openai/gpt-4o-mini"
    # Longest a caller waits for a reply's first words across the primary, its retries and the fallback; then
    # the agent speaks its fallback phrase instead of waiting further.
    llm_response_deadline_ms: int = Field(8000, ge=1000, le=30000)
    openrouter_max_output_tokens: int = 250
    # Low on purpose: a voice agent follows a script (collect these details, answer from this knowledge), and every
    # extra bit of sampling randomness is behaviour the persona's author did not write. 0.4 was too loose.
    openrouter_temperature: float = Field(0.2, ge=0, le=2)
    # Optional fixed sampling seed sent with every OpenRouter request. Best effort only (providers differ), but it
    # removes one source of run-to-run variation. Unset sends none.
    openrouter_seed: int | None = None
    # Per-model OpenRouter provider routing, as JSON: {"google/gemini-2.5-flash-lite": {"order": ["google-vertex"],
    # "allow_fallbacks": false}}. OpenRouter otherwise picks whichever upstream host is free for each request, so
    # the same model name can behave differently from one call (or turn) to the next. Keyed by exact model id, so
    # the fallback model keeps its own routing; a model without an entry is routed by OpenRouter as before.
    openrouter_provider_routing: dict[str, dict[str, Any]] = Field(default_factory=dict)

    groq_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-20b"
    # Reasoning tokens count against this budget, so it must cover the thinking plus the spoken reply.
    groq_max_output_tokens: int = 1024
    groq_temperature: float = 0.4

    # Timeout and retries per provider. Unset means the default for its role: a primary gives up quickly (4 s, no
    # retry, because every retry adds a full timeout before the fallback gets a turn); a fallback has nothing behind
    # it, so it gets 8 s and one retry.
    openrouter_timeout_ms: int | None = None
    openrouter_max_retries: int | None = None

    # Safety limits against excessive LLM requests, shared by whichever provider is primary or fallback.
    # A provider's per-minute limit is per PROCESS (shared by every concurrent call, so it is a real global cap);
    # the request limit is per PHONE CALL. Any of these set to 0 or less disables that particular limit.
    # OpenRouter's own free-tier models cap at 20 requests/minute; 18 leaves headroom before they would 429 us.
    openrouter_max_requests_per_minute: int = 18
    groq_max_requests_per_minute: int = 60
    # A generous backstop against a stuck conversation or a run of failures, not a normal-call limit.
    llm_max_requests_per_call: int = 40
    llm_retry_backoff_base_ms: int = 300
    llm_retry_backoff_max_ms: int = 2000
    # After this many consecutive failed responses the agent ends the call instead of trying forever.
    max_consecutive_llm_failures: int = 3
    # A committed transcript identical to the one just answered, delivered again within this window, is treated
    # as a duplicate delivery (an ASR/websocket retransmit) and dropped instead of starting a second response.
    llm_dedup_window_ms: int = 700

    groq_timeout_ms: int | None = None
    groq_max_retries: int | None = None

    database_url: str
    database_pool_min_size: int = 1
    database_pool_max_size: int = 5

    # Required: the M2 channel allocator (app/allocator.py) has no in-memory fallback. A missing
    # value fails the engine at startup with a clear error, rather than silently reverting to the
    # old per-process capacity accounting this replaces.
    redis_url: str
    redis_connect_timeout_seconds: float = Field(5.0, gt=0)
    # Namespaces the allocator's Redis hash key, so more than one engine deployment (or a test
    # suite) can share one Redis without their reservations colliding.
    redis_key_prefix: str = "allocator"
    # Compatibility setting only: reservations no longer expire without terminal proof.
    allocation_reservation_seconds: int = Field(90, gt=0)

    session_idle_timeout_seconds: int = 120
    # After this much caller silence (no speech, no response in flight), the agent speaks a short check-in
    # phrase once (app/prompts.py SILENCE_NUDGE_PHRASES) rather than waiting silently until idle_timeout ends
    # the call. 0 disables the nudge entirely.
    session_silence_nudge_seconds: int = Field(8, ge=0)
    # Silence after speech before Scribe commits a transcript (end of user turn).
    endpointing_min_silence_ms: int = 300
    # Scribe's own noise controls (ElevenLabs only). Off/unset sends nothing. A higher threshold needs louder,
    # clearer speech, so it can also drop a quiet caller: compare real calls before keeping either.
    asr_filter_background_audio: bool = False
    asr_vad_threshold: float | None = Field(None, gt=0, lt=1)
    # Speech heard while the agent talks that repeats this many of its words in a row is its own echo and is
    # ignored. 0 disables.
    barge_in_echo_min_words: int = Field(4, ge=0)
    # An interruption that turns out to have no words behind it: resume after this much quiet. 0 disables.
    false_interruption_resume_seconds: float = Field(2.0, ge=0)
    barge_in_enabled: bool = True
    # Barge-in needs meaningful caller speech DURING audible agent playback: at least this many letters (any
    # script, vowel signs included) heard over at least this long. Shorter fragments, pickup "hello"s and noise
    # are not interruptions.
    barge_in_min_chars: int = Field(4, ge=1)
    barge_in_min_speech_ms: int = Field(400, ge=0)
    # The first this-many ms of the greeting's audio cannot be interrupted; caller speech in that window is
    # answered after the greeting instead (outbound callees routinely say "hello" on pickup).
    greeting_protect_ms: int = Field(2500, ge=0)
    # Max audio queued ahead of playback at Exotel; bounds what an interruption must discard.
    audio_queue_max_ms: int = 2000
    asr_timeout_ms: int = 5000
    tts_timeout_ms: int = 5000

    usd_to_inr: float = 85.0
    # ASR rates, per provider (app/metrics.py). Each is configurable; sources as read on 2026-11-18:
    # - ELEVENLABS_ASR_USD_PER_HOUR is this engine's long-standing configured value, kept unchanged so cost figures
    #   stay comparable with earlier calls. ElevenLabs' public API pricing (elevenlabs.io/pricing/api) lists
    #   Scribe v2 Realtime at $0.22/hour; set this to your own plan's rate.
    elevenlabs_asr_usd_per_hour: float = 0.39
    # elevenlabs.io/pricing/api, Speech to Text table, "Scribe v3 Live, Scribe v2 Realtime" row, "Keyterm prompting
    # (per hour)": $0.080. (The same page's FAQ says $0.05, which matches the batch table, not realtime.)
    elevenlabs_asr_keyterms_usd_per_hour: float = 0.08
    # deepgram.com/pricing, Speech-to-text, Streaming, "Nova-3 Monolingual": $0.0048/min Pay as you go, shown as
    # promo pricing ("was $0.0077"); $0.0042 on Growth.
    deepgram_asr_usd_per_minute: float = 0.0048
    # deepgram.com/pricing, Speech-to-text add-ons, Streaming, "Keyterm Prompting": $0.0013/min Pay as you go
    # ($0.0011 on Growth), "billed on top of transcription".
    deepgram_asr_keyterms_usd_per_minute: float = 0.0013
    elevenlabs_tts_usd_per_1k_chars: dict[str, float] = Field(
        default_factory=lambda: {
            "eleven_flash_v2_5": 0.04,
            "eleven_multilingual_v2": 0.08,
            "eleven_v3": 0.08,
        }
    )
    # Bakbak publishes no list price: set your contracted rate, or TTS cost is left unpriced.
    bakbak_inr_per_1k_chars: float | None = None
    # Sarvam's pricing is plan-specific too: set your contracted rate, or TTS cost is left unpriced.
    sarvam_inr_per_1k_chars: float | None = None
    # Cartesia's pricing is plan-specific too: set your contracted rate, or TTS cost is left unpriced.
    cartesia_inr_per_1k_chars: float | None = None
    # Exotel per-minute rate from your plan; telephony cost is omitted when unset.
    exotel_inr_per_minute: float | None = None
    target_cost_per_connected_minute_inr: float = 3.0

    log_transcripts: bool = False

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _llm_provider_any_case(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("elevenlabs_tts_model_id", "elevenlabs_premium_model_id", mode="after")
    @classmethod
    def _no_eleven_v3(cls, value: str) -> str:
        return normalize_tts_model(value) or value

    @field_validator("openrouter_provider_routing", mode="after")
    @classmethod
    def _known_routing_keys(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        allowed = {"order", "only", "ignore", "allow_fallbacks", "sort", "quantizations", "require_parameters"}
        for model, routing in value.items():
            unknown = set(routing) - allowed
            if unknown:
                raise ValueError(
                    f"OPENROUTER_PROVIDER_ROUTING[{model!r}] has unknown keys {sorted(unknown)}; "
                    f"allowed: {sorted(allowed)}"
                )
        return value

    @model_validator(mode="after")
    def _check_llm_provider(self) -> Self:
        if self.llm_provider != "openrouter":
            raise ValueError("OpenRouter is the only supported LLM gateway: set LLM_PROVIDER=openrouter (or unset it)")
        if self.openrouter_api_key is None:
            raise ValueError("OPENROUTER_API_KEY is required")
        if not self.openrouter_model:
            raise ValueError("OPENROUTER_MODEL is required")
        if self.llm_fallback_model is not None and not self.llm_fallback_model.strip():
            self.llm_fallback_model = None
        return self

    @property
    def primary_llm_model(self) -> str:
        """Model used when an agent doesn't set llm_model: the primary provider's."""
        return self.llm_model_for(self.llm_provider)

    def llm_model_for(self, provider: LLMProvider) -> str:
        """The default model of one LLM provider, whatever its role."""
        return self.groq_model if provider == "groq" else (self.openrouter_model or "")

    def llm_credentials_present(self, provider: LLMProvider) -> bool:
        return (self.groq_api_key if provider == "groq" else self.openrouter_api_key) is not None

    # Campaign dispatch from the Mona dashboard. The same value must be the dashboard's
    # VOICE_ENGINE_WEBHOOK_SECRET; without it dispatches are rejected because results could not be reported.
    dashboard_webhook_secret: SecretStr | None = None
    # Where finished inbound calls are reported (the dashboard's /api/webhooks/voice-engine). Inbound calls
    # belong to no dispatch job that could carry a URL. Unset = inbound calls are not reported.
    dashboard_webhook_url: str | None = None
    # A report that still cannot be delivered after this many attempts is given up on (and kept for inspection).
    webhook_max_attempts: int = Field(12, ge=1)
    dispatcher_poll_seconds: float = Field(2.0, gt=0)

    # Slots kept free for inbound calls: outbound and campaign calls may use only
    # MAX_CONCURRENT_CALLS - INBOUND_RESERVED_CALLS in total. 0 keeps today's behaviour.
    inbound_reserved_calls: int = Field(0, ge=0)
    # Answer calls to numbers with no published route with the engine-wide default agent (an agent with
    # is_inbound_default and no client_id). Turn off once every number is routed from the dashboard.
    inbound_legacy_default_enabled: bool = False
    # When the stream's `to` matches no route, read Exotel's own record of the call (read-only, the account's
    # credentials) and try the ExoPhone that was dialled. Exotel's stream `to` is not always that number.
    exotel_resolve_called_number: bool = True
    exotel_lookup_timeout_seconds: float = Field(3.0, gt=0, le=10)

    # Stage of the engine's own tenant validation (app/tenants.py): "log_only" never blocks a
    # request over an unrecognised/suspended client_id, only logs it; "enforcing" rejects it.
    # Flip only after Mona has backfilled and is keeping every existing tenant synced (PUT /tenants).
    tenant_validation_mode: Literal["log_only", "enforcing"] = "log_only"

    @model_validator(mode="after")
    def _check_webhook_url(self) -> Self:
        if self.dashboard_webhook_url is not None and not self.dashboard_webhook_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("DASHBOARD_WEBHOOK_URL must be an http(s) URL")
        return self

    @property
    def inbound_report_url(self) -> str | None:
        """Inbound calls are reported only when both the destination and the signing secret are configured."""
        return self.dashboard_webhook_url if self.dashboard_webhook_secret is not None else None

    def webhook_configuration_warnings(self) -> list[str]:
        """Actionable startup warnings for a half-configured or missing dashboard webhook setup.

        Neither half is required to start the engine (a fresh install legitimately has neither yet, and
        POST /calls and /calls/test need no webhook at all), so these are warnings, not startup errors.
        """
        warnings: list[str] = []
        if self.enable_outbound_calls and self.dashboard_webhook_secret is None:
            warnings.append(
                "ENABLE_OUTBOUND_CALLS is true but DASHBOARD_WEBHOOK_SECRET is not set: every campaign "
                "dispatch will be rejected (POST /calls and /calls/test are unaffected; they need no "
                "webhook secret). Set DASHBOARD_WEBHOOK_SECRET to the same value as the dashboard's "
                "VOICE_ENGINE_WEBHOOK_SECRET."
            )
        if self.dashboard_webhook_url is not None and self.dashboard_webhook_secret is None:
            warnings.append(
                "DASHBOARD_WEBHOOK_URL is set but DASHBOARD_WEBHOOK_SECRET is not: finished inbound calls "
                "will never be reported to the dashboard (inbound_report_url is None without it)."
            )
        if self.dashboard_webhook_secret is not None and self.dashboard_webhook_url is None:
            warnings.append(
                "DASHBOARD_WEBHOOK_SECRET is set but DASHBOARD_WEBHOOK_URL is not: finished inbound calls "
                "will never be reported to the dashboard. Campaign dispatch is unaffected — its webhook "
                "URL comes from each dispatch request, not from this setting."
            )
        return warnings

    @model_validator(mode="after")
    def _check_inbound_reserve(self) -> Self:
        if self.inbound_reserved_calls > self.max_concurrent_calls:
            raise ValueError("INBOUND_RESERVED_CALLS cannot exceed MAX_CONCURRENT_CALLS")
        return self

    @model_validator(mode="after")
    def _check_silence_nudge(self) -> Self:
        if self.session_silence_nudge_seconds >= self.session_idle_timeout_seconds:
            raise ValueError("SESSION_SILENCE_NUDGE_SECONDS must be less than SESSION_IDLE_TIMEOUT_SECONDS")
        return self

    def tts_credentials_present(self, provider: TTSProvider) -> bool:
        """Whether the given provider's own credentials are configured, regardless of its role."""
        if provider == "bakbak":
            return self.bakbak_api_key is not None and bool(self.bakbak_voices)
        if provider in ("elevenlabs_premium", "elevenlabs_standard"):
            return bool(self.elevenlabs_tts_voice_id)
        if provider == "sarvam":
            return self.sarvam_api_key is not None
        if provider == "cartesia":
            return self.cartesia_api_key is not None and bool(self.cartesia_tts_voices)
        return self.deepgram_api_key is not None  # deepgram_aura

    @model_validator(mode="after")
    def _check_tts_provider(self) -> Self:
        # Only the primary must be usable at startup; an unusable fallback is simply not built (see main.py),
        # exactly like the existing LLM primary/fallback pattern.
        if self.tts_fallback_provider == self.tts_provider:
            raise ValueError("TTS_FALLBACK_PROVIDER must differ from TTS_PROVIDER")
        if not self.tts_credentials_present(self.tts_provider):
            raise ValueError(f"TTS_PROVIDER={self.tts_provider} is missing its required credentials")
        return self

    @model_validator(mode="after")
    def _check_asr_provider(self) -> Self:
        if self.asr_fallback_provider == self.asr_provider:
            raise ValueError("ASR_FALLBACK_PROVIDER must differ from ASR_PROVIDER")
        if self.asr_provider == "deepgram_nova3" and self.deepgram_api_key is None:
            raise ValueError("ASR_PROVIDER=deepgram_nova3 requires DEEPGRAM_API_KEY")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
