"""OpenRouter request body: seed and per-model provider pinning are opt-in and change nothing by default."""

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.chat_completions import ChatCompletionsLLM
from tests.fakes import make_settings


def llm(**kwargs) -> ChatCompletionsLLM:
    return ChatCompletionsLLM(
        httpx.AsyncClient(), name="OpenRouter", api_key="k", base_url="https://x/api/v1", max_tokens=100,
        temperature=0.2, timeout_ms=1000, max_retries=0, **kwargs,
    )


def test_default_body_has_no_seed_and_no_provider_key():
    body = llm()._body([{"role": "user", "content": "hi"}], "m/a", stream=True, max_tokens=100)
    assert "seed" not in body and "provider" not in body and body["temperature"] == 0.2


def test_seed_is_sent_when_set():
    assert llm(seed=7)._body([], "m/a", stream=True, max_tokens=10)["seed"] == 7
    assert llm(seed=0)._body([], "m/a", stream=True, max_tokens=10)["seed"] == 0


def test_provider_routing_applies_only_to_its_own_model():
    routing = {"m/a": {"order": ["vertex"], "allow_fallbacks": False}}
    client = llm(provider_routing=routing)
    assert client._body([], "m/a", stream=True, max_tokens=10)["provider"] == routing["m/a"]
    # the fallback model keeps OpenRouter's own routing
    assert "provider" not in client._body([], "m/b", stream=False, max_tokens=10)


def settings(**env) -> Settings:
    return make_settings(**env)


def test_settings_default_temperature_is_low_and_routing_empty():
    s = settings()
    assert s.openrouter_temperature == 0.2 and s.openrouter_seed is None and s.openrouter_provider_routing == {}


def test_settings_reject_unknown_routing_keys():
    with pytest.raises(ValidationError, match="unknown keys"):
        settings(openrouter_provider_routing={"m/a": {"orderr": ["x"]}})
    assert settings(openrouter_provider_routing={"m/a": {"order": ["x"]}}).openrouter_provider_routing
