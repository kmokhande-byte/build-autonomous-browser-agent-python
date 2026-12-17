from __future__ import annotations

import json
from typing import Any, Sequence

import pytest

from src.brain import Brain, BrainConfig, BrainError
from tests.support import make_observation


def _ollama_reply(payload: dict[str, Any]) -> dict[str, Any]:
    content = json.dumps(payload)
    return {
        "message": {"content": content},
        "prompt_eval_count": 11,
        "eval_count": 7,
    }


def _anthropic_reply(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload)}],
        "usage": {"input_tokens": 13, "output_tokens": 5},
    }


CLICK_REPLY = {"thought": "click", "action": "click", "element_id": 1}
DONE_REPLY = {"thought": "done", "action": "done", "final_answer": "ok"}


def _make_brain(
    *,
    max_retries: int = 2,
    backoff: float = 0.0,
    fallbacks: Sequence[BrainConfig] = (),
) -> Brain:
    config = BrainConfig(
        provider="ollama",
        model="test-model",
        base_url="http://127.0.0.1:11434",
        include_screenshot=False,
        max_retries=max_retries,
        retry_backoff_sec=backoff,
        retry_backoff_max_sec=0.1,
    )
    return Brain(config, allowed_domains=["example.com"], fallbacks=fallbacks)


@pytest.mark.asyncio
async def test_retryable_errors_are_retried_with_backoff_then_succeed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    brain = _make_brain(max_retries=2, backoff=0.01)
    calls = 0

    async def fake_post(
        url: str, payload: dict[str, Any], headers: dict[str, str], *, provider: str | None = None
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise BrainError("temporary 503", retryable=True, status_code=503)
        return _ollama_reply(CLICK_REPLY)

    monkeypatch.setattr(brain, "_post", fake_post)
    decision = await brain.decide("goal", make_observation())

    assert decision.action == "click"
    assert calls == 3
    assert len(brain._backoff_delays) == 2
    assert all(0 < delay <= 0.1 for delay in brain._backoff_delays)
    assert brain.active_config is brain.config
    assert brain.failover_events == []


@pytest.mark.asyncio
async def test_non_retryable_error_skips_retries_and_fails_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = BrainConfig(
        provider="anthropic",
        model="claude-test",
        api_key="test-key",
        base_url="https://api.anthropic.com",
        include_screenshot=False,
        max_retries=2,
    )
    brain = _make_brain(max_retries=3, fallbacks=[fallback])
    providers: list[str] = []

    async def fake_post(
        url: str, payload: dict[str, Any], headers: dict[str, str], *, provider: str | None = None
    ) -> dict[str, Any]:
        providers.append(provider or "")
        if provider == "ollama":
            raise BrainError("primary 401", retryable=False, status_code=401)
        return _anthropic_reply(DONE_REPLY)

    monkeypatch.setattr(brain, "_post", fake_post)
    decision = await brain.decide("goal", make_observation())

    assert decision.action == "done"
    assert providers == ["ollama", "anthropic"]
    assert brain.active_config is fallback
    assert brain.failover_events and "ollama->anthropic" in brain.failover_events[0]
    assert brain._backoff_delays == []


@pytest.mark.asyncio
async def test_primary_exhausts_retries_before_failing_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = BrainConfig(
        provider="anthropic",
        model="claude-test",
        api_key="test-key",
        include_screenshot=False,
        max_retries=1,
    )
    brain = _make_brain(max_retries=2, fallbacks=[fallback])
    providers: list[str] = []

    async def fake_post(
        url: str, payload: dict[str, Any], headers: dict[str, str], *, provider: str | None = None
    ) -> dict[str, Any]:
        providers.append(provider or "")
        if provider == "ollama":
            raise BrainError("primary timeout", retryable=True)
        if providers.count("anthropic") == 1:
            raise BrainError("fallback 429", retryable=True, status_code=429)
        return _anthropic_reply(CLICK_REPLY)

    monkeypatch.setattr(brain, "_post", fake_post)
    decision = await brain.decide("goal", make_observation())

    assert decision.action == "click"
    assert providers == ["ollama", "ollama", "ollama", "anthropic", "anthropic"]
    assert brain.active_config is fallback


@pytest.mark.asyncio
async def test_all_candidates_failing_raises_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = BrainConfig(
        provider="anthropic",
        model="claude-test",
        api_key="test-key",
        include_screenshot=False,
        max_retries=0,
    )
    brain = _make_brain(max_retries=1, fallbacks=[fallback])

    async def fake_post(
        url: str, payload: dict[str, Any], headers: dict[str, str], *, provider: str | None = None
    ) -> dict[str, Any]:
        raise BrainError(f"{provider} down", retryable=True)

    monkeypatch.setattr(brain, "_post", fake_post)
    with pytest.raises(BrainError, match="anthropic down"):
        await brain.decide("goal", make_observation())
    assert len(brain.failover_events) == 1


def test_fallback_configs_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_LLM_FALLBACK_PROVIDERS", "ollama, anthropic, anthropic")
    monkeypatch.setenv("AGENT_LLM_MAX_RETRIES", "4")
    monkeypatch.setenv("AGENT_LLM_RETRY_BACKOFF_SEC", "0.25")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-test")

    fallbacks = BrainConfig.fallback_configs_from_env("ollama")

    assert [cfg.provider for cfg in fallbacks] == ["anthropic"]
    assert fallbacks[0].model == "claude-test"
    assert fallbacks[0].max_retries == 4
    assert fallbacks[0].retry_backoff_sec == 0.25
