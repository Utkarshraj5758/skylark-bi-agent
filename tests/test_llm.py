import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from src import llm


@pytest.fixture(autouse=True)
def reset_clients():
    llm._clients.clear()
    yield
    llm._clients.clear()


def _patch(monkeypatch, *, provider, gemini_key, groq_key, gemini_fn=None, groq_fn=None):
    import config

    monkeypatch.setattr(config, "get_llm_provider", lambda: provider)
    monkeypatch.setattr(config, "get_gemini_api_key_optional", lambda: gemini_key)
    monkeypatch.setattr(config, "get_groq_api_key_optional", lambda: groq_key)
    calls = []

    def _make(name, fn):
        def caller(system_prompt, user_content, max_tokens, temperature):
            calls.append(name)
            if fn is None:
                return f"{name}-response"
            return fn()

        return caller

    monkeypatch.setitem(llm._CALLERS, "gemini", _make("gemini", gemini_fn))
    monkeypatch.setitem(llm._CALLERS, "groq", _make("groq", groq_fn))
    return calls


def test_uses_primary_provider_when_it_succeeds(monkeypatch):
    calls = _patch(monkeypatch, provider="gemini", gemini_key="g", groq_key="q")
    result = llm.chat("sys", "user")
    assert result == "gemini-response"
    assert calls == ["gemini"]


def test_falls_back_to_groq_on_gemini_rate_limit(monkeypatch):
    def boom():
        raise RuntimeError("Error code: 429 - rate_limit_exceeded")

    calls = _patch(
        monkeypatch, provider="gemini", gemini_key="g", groq_key="q", gemini_fn=boom
    )
    result = llm.chat("sys", "user")
    assert result == "groq-response"
    assert calls == ["gemini", "groq"]


def test_respects_groq_as_primary(monkeypatch):
    calls = _patch(monkeypatch, provider="groq", gemini_key="g", groq_key="q")
    result = llm.chat("sys", "user")
    assert result == "groq-response"
    assert calls == ["groq"]


def test_skips_provider_without_key(monkeypatch):
    # Gemini is primary but has no key -> should go straight to Groq.
    calls = _patch(monkeypatch, provider="gemini", gemini_key=None, groq_key="q")
    result = llm.chat("sys", "user")
    assert result == "groq-response"
    assert calls == ["groq"]


def test_raises_when_no_provider_configured(monkeypatch):
    _patch(monkeypatch, provider="gemini", gemini_key=None, groq_key=None)
    with pytest.raises(RuntimeError, match="No LLM provider configured"):
        llm.chat("sys", "user")


def test_last_provider_error_propagates(monkeypatch):
    def boom_gemini():
        raise RuntimeError("429 rate limit")

    def boom_groq():
        raise RuntimeError("groq is down")

    calls = _patch(
        monkeypatch,
        provider="gemini",
        gemini_key="g",
        groq_key="q",
        gemini_fn=boom_gemini,
        groq_fn=boom_groq,
    )
    with pytest.raises(RuntimeError, match="groq is down"):
        llm.chat("sys", "user")
    assert calls == ["gemini", "groq"]
