"""LLM provider abstraction with automatic fallback.

Exposes a single `chat()` entry point that both the query agent and the
leadership-brief generator use. Gemini is the default primary provider (its
free tier has a far larger daily budget than Groq's); if the primary call
fails — most importantly on a rate-limit / quota error — it transparently
falls back to the other configured provider so a single provider's daily cap
never takes the app down mid-evaluation.

Both providers are called through OpenAI-compatible chat-completions APIs, so
the request/response shapes are identical and `chat()` always returns the
assistant's text as a plain string.
"""

import config

# Providers whose SDK/HTTP client is built lazily and cached, so importing this
# module never requires any key to be present.
_clients = {}


def _gemini_client():
    if "gemini" not in _clients:
        from openai import OpenAI

        _clients["gemini"] = OpenAI(
            api_key=config.get_gemini_api_key(),
            base_url=config.GEMINI_API_URL,
        )
    return _clients["gemini"]


def _groq_client():
    if "groq" not in _clients:
        from groq import Groq

        _clients["groq"] = Groq(api_key=config.get_groq_api_key())
    return _clients["groq"]


def _call_gemini(system_prompt, user_content, max_tokens, temperature):
    response = _gemini_client().chat.completions.create(
        model=config.GEMINI_MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    return response.choices[0].message.content


def _call_groq(system_prompt, user_content, max_tokens, temperature):
    response = _groq_client().chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    return response.choices[0].message.content


_CALLERS = {"gemini": _call_gemini, "groq": _call_groq}


def _available(provider) -> bool:
    """Whether the given provider has a key configured."""
    if provider == "gemini":
        return config.get_gemini_api_key_optional() is not None
    if provider == "groq":
        return config.get_groq_api_key_optional() is not None
    return False


def _provider_order():
    """Primary provider first, then the other as fallback — but only providers
    that actually have a key configured."""
    primary = config.get_llm_provider()
    ordered = [primary] + [p for p in ("gemini", "groq") if p != primary]
    return [p for p in ordered if p in _CALLERS and _available(p)]


def chat(system_prompt, user_content, max_tokens=1024, temperature=0):
    """Send one system+user turn and return the assistant's text.

    Tries the primary provider, then falls back to the next configured one on
    a rate-limit error (and, defensively, on other transient failures). Raises
    the last error only if every configured provider fails, so the caller's
    error handler can surface a single meaningful message.
    """
    providers = _provider_order()
    if not providers:
        raise RuntimeError(
            "No LLM provider configured. Add GEMINI_API_KEY and/or GROQ_API_KEY "
            "to your secrets."
        )

    for i, provider in enumerate(providers):
        is_last = i == len(providers) - 1
        try:
            return _CALLERS[provider](system_prompt, user_content, max_tokens, temperature)
        except Exception:  # noqa: BLE001
            # A rate limit (or any transient failure) on a non-final provider
            # falls through to the next; the final provider's error propagates
            # to the caller's handler.
            if is_last:
                raise
