"""Central configuration for the Skylark BI Agent.

Secrets are read from st.secrets at runtime (populated from
.streamlit/secrets.toml locally, or from the Streamlit Community Cloud
secrets manager when deployed). Never hardcode credentials here.
"""

import streamlit as st

# --- Monday.com board IDs -----------------------------------------------
BOARD_ID_WORK_ORDERS = 5030218407
BOARD_ID_DEALS = 5030218208

# --- Monday.com GraphQL API ----------------------------------------------
MONDAY_API_URL = "https://api.monday.com/v2"
MONDAY_API_VERSION = "2024-10"

# --- LLM providers ---------------------------------------------------------
# Primary provider; falls back to the other automatically on rate-limit/
# failure. Override with the LLM_PROVIDER secret ("gemini" or "groq").
# Default is Groq: it has a working free tier everywhere, whereas Gemini's
# free tier is region-restricted (returns quota limit 0 where unavailable).
# Set LLM_PROVIDER="gemini" only if your Google account has free-tier quota.
DEFAULT_LLM_PROVIDER = "groq"

# Groq (OpenAI-compatible API)
GROQ_MODEL = "llama-3.3-70b-versatile"

# Google Gemini via its OpenAI-compatible endpoint. Free-tier quota varies by
# model and account/region (some models return limit 0), so the model is
# overridable via a GEMINI_MODEL secret without a code change.
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def get_llm_provider() -> str:
    """Selected primary provider, lowercased. Defaults to Gemini."""
    try:
        return str(st.secrets["LLM_PROVIDER"]).strip().lower()
    except (KeyError, FileNotFoundError):
        return DEFAULT_LLM_PROVIDER


def get_gemini_model() -> str:
    try:
        return str(st.secrets["GEMINI_MODEL"]).strip()
    except (KeyError, FileNotFoundError):
        return DEFAULT_GEMINI_MODEL

# --- Networking / resilience ----------------------------------------------
REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


def _get_secret(key: str) -> str:
    try:
        return st.secrets[key]
    except (KeyError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"Missing required secret '{key}'. Add it to .streamlit/secrets.toml "
            "locally, or to the app's secrets in Streamlit Community Cloud."
        ) from exc


def _get_secret_optional(key: str):
    """Return a secret if present, else None (no exception)."""
    try:
        return st.secrets[key]
    except (KeyError, FileNotFoundError):
        return None


def get_monday_api_key() -> str:
    return _get_secret("MONDAY_API_KEY")


def get_groq_api_key() -> str:
    return _get_secret("GROQ_API_KEY")


def get_groq_api_key_optional():
    return _get_secret_optional("GROQ_API_KEY")


def get_gemini_api_key() -> str:
    return _get_secret("GEMINI_API_KEY")


def get_gemini_api_key_optional():
    return _get_secret_optional("GEMINI_API_KEY")
