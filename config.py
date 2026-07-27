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

# --- Groq (OpenAI-compatible API) ------------------------------------------
GROQ_MODEL = "llama-3.3-70b-versatile"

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


def get_monday_api_key() -> str:
    return _get_secret("MONDAY_API_KEY")


def get_groq_api_key() -> str:
    return _get_secret("GROQ_API_KEY")
