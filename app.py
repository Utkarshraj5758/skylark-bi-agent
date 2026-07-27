"""Skylark BI Agent — Streamlit chat UI.

Fetches Deals and Work Orders from Monday.com, normalizes them, and lets
the user chat with the data (or ask for a leadership brief).
"""

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

import config
from src.agent import answer_query
from src.leadership import generate_brief
from src.monday_client import fetch_board
from src.normalize import data_quality_report, normalize_board

st.set_page_config(page_title="Skylark BI Agent", page_icon="📊", layout="wide")

BRIEF_TRIGGERS = ("leadership brief", "generate brief")

BOARDS = {
    "deals": {"id": config.BOARD_ID_DEALS, "label": "Deals"},
    "workorders": {"id": config.BOARD_ID_WORK_ORDERS, "label": "Work Orders"},
}


@st.cache_data(ttl=300, show_spinner=False)
def _load_board_cached(board_id, token):
    """Fetch + normalize one board. Cached 5 min so the fetch timestamp
    only advances when this actually re-runs, not on every rerun."""
    rows, board_name = fetch_board(board_id, token)
    df = normalize_board(rows)
    quality = data_quality_report(df)
    fetched_at = datetime.now(timezone.utc)
    return df, board_name, quality, fetched_at


def load_all_data():
    """Load both boards independently — one board failing must not take
    down the other or crash the app."""
    result = {}

    try:
        token = config.get_monday_api_key()
    except RuntimeError as exc:
        for key, meta in BOARDS.items():
            result[key] = {
                "df": pd.DataFrame(),
                "board_name": meta["label"],
                "quality": {},
                "fetched_at": None,
                "error": str(exc),
            }
        return result

    for key, meta in BOARDS.items():
        try:
            df, board_name, quality, fetched_at = _load_board_cached(meta["id"], token)
            result[key] = {
                "df": df,
                "board_name": board_name,
                "quality": quality,
                "fetched_at": fetched_at,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - surface any fetch/GraphQL/network failure
            result[key] = {
                "df": pd.DataFrame(),
                "board_name": meta["label"],
                "quality": {},
                "fetched_at": None,
                "error": str(exc),
            }

    return result


def render_sidebar(board_data):
    st.sidebar.header("Data Quality")

    for key, meta in BOARDS.items():
        data = board_data[key]
        st.sidebar.subheader(meta["label"])

        if data["error"]:
            st.sidebar.error(f"Fetch failed: {data['error']}")
            continue

        quality = data["quality"]
        row_count = quality.get("row_count", len(data["df"]))
        st.sidebar.caption(f"Board: {data['board_name']} — {row_count} rows")

        if data["fetched_at"]:
            fetched_str = data["fetched_at"].strftime("%Y-%m-%d %H:%M:%S UTC")
            st.sidebar.caption(f"Data last fetched: {fetched_str}")

        null_pct = quality.get("null_pct_by_column") or {}
        if null_pct:
            null_df = pd.DataFrame(
                {"null %": null_pct.values()}, index=list(null_pct.keys())
            )
            st.sidebar.dataframe(null_df, use_container_width=True)

        unparseable = quality.get("unparseable_date_count", 0)
        fuzzy = quality.get("fuzzy_normalized_count", 0)
        st.sidebar.caption(f"Unparseable dates: {unparseable} · Fuzzy-normalized values: {fuzzy}")

        empty_columns = quality.get("empty_columns") or []
        if empty_columns:
            st.sidebar.caption(f"Empty/unused columns ({len(empty_columns)}): {', '.join(empty_columns)}")

    st.sidebar.divider()
    if st.sidebar.button("Refresh data", use_container_width=True):
        _load_board_cached.clear()
        st.rerun()


def build_combined_quality_report(board_data):
    return {
        "deals": board_data["deals"]["quality"],
        "work_orders": board_data["workorders"]["quality"],
    }


def handle_user_message(prompt, board_data):
    combined_quality = build_combined_quality_report(board_data)
    deals_df = board_data["deals"]["df"]
    workorders_df = board_data["workorders"]["df"]

    is_brief_request = any(trigger in prompt.lower() for trigger in BRIEF_TRIGGERS)

    try:
        if is_brief_request:
            with st.spinner("Generating leadership brief..."):
                return generate_brief(deals_df, workorders_df, combined_quality)
        else:
            with st.spinner("Thinking..."):
                return answer_query(prompt, deals_df, workorders_df, combined_quality)
    except Exception as exc:  # noqa: BLE001 - never let an LLM/API failure crash the app
        message = str(exc)
        lowered = message.lower()
        if "429" in message or "rate limit" in lowered or "rate_limit" in lowered:
            st.warning(
                "⏳ The language model's free-tier usage limit was reached. This is a "
                "hosting quota, not a data problem — please wait a minute and try again, "
                "or ask one question at a time. (Your Monday data loaded fine — see the "
                "sidebar.)"
            )
        else:
            st.error("Something went wrong answering that — see technical details below.")
        with st.expander("Technical details"):
            st.code(message)
        return None


def main():
    st.title("📊 Skylark BI Agent")

    with st.spinner("Fetching latest data from Monday.com..."):
        board_data = load_all_data()

    render_sidebar(board_data)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about deals or work orders, or request a leadership brief...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response = handle_user_message(prompt, board_data)
            if response:
                st.markdown(response)

        if response:
            st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
