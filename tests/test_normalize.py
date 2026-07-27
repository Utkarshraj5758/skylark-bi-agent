import os
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.normalize import (
    parse_date,
    normalize_currency,
    normalize_category,
    normalize_board,
    data_quality_report,
    resolve_column,
    DEAL_COLUMN_ALIASES,
    WORK_ORDER_COLUMN_ALIASES,
)


# --- parse_date --------------------------------------------------------------

def test_parse_date_us_slash_format():
    assert parse_date("01/13/2024") == date(2024, 1, 13)


def test_parse_date_day_first_dash_format():
    assert parse_date("13-01-24") == date(2024, 1, 13)


def test_parse_date_empty_string_is_null():
    assert parse_date("") is None


def test_parse_date_none_is_null():
    assert parse_date(None) is None


def test_parse_date_unparseable_is_tagged_not_dropped():
    result = parse_date("not a real date")
    assert result == "UNPARSEABLE:not a real date"


def test_parse_date_js_tostring_format_with_tz_descriptor():
    # The actual format Monday returns — the old parser tagged every one of
    # these UNPARSEABLE, silently zeroing out all date-based analysis.
    assert parse_date(
        "Thu Feb 26 2026 00:00:00 GMT+0000 (Coordinated Universal Time)"
    ) == date(2026, 2, 26)
    assert parse_date(
        "Fri Dec 26 2025 00:00:00 GMT+0000 (Coordinated Universal Time)"
    ) == date(2025, 12, 26)


def test_parse_date_js_tostring_only_parenthetical_stripped_is_not_over_greedy():
    # Stripping the trailing "(...)" must not eat legitimate content.
    assert parse_date("2024-01-13 (note)") == date(2024, 1, 13)


# --- normalize_currency -------------------------------------------------------

def test_normalize_currency_dollar_with_commas():
    assert normalize_currency("$1,234.56") == 1234.56


def test_normalize_currency_rupee_symbol():
    assert normalize_currency("₹50000") == 50000.0


def test_normalize_currency_usd_code_and_whitespace():
    assert normalize_currency("USD 200") == 200.0


def test_normalize_currency_plain_masked_value():
    # Real "Masked Deal value" cells are bare numeric strings.
    assert normalize_currency("489360") == 489360.0
    assert normalize_currency("264398.08") == 264398.08


def test_normalize_currency_empty_string_is_null():
    assert normalize_currency("") is None


def test_normalize_currency_none_is_null():
    assert normalize_currency(None) is None


def test_normalize_currency_garbage_is_flagged_null():
    assert normalize_currency("abc") is None


# --- normalize_category --------------------------------------------------------

def test_normalize_category_exact_match_case_insensitive():
    assert normalize_category("mining", "sector") == "Mining"


def test_normalize_category_real_stage_values_are_preserved_exactly():
    # Regression: the old generic vocabulary fuzzy-collapsed distinct stages
    # ("A. Lead Generated" and "B. Sales Qualified Leads" both -> "Lead").
    # With the real vocabulary each maps to itself and none collapse.
    assert normalize_category("A. Lead Generated", "deal stage") == "A. Lead Generated"
    assert normalize_category("B. Sales Qualified Leads", "deal stage") == "B. Sales Qualified Leads"
    assert normalize_category("E. Proposal/Commercials Sent", "deal stage") == "E. Proposal/Commercials Sent"


def test_normalize_category_distinct_stages_do_not_merge():
    a = normalize_category("A. Lead Generated", "deal stage")
    b = normalize_category("B. Sales Qualified Leads", "deal stage")
    assert a != b


def test_normalize_category_leaked_header_row_is_nulled():
    # A cell whose value equals its column title is an imported header row.
    assert normalize_category("Deal Stage", "deal stage") is None
    assert normalize_category("Sector/service", "sector/service") is None


def test_normalize_category_empty_string_is_null():
    assert normalize_category("", "sector") is None


def test_normalize_category_none_is_null():
    assert normalize_category(None, "sector") is None


def test_normalize_category_fuzzy_corrects_real_typo():
    # Fuzzy matching still repairs genuine typos of a real value...
    assert normalize_category("Renewabls", "sector") == "Renewables"
    assert normalize_category("Minning", "sector") == "Mining"


def test_normalize_category_below_threshold_passes_through_unmatched():
    # ...but unrelated text below threshold is preserved, never force-mapped.
    assert normalize_category("banana", "sector") == "banana"


def test_normalize_category_unknown_column_passes_through():
    assert normalize_category("whatever", "notes") == "whatever"


def test_normalize_category_logs_exact_and_unmatched():
    log = []
    normalize_category("Mining", "sector", log=log)
    normalize_category("banana", "sector", log=log)

    methods = [entry["method"] for entry in log]
    assert methods == ["exact", "unmatched"]
    assert log[0]["normalized"] == "Mining"


# --- resolve_column ------------------------------------------------------------

def _decoy_deal_df():
    # Mirrors the real board shape: an empty decoy "Deal Value"/"Stage" column
    # alongside the populated real columns.
    return pd.DataFrame(
        [
            {"Name": "Naruto", "Deal Value": None, "Masked Deal value": 489360.0,
             "Stage": None, "Deal Stage": "A. Lead Generated"},
            {"Name": "Sasuke", "Deal Value": None, "Masked Deal value": 17616960.0,
             "Stage": None, "Deal Stage": "B. Sales Qualified Leads"},
        ]
    )


def test_resolve_column_prefers_populated_real_column_over_empty_decoy():
    df = _decoy_deal_df()
    assert resolve_column(df, DEAL_COLUMN_ALIASES["value"]) == "Masked Deal value"
    assert resolve_column(df, DEAL_COLUMN_ALIASES["stage"]) == "Deal Stage"


def test_resolve_column_keyword_fallback_when_no_alias_present():
    df = pd.DataFrame([{"Custom Amount": 5.0}])
    assert resolve_column(df, ["Nonexistent"], keyword_fallback=("amount",)) == "Custom Amount"


def test_resolve_column_empty_df_returns_none():
    assert resolve_column(pd.DataFrame(), DEAL_COLUMN_ALIASES["value"]) is None


def test_work_order_status_alias_resolves_to_execution_status():
    df = pd.DataFrame(
        [
            {"Status": None, "Execution Status": "Completed"},
            {"Status": None, "Execution Status": "Ongoing"},
        ]
    )
    assert resolve_column(df, WORK_ORDER_COLUMN_ALIASES["status"]) == "Execution Status"


# --- normalize_board ------------------------------------------------------------

RAW_ROWS = [
    {
        "Name": "Deal A",
        "Deal Date": "01/13/2024",
        "Deal Value": "$1,234.56",
        "Sector": "mining",
    },
    {
        "Name": "Deal B",
        "Deal Date": "Fri Dec 26 2025 00:00:00 GMT+0000 (Coordinated Universal Time)",
        "Deal Value": "₹50000",
        "Sector": "MINING",
    },
    {
        "Name": "Deal C",
        "Deal Date": "",
        "Deal Value": None,
        "Sector": "",
    },
    {
        "Name": "Deal D",
        "Deal Date": "not a real date",
        "Deal Value": "abc",
        "Sector": "banana",
    },
]


def test_normalize_board_returns_dataframe_with_expected_values():
    df = normalize_board(RAW_ROWS)

    assert list(df["Deal Date"]) == [
        date(2024, 1, 13),
        date(2025, 12, 26),
        None,
        "UNPARSEABLE:not a real date",
    ]
    deal_values = list(df["Deal Value"])
    assert deal_values[:2] == [1234.56, 50000.0]
    assert pd.isna(deal_values[2]) and pd.isna(deal_values[3])
    assert list(df["Sector"]) == ["Mining", "Mining", None, "banana"]
    assert list(df["Name"]) == ["Deal A", "Deal B", "Deal C", "Deal D"]


def test_normalize_board_attaches_normalization_log():
    df = normalize_board(RAW_ROWS)
    log = df.attrs["normalization_log"]

    methods = [entry["method"] for entry in log]
    assert "exact" in methods
    assert "unmatched" in methods


# --- data_quality_report ---------------------------------------------------------

def test_data_quality_report_counts_nulls_and_unparseable_dates():
    df = normalize_board(RAW_ROWS)
    report = data_quality_report(df)

    assert report["row_count"] == 4
    assert report["unparseable_date_count"] == 1

    # Deal Value is null for 2 of 4 rows -> 50%
    assert report["null_pct_by_column"]["Deal Value"] == 50.0
    # Sector is null (empty string) for 1 of 4 rows -> 25%
    assert report["null_pct_by_column"]["Sector"] == 25.0


def test_data_quality_report_moves_fully_empty_columns_out_of_null_pct():
    rows = [
        {"Name": "A", "Masked Deal value": "100", "Deal Value": "", "Stage": ""},
        {"Name": "B", "Masked Deal value": "200", "Deal Value": "", "Stage": ""},
    ]
    report = data_quality_report(normalize_board(rows))
    # Empty decoys are reported separately, not as scary "100% null" caveats.
    assert set(report["empty_columns"]) == {"Deal Value", "Stage"}
    assert "Deal Value" not in report["null_pct_by_column"]
    assert "Masked Deal value" in report["null_pct_by_column"]


def test_data_quality_report_empty_dataframe():
    df = normalize_board([])
    report = data_quality_report(df)

    assert report["row_count"] == 0
    assert report["unparseable_date_count"] == 0
    assert report["fuzzy_normalized_count"] == 0
