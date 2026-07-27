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


# --- normalize_currency -------------------------------------------------------

def test_normalize_currency_dollar_with_commas():
    assert normalize_currency("$1,234.56") == 1234.56


def test_normalize_currency_rupee_symbol():
    assert normalize_currency("₹50000") == 50000.0


def test_normalize_currency_usd_code_and_whitespace():
    assert normalize_currency("USD 200") == 200.0


def test_normalize_currency_empty_string_is_null():
    assert normalize_currency("") is None


def test_normalize_currency_none_is_null():
    assert normalize_currency(None) is None


def test_normalize_currency_garbage_is_flagged_null():
    assert normalize_currency("abc") is None


# --- normalize_category --------------------------------------------------------

def test_normalize_category_fuzzy_match_energy_sector():
    assert normalize_category("energy sector", "sector") == "Energy"


def test_normalize_category_exact_match_case_insensitive():
    assert normalize_category("ENERGY", "sector") == "Energy"


def test_normalize_category_empty_string_is_null():
    assert normalize_category("", "sector") is None


def test_normalize_category_none_is_null():
    assert normalize_category(None, "sector") is None


def test_normalize_category_below_threshold_passes_through_unmatched():
    assert normalize_category("banana", "sector") == "banana"


def test_normalize_category_unknown_column_passes_through():
    assert normalize_category("whatever", "notes") == "whatever"


def test_normalize_category_logs_exact_and_fuzzy_normalizations():
    log = []
    normalize_category("ENERGY", "sector", log=log)
    normalize_category("energy sector", "sector", log=log)
    normalize_category("banana", "sector", log=log)

    methods = [entry["method"] for entry in log]
    assert methods == ["exact", "fuzzy", "unmatched"]
    assert log[0]["normalized"] == "Energy"
    assert log[1]["normalized"] == "Energy"


# --- normalize_board ------------------------------------------------------------

RAW_ROWS = [
    {
        "Name": "Deal A",
        "Deal Date": "01/13/2024",
        "Deal Value": "$1,234.56",
        "Sector": "energy sector",
    },
    {
        "Name": "Deal B",
        "Deal Date": "13-01-24",
        "Deal Value": "₹50000",
        "Sector": "ENERGY",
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
        date(2024, 1, 13),
        None,
        "UNPARSEABLE:not a real date",
    ]
    deal_values = list(df["Deal Value"])
    assert deal_values[:2] == [1234.56, 50000.0]
    assert pd.isna(deal_values[2]) and pd.isna(deal_values[3])
    assert list(df["Sector"]) == ["Energy", "Energy", None, "banana"]
    assert list(df["Name"]) == ["Deal A", "Deal B", "Deal C", "Deal D"]


def test_normalize_board_attaches_normalization_log():
    df = normalize_board(RAW_ROWS)
    log = df.attrs["normalization_log"]

    methods = [entry["method"] for entry in log]
    assert "fuzzy" in methods
    assert "exact" in methods
    assert "unmatched" in methods


# --- data_quality_report ---------------------------------------------------------

def test_data_quality_report_counts_nulls_unparseable_dates_and_fuzzy_matches():
    df = normalize_board(RAW_ROWS)
    report = data_quality_report(df)

    assert report["row_count"] == 4
    assert report["unparseable_date_count"] == 1
    assert report["fuzzy_normalized_count"] == 1

    # Deal Value is null for 2 of 4 rows -> 50%
    assert report["null_pct_by_column"]["Deal Value"] == 50.0
    # Sector is null (empty string) for 1 of 4 rows -> 25%
    assert report["null_pct_by_column"]["Sector"] == 25.0


def test_data_quality_report_empty_dataframe():
    df = normalize_board([])
    report = data_quality_report(df)

    assert report["row_count"] == 0
    assert report["unparseable_date_count"] == 0
    assert report["fuzzy_normalized_count"] == 0
