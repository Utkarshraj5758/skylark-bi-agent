"""Normalization rules for messy Monday.com board data.

Every function is designed to degrade gracefully on dirty input: nothing
is silently dropped. Unparseable dates are tagged, uncoercible currency
values become null (and are counted in the data quality report), and
category values are matched against a canonical vocabulary — first
exactly, then fuzzily — with every normalization logged.
"""

from datetime import date, datetime

import pandas as pd
from dateutil import parser as date_parser
from rapidfuzz import fuzz, process, utils as rf_utils

# --- Dates -----------------------------------------------------------------

# Tried in order via strptime before falling back to dateutil's free-form
# parser. Ambiguous D/M vs M/D strings resolve to whichever explicit format
# matches first, which is why both "MM-DD-YY" and "DD-MM-YY" are listed.
DATE_FORMATS = [
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%m-%d-%Y",
    "%d-%m-%Y",
    "%m-%d-%y",
    "%d-%m-%y",
    "%Y/%m/%d",
    "%b %d, %Y",
    "%d %b %Y",
    "%B %d, %Y",
]


def parse_date(raw):
    """Parse a messy date string into a datetime.date.

    Returns None for missing input, or "UNPARSEABLE:<raw>" (never dropped)
    if no format — explicit or dateutil's free-form parser — succeeds.
    """
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if raw_str == "":
        return None

    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(raw_str, fmt).date()
        except ValueError:
            continue

    for dayfirst in (False, True):
        try:
            return date_parser.parse(raw_str, dayfirst=dayfirst).date()
        except (date_parser.ParserError, ValueError, OverflowError, TypeError):
            continue

    return f"UNPARSEABLE:{raw_str}"


# --- Currency ----------------------------------------------------------------

_CURRENCY_NOISE = ("$", "₹", "USD", "usd", ",", " ")


def normalize_currency(raw):
    """Strip currency symbols/codes/commas/whitespace and coerce to float.

    Returns None for missing or uncoercible input (a flagged null, counted
    via data_quality_report's null percentages).
    """
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if raw_str == "":
        return None

    cleaned = raw_str
    for token in _CURRENCY_NOISE:
        cleaned = cleaned.replace(token, "")
    cleaned = cleaned.strip()

    if cleaned in ("", "-", "."):
        return None

    try:
        return float(cleaned)
    except ValueError:
        return None


# --- Categories ---------------------------------------------------------------

CANONICAL_CATEGORIES = {
    "sector": [
        "Energy",
        "Technology",
        "Healthcare",
        "Finance",
        "Manufacturing",
        "Retail",
        "Real Estate",
        "Agriculture",
        "Construction",
    ],
    "stage": [
        "Lead",
        "Qualified",
        "Proposal",
        "Negotiation",
        "Closed Won",
        "Closed Lost",
    ],
    "status": [
        "Open",
        "In Progress",
        "Completed",
        "Cancelled",
        "On Hold",
    ],
}

FUZZY_THRESHOLD = 85


def _canonical_list_for_column(column_name):
    col = (column_name or "").lower()
    for key, values in CANONICAL_CATEGORIES.items():
        if key in col:
            return values
    return None


def normalize_category(raw, column_name="", log=None):
    """Map a messy category value onto its canonical form.

    Looks up the canonical vocabulary for sector/stage/status columns
    (matched by substring on `column_name`), tries an exact
    case-insensitive match, then falls back to rapidfuzz at an 85%
    threshold. Every normalization (exact, fuzzy, or unmatched) is
    appended to `log` when a list is provided.
    """
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if raw_str == "":
        return None

    canonical_list = _canonical_list_for_column(column_name)
    if not canonical_list:
        return raw_str

    for canonical in canonical_list:
        if raw_str.lower() == canonical.lower():
            if log is not None:
                log.append(
                    {
                        "column": column_name,
                        "raw": raw_str,
                        "normalized": canonical,
                        "method": "exact",
                        "score": 100,
                    }
                )
            return canonical

    match, score, _ = process.extractOne(
        raw_str, canonical_list, scorer=fuzz.WRatio, processor=rf_utils.default_process
    )

    if score >= FUZZY_THRESHOLD:
        if log is not None:
            log.append(
                {
                    "column": column_name,
                    "raw": raw_str,
                    "normalized": match,
                    "method": "fuzzy",
                    "score": score,
                }
            )
        return match

    if log is not None:
        log.append(
            {
                "column": column_name,
                "raw": raw_str,
                "normalized": raw_str,
                "method": "unmatched",
                "score": score,
            }
        )
    return raw_str


# --- Board-level normalization -------------------------------------------------

DATE_COLUMN_HINTS = ("date", "deadline", "due")
CURRENCY_COLUMN_HINTS = ("amount", "price", "cost", "value", "revenue", "budget", "currency")
CATEGORY_COLUMN_HINTS = ("sector", "stage", "status")


def normalize_board(raw_rows):
    """Apply date/currency/category normalization to a raw list of dicts.

    Column type is inferred from column-name keywords (Monday's raw
    export is just {column_title: text}, with no type metadata attached).
    Returns a pandas DataFrame; the per-value normalization log used by
    data_quality_report is attached via df.attrs["normalization_log"].
    """
    log = []
    cleaned_rows = []

    for row in raw_rows:
        cleaned = {}
        for col, val in row.items():
            col_lower = col.lower()
            if any(hint in col_lower for hint in DATE_COLUMN_HINTS):
                cleaned[col] = parse_date(val)
            elif any(hint in col_lower for hint in CURRENCY_COLUMN_HINTS):
                cleaned[col] = normalize_currency(val)
            elif any(hint in col_lower for hint in CATEGORY_COLUMN_HINTS):
                cleaned[col] = normalize_category(val, col_lower, log=log)
            else:
                cleaned[col] = val.strip() if isinstance(val, str) else val
        cleaned_rows.append(cleaned)

    df = pd.DataFrame(cleaned_rows)
    df.attrs["normalization_log"] = log
    return df


def data_quality_report(df):
    """Summarize data quality for a normalized DataFrame.

    Returns null % per column, a count of unparseable dates (values
    tagged "UNPARSEABLE:..."), and a count of values that required
    fuzzy (non-exact) category normalization.
    """
    total_rows = len(df)

    if total_rows == 0:
        null_pct_by_column = {col: 0.0 for col in df.columns}
    else:
        null_pct_by_column = (df.isna().sum() / total_rows * 100).round(2).to_dict()

    unparseable_date_count = sum(
        1
        for col in df.columns
        for value in df[col]
        if isinstance(value, str) and value.startswith("UNPARSEABLE:")
    )

    log = df.attrs.get("normalization_log", [])
    fuzzy_normalized_count = sum(1 for entry in log if entry["method"] == "fuzzy")

    return {
        "row_count": total_rows,
        "null_pct_by_column": null_pct_by_column,
        "unparseable_date_count": unparseable_date_count,
        "fuzzy_normalized_count": fuzzy_normalized_count,
    }
