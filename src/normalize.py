"""Normalization rules for messy Monday.com board data.

Every function is designed to degrade gracefully on dirty input: nothing
is silently dropped. Unparseable dates are tagged, uncoercible currency
values become null (and are counted in the data quality report), and
category values are matched against a canonical vocabulary — first
exactly, then fuzzily — with every normalization logged.
"""

import re
from datetime import date, datetime

import pandas as pd
from dateutil import parser as date_parser
from rapidfuzz import fuzz, process, utils as rf_utils

# --- Dates -----------------------------------------------------------------

# Monday exports JavaScript Date.toString() values like
# "Thu Feb 26 2026 00:00:00 GMT+0000 (Coordinated Universal Time)". dateutil
# chokes on the trailing "(...)" descriptor, so we strip it before parsing.
_TRAILING_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")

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

    # Drop a trailing timezone descriptor in parentheses, e.g.
    # "... GMT+0000 (Coordinated Universal Time)" -> "... GMT+0000".
    raw_str = _TRAILING_PAREN_RE.sub("", raw_str).strip()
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

# Canonical vocabularies reflect the ACTUAL values on the Monday boards, not a
# generic guess. Because every real value is present here, exact matching
# handles it and fuzzy matching only ever fires on genuine typos — it can no
# longer collapse two distinct stages (e.g. "A. Lead Generated" and
# "B. Sales Qualified Leads") onto one bucket, which the old generic list did.
CANONICAL_CATEGORIES = {
    "sector": [
        "Mining",
        "Renewables",
        "Railways",
        "Powerline",
        "Construction",
        "DSP",
        "Manufacturing",
        "Aviation",
        "Security and Surveillance",
        "Tender",
        "Others",
    ],
    "stage": [
        "A. Lead Generated",
        "B. Sales Qualified Leads",
        "C. Demo Done",
        "D. Feasibility",
        "E. Proposal/Commercials Sent",
        "F. Negotiations",
        "G. Project Won",
        "H. Work Order Received",
        "I. POC",
        "J. Invoice sent",
        "K. Amount Accrued",
        "L. Project Lost",
        "M. Projects On Hold",
        "N. Not relevant at the moment",
        "O. Not Relevant at all",
        "Project Completed",
    ],
    "status": [
        # Deal Status
        "Won",
        "Dead",
        "Open",
        "On Hold",
        # Work Order execution / billing status
        "Completed",
        "Ongoing",
        "Executed until current month",
        "Not Started",
        "Pause / struck",
        "Partial Completed",
        "Details pending from Client",
        "Closed",
    ],
}

# 90 (not 85) so near-identical but distinct labels aren't merged; every real
# value already matches exactly, so this threshold only catches true typos.
FUZZY_THRESHOLD = 90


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

    # Guard against leaked header rows: a cell whose value is literally its own
    # column title (e.g. a "Deal Stage" value in the Deal Stage column) is a
    # header that got imported as data — treat it as missing.
    if column_name and raw_str.lower() == column_name.strip().lower():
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

    Fully-empty columns are reported separately in `empty_columns` and kept
    out of `null_pct_by_column`. These are mostly the board's unused/decoy
    columns; surfacing them as "100% null" caveats misleads a reader into
    thinking a metric is unavailable when the agent actually reads the data
    from a differently-named populated column.
    """
    total_rows = len(df)

    if total_rows == 0:
        return {
            "row_count": 0,
            "null_pct_by_column": {col: 0.0 for col in df.columns},
            "empty_columns": [],
            "unparseable_date_count": 0,
            "fuzzy_normalized_count": 0,
        }

    all_null_pct = (df.isna().sum() / total_rows * 100).round(2).to_dict()
    empty_columns = [col for col, pct in all_null_pct.items() if pct == 100.0]
    null_pct_by_column = {
        col: pct for col, pct in all_null_pct.items() if pct < 100.0
    }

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
        "empty_columns": empty_columns,
        "unparseable_date_count": unparseable_date_count,
        "fuzzy_normalized_count": fuzzy_normalized_count,
    }


# --- Column resolution ---------------------------------------------------------

# The Monday boards contain empty decoy columns whose titles collide with the
# obvious keyword (e.g. an empty "Deal Value" alongside the populated "Masked
# Deal value"; an empty "Status" alongside "Execution Status"). Resolving a
# concept by first keyword hit binds to the decoy and every metric reads null.
# These alias lists name the real columns, best candidate first; resolve_column
# still breaks ties by actual fill rate so a schema change can't silently
# reintroduce the bug.
DEAL_COLUMN_ALIASES = {
    "value": ["Masked Deal value", "Deal Value"],
    "stage": ["Deal Stage", "Stage"],
    "sector": ["Sector/service", "Sector"],
    "status": ["Deal Status", "Status"],
    "close_date": ["Tentative Close Date", "Close Date (A)", "Expected Close Date"],
    "name": ["Name", "Client"],
}

WORK_ORDER_COLUMN_ALIASES = {
    "status": ["Execution Status", "WO Status (billed)", "Status"],
    "type": ["Type of Work"],
    "cost": [
        "Amount in Rupees (Excl of GST) (Masked)",
        "Amount in Rupees (Incl of GST) (Masked)",
        "Cost",
    ],
    "sector": ["Sector"],
    "name": ["Name"],
}


def resolve_column(df, aliases, keyword_fallback=None):
    """Resolve a logical field to a real DataFrame column.

    Tries the explicit `aliases` (in priority order) first, choosing among
    those that exist the one with the most non-null values — so an empty decoy
    never wins over a populated real column. Falls back to a keyword substring
    scan (same fill-rate tiebreak) only if no alias is present, so the resolver
    still degrades gracefully on an unexpected schema.
    """
    if df is None or df.empty:
        return None

    def fill(col):
        return int(df[col].notna().sum())

    present = [col for col in (aliases or []) if col in df.columns]
    if present:
        return max(present, key=fill)

    if keyword_fallback:
        candidates = [
            col for col in df.columns
            if any(kw in col.lower() for kw in keyword_fallback)
        ]
        if candidates:
            best = max(candidates, key=fill)
            if fill(best) > 0:
                return best
            return best  # nothing populated; return the name match anyway
    return None
