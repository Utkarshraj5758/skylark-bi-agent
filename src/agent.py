"""Load-and-analyze BI agent (no tool-calling).

answer_query() hands the model pre-aggregated Work Orders and Deals
summaries (computed in pandas — never raw rows, to stay well under the
model's context window), plus their data quality report, as compact JSON
in a single turn, and asks it to answer directly from that context.
"""

import json

import pandas as pd
from groq import Groq

import config
from src.normalize import (
    DEAL_COLUMN_ALIASES,
    WORK_ORDER_COLUMN_ALIASES,
    resolve_column,
)

# Kept modest so the Groq free tier's daily token budget stretches across many
# queries — answers with caveats comfortably fit well under this.
MAX_TOKENS = 1024

TOP_N_DEALS = 10
TOP_N_WORK_ORDERS = 10

STALLED_KEYWORDS = ("stalled", "stuck", "blocked", "hold", "pause", "struck")


def _describe_schema(df, label):
    if df is None or df.empty:
        return f"- {label}: no data available for this query."
    columns = ", ".join(df.columns)
    return f"- {label}: {len(df)} rows. Columns: {columns}"


def _build_system_prompt(deals_df, workorders_df):
    schema_section = "\n".join(
        [
            _describe_schema(
                workorders_df, f"Work Orders board (Monday board {config.BOARD_ID_WORK_ORDERS})"
            ),
            _describe_schema(deals_df, f"Deals board (Monday board {config.BOARD_ID_DEALS})"),
        ]
    )

    return f"""You are Skylark's BI analyst agent. You answer questions about the \
company's Work Orders and Deals data, which is provided to you below as JSON \
records (already cleaned by a normalization pipeline) alongside a data quality \
report describing what that cleaning could not fully resolve.

## Board schemas
{schema_section}

Each record's fields are exactly the columns listed above for that board — do \
not assume any field exists beyond what is listed.

## Data you receive each turn
- `work_orders`: JSON array of normalized Work Orders records.
- `deals`: JSON array of normalized Deals records.
- `quality_report`: null percentages per column, counts of unparseable dates, \
and counts of fuzzy-normalized category values, for both boards.

## Hard rules
1. Never fabricate, estimate, or "round for effect" any number. Every figure \
in your answer must be directly computable from the `work_orders`/`deals` \
records you were given. If the data needed to answer isn't present, say so \
instead of guessing.
2. Whenever a metric you report could be affected by missing, null, \
unparseable, or fuzzy-normalized values, state that caveat inline in the same \
sentence as the number — e.g. "Total deal value is $1.2M (8% of deals are \
missing a close date and were excluded from this total)." Do not bury caveats \
in a separate disclaimer at the end.
3. If the question is ambiguous — an unclear time range, an unspecified \
metric, or which board it refers to — ask a clarifying question instead of \
guessing at intent.
4. Show your reasoning briefly (what you filtered/summed/counted) so the \
caveats are traceable to the numbers.
5. All monetary figures are masked Indian Rupee (INR) amounts — label them \
with ₹ and note they are masked/relative values, not exact revenue. Deal \
values come from the "Masked Deal value" column and work order costs from a \
masked Rupee amount column.
6. The `sector_breakdown` objects are already sorted in descending order of \
value. When you rank or list "top" sectors, preserve that given order exactly \
— read them off in the order provided; do not re-sort them yourself.
"""


def _is_unparseable(value):
    return isinstance(value, str) and value.startswith("UNPARSEABLE:")


def _is_missing_date(value):
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    return _is_unparseable(value)


def _null_pct(df, col):
    if not col or df is None or df.empty:
        return None
    return round(float(df[col].isna().sum()) / len(df) * 100, 2)


def _sort_by_value(breakdown, value_key):
    """Return the breakdown dict ordered by `value_key` descending (None last).

    The model tends to preserve the order it is given and is unreliable at
    sorting numbers itself, so ranking answers ("which sector is biggest")
    are more accurate when the payload is pre-sorted.
    """
    return dict(
        sorted(
            breakdown.items(),
            key=lambda kv: (kv[1].get(value_key) is not None, kv[1].get(value_key) or 0),
            reverse=True,
        )
    )


def _aggregate_deals(deals_df):
    """Pre-aggregate deals: stage counts+values, sector breakdown, top 10 by
    value, at-risk count, total pipeline value, null % for key columns."""
    if deals_df is None or deals_df.empty:
        return {
            "deal_count": 0,
            "stage_summary": {},
            "sector_breakdown": {},
            "top_10_deals_by_value": [],
            "at_risk_deal_count": 0,
            "total_pipeline_value": None,
            "null_pct_key_columns": {},
        }

    value_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["value"], ("value", "amount"))
    stage_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["stage"], ("stage",))
    sector_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["sector"], ("sector",))
    status_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["status"], ("status",))
    close_date_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["close_date"], ("date",))
    name_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["name"], ("name",))

    # Stage counts + values.
    stage_summary = {}
    if stage_col:
        for stage, group in deals_df.groupby(stage_col):
            entry = {"count": int(len(group))}
            if value_col:
                stage_value = group[value_col].sum(skipna=True, min_count=1)
                entry["total_value"] = float(stage_value) if pd.notna(stage_value) else None
            stage_summary[str(stage)] = entry

    # Sector breakdown.
    sector_breakdown = {}
    if sector_col:
        for sector, group in deals_df.groupby(sector_col):
            entry = {"deal_count": int(len(group))}
            if value_col:
                sector_value = group[value_col].sum(skipna=True, min_count=1)
                entry["total_value"] = float(sector_value) if pd.notna(sector_value) else None
            sector_breakdown[str(sector)] = entry
        sector_breakdown = _sort_by_value(sector_breakdown, "total_value")

    # Top N deals by value.
    top_deals = []
    if value_col:
        ranked = (
            deals_df.dropna(subset=[value_col])
            .sort_values(value_col, ascending=False)
            .head(TOP_N_DEALS)
        )
        for _, row in ranked.iterrows():
            deal = {"value": float(row[value_col])}
            if name_col:
                deal["name"] = row[name_col]
            if stage_col:
                deal["stage"] = row[stage_col]
            if sector_col:
                deal["sector"] = row[sector_col]
            top_deals.append(deal)

    # At-risk deal count: stalled status/stage, or missing/unparseable close date.
    at_risk_count = 0
    for _, row in deals_df.iterrows():
        is_stalled = any(
            col
            and isinstance(row.get(col), str)
            and any(keyword in row[col].lower() for keyword in STALLED_KEYWORDS)
            for col in (status_col, stage_col)
        )
        missing_close_date = bool(close_date_col) and _is_missing_date(row.get(close_date_col))
        if is_stalled or missing_close_date:
            at_risk_count += 1

    total_pipeline_value = None
    if value_col:
        total = deals_df[value_col].sum(skipna=True, min_count=1)
        total_pipeline_value = float(total) if pd.notna(total) else None

    null_pct_key_columns = {
        label: _null_pct(deals_df, col)
        for label, col in (
            ("value", value_col),
            ("stage", stage_col),
            ("sector", sector_col),
            ("close_date", close_date_col),
        )
        if col
    }

    return {
        "deal_count": int(len(deals_df)),
        "stage_summary": stage_summary,
        "sector_breakdown": sector_breakdown,
        "top_10_deals_by_value": top_deals,
        "at_risk_deal_count": at_risk_count,
        "total_pipeline_value": total_pipeline_value,
        "null_pct_key_columns": null_pct_key_columns,
    }


def _aggregate_workorders(workorders_df):
    """Pre-aggregate work orders: status counts, type breakdown, top 10 by
    cost, total cost."""
    if workorders_df is None or workorders_df.empty:
        return {
            "work_order_count": 0,
            "status_counts": {},
            "type_breakdown": {},
            "sector_breakdown": {},
            "top_10_by_cost": [],
            "total_cost": None,
            "cost_column": None,
        }

    status_col = resolve_column(workorders_df, WORK_ORDER_COLUMN_ALIASES["status"], ("status",))
    type_col = resolve_column(workorders_df, WORK_ORDER_COLUMN_ALIASES["type"], ("type",))
    cost_col = resolve_column(workorders_df, WORK_ORDER_COLUMN_ALIASES["cost"], ("cost", "amount"))
    name_col = resolve_column(workorders_df, WORK_ORDER_COLUMN_ALIASES["name"], ("name",))
    sector_col = resolve_column(workorders_df, WORK_ORDER_COLUMN_ALIASES["sector"], ("sector",))

    status_counts = {}
    if status_col:
        status_counts = {
            str(status): int(count)
            for status, count in workorders_df[status_col].value_counts(dropna=True).items()
        }

    type_breakdown = {}
    if type_col:
        for wo_type, group in workorders_df.groupby(type_col):
            entry = {"count": int(len(group))}
            if cost_col:
                type_cost = group[cost_col].sum(skipna=True, min_count=1)
                entry["total_cost"] = float(type_cost) if pd.notna(type_cost) else None
            type_breakdown[str(wo_type)] = entry

    top_work_orders = []
    if cost_col:
        ranked = (
            workorders_df.dropna(subset=[cost_col])
            .sort_values(cost_col, ascending=False)
            .head(TOP_N_WORK_ORDERS)
        )
        for _, row in ranked.iterrows():
            wo = {"cost": float(row[cost_col])}
            if name_col:
                wo["name"] = row[name_col]
            if status_col:
                wo["status"] = row[status_col]
            if type_col:
                wo["type"] = row[type_col]
            top_work_orders.append(wo)

    sector_breakdown = {}
    if sector_col:
        for sector, group in workorders_df.groupby(sector_col):
            entry = {"count": int(len(group))}
            if cost_col:
                sector_cost = group[cost_col].sum(skipna=True, min_count=1)
                entry["total_cost"] = float(sector_cost) if pd.notna(sector_cost) else None
            sector_breakdown[str(sector)] = entry
        sector_breakdown = _sort_by_value(sector_breakdown, "total_cost")

    total_cost = None
    if cost_col:
        total = workorders_df[cost_col].sum(skipna=True, min_count=1)
        total_cost = float(total) if pd.notna(total) else None

    return {
        "work_order_count": int(len(workorders_df)),
        "status_counts": status_counts,
        "type_breakdown": type_breakdown,
        "sector_breakdown": sector_breakdown,
        "top_10_by_cost": top_work_orders,
        "total_cost": total_cost,
        "cost_column": cost_col,
    }


def answer_query(question, deals_df, workorders_df, quality_report):
    """Answer a BI question against the normalized Deals/Work Orders data.

    Pre-aggregates both DataFrames in pandas (never raw rows — this avoids
    context_length_exceeded errors on large boards) and sends the resulting
    summaries as compact JSON, along with the quality report, in a single
    user turn. Returns the assistant's text response as a string.
    """
    client = Groq(api_key=config.get_groq_api_key())

    system_prompt = _build_system_prompt(deals_df, workorders_df)

    user_payload = {
        "question": question,
        "work_orders": _aggregate_workorders(workorders_df),
        "deals": _aggregate_deals(deals_df),
        "quality_report": quality_report,
    }
    user_content = json.dumps(user_payload, default=str, separators=(",", ":"))

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=MAX_TOKENS,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )

    return response.choices[0].message.content
