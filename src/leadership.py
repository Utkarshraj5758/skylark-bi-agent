"""Leadership executive-brief generation.

generate_brief() pre-aggregates Deals and Work Orders data entirely in
pandas (pipeline value by stage, sector breakdown, top deals, at-risk
deals, throughput) and sends only those aggregates — never raw rows —
to Groq, which formats the structured markdown brief.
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

MAX_TOKENS = 2048

# A deal is "at risk" if it is stalled/on-hold but NOT yet resolved. Already
# won ("G. Project Won") or lost ("L. Project Lost", "Dead") deals are
# excluded — they are decided, not at risk.
STALLED_KEYWORDS = ("stalled", "stuck", "blocked", "hold", "pause", "struck")


def _is_unparseable(value):
    return isinstance(value, str) and value.startswith("UNPARSEABLE:")


def _is_missing_date(value):
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    return _is_unparseable(value)


def _aggregate_deals(deals_df):
    """Pre-aggregate deals into pipeline/sector/top/at-risk summaries."""
    if deals_df is None or deals_df.empty:
        return {
            "deal_count": 0,
            "pipeline_value_by_stage": {},
            "total_pipeline_value": None,
            "sector_breakdown": {},
            "top_3_deals": [],
            "at_risk_deals": [],
        }

    value_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["value"], ("value", "amount"))
    stage_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["stage"], ("stage",))
    sector_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["sector"], ("sector",))
    status_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["status"], ("status",))
    close_date_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["close_date"], ("date",))
    name_col = resolve_column(deals_df, DEAL_COLUMN_ALIASES["name"], ("name",))

    # Pipeline value by stage + total.
    pipeline_value_by_stage = {}
    total_pipeline_value = None
    if value_col:
        total = deals_df[value_col].sum(skipna=True, min_count=1)
        total_pipeline_value = float(total) if pd.notna(total) else None
        if stage_col:
            grouped = deals_df.groupby(stage_col)[value_col].sum(min_count=1)
            pipeline_value_by_stage = {
                str(stage): float(stage_total)
                for stage, stage_total in grouped.items()
                if pd.notna(stage_total)
            }

    # Sector breakdown: deal count + total value per sector.
    sector_breakdown = {}
    if sector_col:
        for sector, group in deals_df.groupby(sector_col):
            entry = {"deal_count": int(len(group))}
            if value_col:
                sector_total = group[value_col].sum(skipna=True, min_count=1)
                entry["total_value"] = float(sector_total) if pd.notna(sector_total) else None
            sector_breakdown[str(sector)] = entry
        sector_breakdown = dict(
            sorted(
                sector_breakdown.items(),
                key=lambda kv: (kv[1].get("total_value") is not None, kv[1].get("total_value") or 0),
                reverse=True,
            )
        )

    # Top 3 deals by value.
    top_3_deals = []
    if value_col:
        ranked = deals_df.dropna(subset=[value_col]).sort_values(value_col, ascending=False).head(3)
        for _, row in ranked.iterrows():
            deal = {"value": float(row[value_col])}
            if name_col:
                deal["name"] = row[name_col]
            if stage_col:
                deal["stage"] = row[stage_col]
            if sector_col:
                deal["sector"] = row[sector_col]
            top_3_deals.append(deal)

    # At-risk deals: stalled status/stage, or missing/unparseable close date.
    at_risk_deals = []
    for _, row in deals_df.iterrows():
        is_stalled = any(
            col
            and isinstance(row.get(col), str)
            and any(keyword in row[col].lower() for keyword in STALLED_KEYWORDS)
            for col in (status_col, stage_col)
        )
        missing_close_date = bool(close_date_col) and _is_missing_date(row.get(close_date_col))

        if not (is_stalled or missing_close_date):
            continue

        if is_stalled and missing_close_date:
            reason = "stalled_and_missing_close_date"
        elif is_stalled:
            reason = "stalled"
        else:
            reason = "missing_close_date"

        entry = {"reason": reason}
        if name_col:
            entry["name"] = row.get(name_col)
        if stage_col:
            entry["stage"] = row.get(stage_col)
        if value_col:
            value = row.get(value_col)
            entry["value"] = float(value) if pd.notna(value) else None
        at_risk_deals.append(entry)

    return {
        "deal_count": int(len(deals_df)),
        "pipeline_value_by_stage": pipeline_value_by_stage,
        "total_pipeline_value": total_pipeline_value,
        "sector_breakdown": sector_breakdown,
        "top_3_deals": top_3_deals,
        "at_risk_deals": at_risk_deals,
    }


# Substrings that mark a work order as finished, matched case-insensitively
# against the real Execution Status vocabulary (Completed, Partial Completed,
# Executed until current month, Ongoing, Not Started, Pause / struck, ...).
_COMPLETED_MARKERS = ("completed", "closed")
_IN_PROGRESS_MARKERS = ("ongoing", "executed", "in progress", "progress")


def _aggregate_workorders(workorders_df):
    """Pre-aggregate work orders: full status breakdown plus completed /
    in-progress / other rollups derived from the real status vocabulary."""
    if workorders_df is None or workorders_df.empty:
        return {
            "total_count": 0,
            "status_breakdown": {},
            "completed_count": 0,
            "in_progress_count": 0,
            "other_count": 0,
        }

    status_col = resolve_column(workorders_df, WORK_ORDER_COLUMN_ALIASES["status"], ("status",))
    total_count = int(len(workorders_df))

    if not status_col:
        return {
            "total_count": total_count,
            "status_breakdown": {},
            "completed_count": None,
            "in_progress_count": None,
            "other_count": None,
        }

    status_breakdown = {
        str(status): int(count)
        for status, count in workorders_df[status_col].value_counts(dropna=True).items()
    }

    statuses = workorders_df[status_col].dropna().astype(str).str.strip().str.lower()
    completed_count = int(statuses.apply(
        lambda s: any(m in s for m in _COMPLETED_MARKERS)
    ).sum())
    in_progress_count = int(statuses.apply(
        lambda s: any(m in s for m in _IN_PROGRESS_MARKERS)
        and not any(m in s for m in _COMPLETED_MARKERS)
    ).sum())
    other_count = total_count - completed_count - in_progress_count

    return {
        "total_count": total_count,
        "status_breakdown": status_breakdown,
        "completed_count": completed_count,
        "in_progress_count": in_progress_count,
        "other_count": other_count,
    }


def _build_system_prompt():
    return """You are Skylark's BI analyst agent, writing a leadership executive brief \
from pre-aggregated Work Orders and Deals metrics. You are given only \
pandas-computed summaries — never raw rows — plus a data quality report.

Return a markdown document with exactly these sections, in this order:

## Pipeline Overview
Bullet list of total value per stage, then a bolded total pipeline value line.

## Sector Breakdown
Bullet list of deal count and total value per sector.

## Top 3 Deals
Numbered list of the top 3 deals by value, with whatever fields (name, stage, \
sector) are present.

## At-Risk Deals
Bullet list of deals flagged as stalled or missing a close date, stating the \
reason for each.

## Work Order Throughput
Completed vs. in-progress work order counts (and any "other" status count).

## Data Quality
Exactly one line summarizing the most material caveats from the quality \
report (e.g. null/unparseable/fuzzy-normalized rates) that a leader should \
know before trusting the numbers above.

Hard rules:
1. Never fabricate, estimate, or invent any number — use only the figures in \
the JSON payload you are given. If a metric is null/None because the \
underlying column wasn't found in the source data, say so explicitly instead \
of guessing a value or omitting the section.
2. Keep prose minimal: this is a scan-in-30-seconds leadership brief, not a \
narrative report.
3. The "Data Quality" section must be exactly one line.
4. All monetary values are masked Indian Rupee (INR) amounts — prefix with ₹ \
and treat them as relative/masked figures, not exact revenue.
"""


def generate_brief(deals_df, workorders_df, quality_report):
    """Generate a structured markdown executive brief for leadership.

    Deals/Work Orders data is fully pre-aggregated in pandas (pipeline value
    by stage, sector breakdown, top 3 deals, at-risk deals, throughput)
    before anything is sent to Groq — raw rows never leave this function.
    Returns the assistant's markdown text as a string.
    """
    client = Groq(api_key=config.get_groq_api_key())

    payload = {
        "deals_summary": _aggregate_deals(deals_df),
        "work_order_summary": _aggregate_workorders(workorders_df),
        "quality_report": quality_report,
    }
    user_content = json.dumps(payload, default=str, separators=(",", ":"))

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=MAX_TOKENS,
        temperature=0,
        messages=[
            {"role": "system", "content": _build_system_prompt()},
            {"role": "user", "content": user_content},
        ],
    )

    return response.choices[0].message.content
