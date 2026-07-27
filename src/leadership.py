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

MAX_TOKENS = 2048

STALLED_KEYWORDS = ("stalled", "stuck", "blocked")


def _find_column(df, keywords):
    if df is None or df.empty:
        return None
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in keywords):
            return col
    return None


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

    value_col = _find_column(deals_df, ("value", "amount", "price", "revenue", "budget", "cost"))
    stage_col = _find_column(deals_df, ("stage",))
    sector_col = _find_column(deals_df, ("sector",))
    status_col = _find_column(deals_df, ("status",))
    close_date_col = _find_column(
        deals_df, ("close date", "close_date", "closedate")
    ) or _find_column(deals_df, ("date",))
    name_col = _find_column(deals_df, ("name",))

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


def _aggregate_workorders(workorders_df):
    """Pre-aggregate work orders into completed/in-progress/other counts."""
    if workorders_df is None or workorders_df.empty:
        return {"total_count": 0, "completed_count": 0, "in_progress_count": 0, "other_count": 0}

    status_col = _find_column(workorders_df, ("status",))
    total_count = int(len(workorders_df))

    if not status_col:
        return {
            "total_count": total_count,
            "completed_count": None,
            "in_progress_count": None,
            "other_count": None,
        }

    statuses = workorders_df[status_col].astype(str).str.strip().str.lower()
    completed_count = int((statuses == "completed").sum())
    in_progress_count = int((statuses == "in progress").sum())
    other_count = total_count - completed_count - in_progress_count

    return {
        "total_count": total_count,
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
