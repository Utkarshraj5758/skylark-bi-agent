# Decision Log — Skylark BI Agent

## Key Assumptions

- **"This quarter"** interpreted as the current calendar quarter unless the user specifies otherwise; agent asks for clarification when time period is ambiguous.
- **Personal API token** is acceptable for read-only Monday.com access in a prototype context.
- **Sample data is small enough** (~344 deals, ~175 work orders) to load fully into memory and pre-aggregate before passing to the LLM — no streaming or chunking needed.
- **Deal names** (Naruto, Sasuke, Sakura) are anonymized client placeholders in the real-world data, not test data — treated as valid records.
- **"Sector"** and **"Region"** are treated as equivalent grouping dimensions since the data uses both inconsistently.

## Trade-offs Chosen and Why

| Decision | Chosen | Alternative | Reason |
|---|---|---|---|
| UI framework | Streamlit | Next.js/React | Streamlit deploys from a GitHub repo in minutes with built-in chat UI, secrets manager, and no frontend build step — maximizes time on data quality vs. plumbing |
| Agent pattern | Load-and-analyze | Tool-calling agent | More reliable for small boards; tool-calling adds debugging overhead with no benefit at this data size |
| LLM payload | Pre-aggregated summaries | Raw row JSON | 21x payload reduction (55,285 → 2,612 chars); prevents context_length_exceeded errors and scales to larger boards |
| Data typing on import | Leave messy columns as Text | Force Monday column types | Forcing types silently drops malformed rows; Text preserves everything for the normalizer to handle |
| Fuzzy matching threshold | 85% WRatio with default_process | Exact match only | Empirically verified: "energy sector" scores 90 with processor, only 75 without — threshold catches real variants without over-matching |
| LLM provider | Groq (llama-3.3-70b-versatile) | Anthropic Claude | Free tier available; OpenAI-compatible API made the switch a 30-minute change; same prompt quality for BI queries |

## What I'd Do Differently With More Time

1. **Tool-calling agent** — give the LLM tools like `query_deals_by_sector()`, `get_pipeline_by_stage()` so it can answer multi-hop questions and self-correct on empty results.
2. **Eval set** — 20 ground-truth BI questions with expected answers to regression-test prompt changes.
3. **Monday OAuth app** instead of personal token — required for any multi-user deployment.
4. **Scheduled brief** — auto-generate and email the leadership brief every Monday morning via a cron job.
5. **Write-back** — flag at-risk deals directly on the Monday board via the API.
6. **Richer normalization** — ML-based entity resolution for client names (Naruto/Sasuke/Sakura → real client names via a lookup table provided by the team).

## How I Interpreted "Leadership Updates"

I interpreted "the agent should help prepare data for leadership updates" as an **on-demand executive digest** command: when a user types "generate leadership brief", the agent produces a structured markdown summary covering pipeline value by stage, sector breakdown, top deals, at-risk deals, and work order throughput — formatted for direct copy-paste into a founder update or board deck.

This interpretation was chosen over a scheduled export because the assignment centers on conversational, ad-hoc querying. The brief is triggered conversationally, consistent with the rest of the agent's interface, and can be generated at any time with live Monday data rather than stale cached exports.
