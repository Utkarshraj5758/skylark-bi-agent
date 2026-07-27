# Decision Log — Skylark BI Agent

## Key Assumptions

- **"This quarter"** interpreted as the current calendar quarter unless the user specifies otherwise; agent asks for clarification when time period is ambiguous.
- **Personal API token** is acceptable for read-only Monday.com access in a prototype context.
- **Sample data is small enough** (~344 deals, ~175 work orders) to load fully into memory and pre-aggregate before passing to the LLM — no streaming or chunking needed.
- **Deal names** (Naruto, Sasuke, Sakura) are anonymized client placeholders in the real-world data, not test data — treated as valid records.
- **"Sector"** and **"Region"** are distinct dimensions: `Region` (Asia/Europe/…) is geography, `Sector/service` (Mining/Renewables/…) is industry. Sectoral BI uses `Sector/service`; Region is preserved but not aggregated by default.
- **Monetary values are masked INR.** The boards expose only masked Rupee amounts (`Masked Deal value`, `Amount in Rupees … (Masked)`); the agent labels all figures with ₹ and flags them as relative/masked, never exact revenue.
- **Empty decoy columns exist.** The boards ship blank columns whose titles collide with the obvious metric (`Deal Value`, `Stage`, `Status`, `Cost`) while the real data lives in differently-named populated columns — the agent must not bind to the blanks.

## Trade-offs Chosen and Why

| Decision | Chosen | Alternative | Reason |
|---|---|---|---|
| UI framework | Streamlit | Next.js/React | Streamlit deploys from a GitHub repo in minutes with built-in chat UI, secrets manager, and no frontend build step — maximizes time on data quality vs. plumbing |
| Agent pattern | Load-and-analyze | Tool-calling agent | More reliable for small boards; tool-calling adds debugging overhead with no benefit at this data size |
| LLM payload | Pre-aggregated summaries | Raw row JSON | 21x payload reduction (55,285 → 2,612 chars); prevents context_length_exceeded errors and scales to larger boards |
| Data typing on import | Leave messy columns as Text | Force Monday column types | Forcing types silently drops malformed rows; Text preserves everything for the normalizer to handle |
| Column resolution | Alias map + non-null fill-rate tiebreak | First keyword-substring match | The boards contain empty decoy columns (`Deal Value`, `Stage`, `Status`, `Cost`) that shadow the real populated ones; first-match binds to the blanks and zeroes out every metric. Resolving by real column name, then by highest fill rate, is robust to that and to future schema drift |
| Category vocabulary | Real board values (`A. Lead Generated`, `Mining`, …) | Generic guessed vocabulary | A generic list (`Lead`, `Qualified`, …) fuzzy-collapsed distinct stages — `A. Lead Generated` and `B. Sales Qualified Leads` both mapped to `Lead`. Using the actual vocabulary makes exact matching the norm; fuzzy (raised to 90) only repairs true typos and can't merge two real stages |
| Date parsing | Strip trailing `(…)` timezone descriptor before parsing | dateutil defaults | Monday returns JS `Date.toString()` values ending in `(Coordinated Universal Time)`, which dateutil rejects — every date was tagged UNPARSEABLE until stripped |
| Empty-column caveats | Report 100%-null columns separately | Mix into null-% caveats | Listing empty decoys as "100% null" misleads the reader into thinking a metric is unavailable when the agent reads it from another column |
| LLM provider | Groq llama-3.3-70b (default), Gemini optional | Single provider | A thin `llm.py` shim routes to either OpenAI-compatible provider and auto-fails-over on a rate-limit/quota error, so one provider's daily cap can't take the hosted demo down. Groq is the default because its free tier is available everywhere; Gemini's free tier turned out to be region-restricted (returns quota `limit: 0` on accounts without it), so it's opt-in via `LLM_PROVIDER="gemini"` |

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
