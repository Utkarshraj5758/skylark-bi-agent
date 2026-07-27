# Skylark BI Agent

A conversational business intelligence agent for founder-level queries across Monday.com boards.

## Architecture

```
User (Streamlit Chat UI)
        ↓
    app.py  ←→  st.cache_data (5 min TTL)
        ↓
monday_client.py  →  Monday.com GraphQL API v2
        ↓
normalize.py  →  Clean DataFrames + Quality Report
        ↓
agent.py / leadership.py  →  llm.py  →  Groq (default) / Gemini (optional)
        ↓
    Answer with inline caveats
```

## Features

- **Conversational BI** — ask founder-level questions in plain English, across both boards
- **Data resilience** — resolves real columns past empty decoys (via alias + fill-rate), parses JS-style dates, normalizes masked-INR currency, and canonicalizes the boards' actual sector/stage/status vocabularies (fuzzy only repairs typos, never merges distinct stages)
- **Data quality panel** — sidebar shows null % per column, unparseable dates, fuzzy-normalized values, and empty/unused columns
- **Leadership brief** — type "generate leadership brief" for an executive summary
- **Live Monday data** — never hardcoded; fetches and normalizes on startup with 5-minute cache

## Monday.com Setup

1. Create two boards: `Work Orders` and `Deals`
2. Import CSVs via board menu → Import data → CSV
3. Set messy columns to **Text** type during import (do not force types — silently drops bad rows)
4. Note both board IDs from the URL (`/boards/<ID>`)
5. Generate API token: avatar → Developers → My Access Tokens

## Configuration

Create `.streamlit/secrets.toml` (never commit this file):

```toml
MONDAY_API_KEY = "your_monday_personal_token"

# LLM: "groq" (default) or "gemini". Falls back to the other on rate limits.
LLM_PROVIDER   = "groq"
GROQ_API_KEY   = "your_groq_api_key"     # free: https://console.groq.com
GEMINI_API_KEY = "your_gemini_api_key"   # optional: https://aistudio.google.com/app/apikey
# GEMINI_MODEL = "gemini-2.5-flash"      # optional model override
```

Groq is the default because its free tier works everywhere; **Gemini's free
tier is region-restricted** (returns quota `limit: 0` where unavailable), so
enable `LLM_PROVIDER="gemini"` only if your Google account has free-tier quota.
Provide at least one of `GROQ_API_KEY` / `GEMINI_API_KEY`; providing both
enables automatic failover so one provider's daily quota can't take the agent down.

Update board IDs in `config.py`:

```python
BOARD_ID_WORK_ORDERS = your_work_orders_board_id
BOARD_ID_DEALS = your_deals_board_id
```

## Local Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push repo to GitHub (verify secrets.toml is gitignored first)
2. Go to share.streamlit.io → New app
3. Select repo, branch: main, file: app.py
4. Add secrets in Advanced settings
5. Deploy — live URL in ~3 minutes

## Tech Stack

| Component | Choice | Reason |
|---|---|---|
| UI | Streamlit | Chat UI + deploy in one tool |
| LLM | Groq llama-3.3-70b (default) + Gemini (optional) | Switchable, OpenAI-compatible; auto-failover on rate limits. Groq default (free tier available everywhere) |
| Data | pandas + rapidfuzz | Normalization + fuzzy matching |
| Monday | GraphQL v2 | Paginated, typed queries |
| Deploy | Streamlit Community Cloud | Free, GitHub-connected |

## Sample Queries

- "What's our total pipeline value and how does it break down by stage?"
- "How's our pipeline looking for the renewables sector?" (queries both boards)
- "Which sector has the most deals, and which has the most value?"
- "Show me at-risk deals" (stalled / on-hold / missing close date)
- "What's our work order completion rate and total billed cost?"
- "generate leadership brief"

> Monetary figures are masked INR (₹) — relative values, not exact revenue.
