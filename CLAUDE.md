# Project: Skylark BI Agent
Python + Streamlit + Anthropic SDK + Monday GraphQL v2. Load-and-analyze agent (no tool-calling). Deploy target: Streamlit Community Cloud.

## Board IDs
- Work Orders: 5030218407
- Deals: 5030218208

## Priorities
1. Data resilience on messy input
2. Hosted + working live URL
3. BI answer quality with caveats surfaced
4. Leadership-update brief feature

## Rules
- Secrets live in .streamlit/secrets.toml (gitignored) and st.secrets at runtime
- Never hardcode CSV data — always fetch from Monday live via GraphQL
- Write unit tests for every normalization rule
- Model: claude-sonnet-4-6
