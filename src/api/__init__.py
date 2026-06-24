"""Step 9 — FastAPI service.

The single HTTP front door over everything the platform produces: sales **metrics**
(DuckDB serving views over gold Delta), revenue **forecasts** (the persisted Step 7
artifact, projected on demand), an NL trend **summary**, and guarded text-to-SQL **Q&A**
(Step 8 LLM). Each capability is a thin adapter over an already-tested module — the API
adds HTTP, validation, and graceful failures, not business logic.

Run:  ``uv run uvicorn src.api.main:app --reload``  (docs at http://localhost:8000/docs)
"""
