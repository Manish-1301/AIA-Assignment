"""Step 10 — Streamlit UI.

A no-code business interface over the Step 9 FastAPI service: a metrics dashboard, a
revenue-forecast view, an NL trend summary, and a natural-language question box. The UI holds
**no business logic** — it only calls the API over HTTP and renders the JSON, so the same
numbers the API serves are exactly what's shown.

Run (API must be up):  ``uv run streamlit run src/ui/app.py``
"""
