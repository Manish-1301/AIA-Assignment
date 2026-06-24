"""Serving layer — DuckDB views over the gold Delta tables (Step 5).

DuckDB is the SQL front door: it reads the gold Delta tables zero-copy via
``delta_scan`` and exposes them as views in a ``gold`` schema, so the API, the
forecast, and ad-hoc / text-to-SQL queries all hit one stable surface that is
always fresh (a view re-scans the Delta log on every query — no materialization,
no refresh job).

Build the views with::

    uv run python -m src.serving.views

then browse them in the DuckDB UI (see ``scripts/duckdb_ui.py``).
"""

from .views import GOLD_TABLES, SERVING_DB, build_serving_views

__all__ = ["GOLD_TABLES", "SERVING_DB", "build_serving_views"]
