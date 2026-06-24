"""Build the *guarded* schema prompt — the only knowledge the model gets about the data.

Text-to-SQL is grounded in a compact, read-only description of the ``gold.*`` serving
views: each allowed view, its columns and types, plus a one-line hint on the star schema
(facts join to dims; ``fact_sales_daily`` is the pre-aggregated grain for trend questions).
The model sees *only* these tables — never silver, audit, or DuckDB internals, which is the
first half of the guard (the SQL validator in ``text_to_sql.py`` is the second).

The schema is introspected live from the serving DuckDB (``DESCRIBE``), so it can't drift
from what's actually queryable. If the serving DB or a view is missing, that table is simply
omitted from the prompt rather than guessed at.
"""

from __future__ import annotations

import duckdb

from .config import LLMConfig

# Short, hand-written hints that DESCRIBE can't convey — how to use the star schema.
_TABLE_HINTS: dict[str, str] = {
    "fact_sales_daily": "Pre-aggregated daily grain (event_date x category x region). "
    "Use this for trend / time-series / category / region questions.",
    "fact_sales": "Transaction-line grain. Use only when a question needs per-transaction detail.",
    "dim_product": "Product master, SCD-2 (valid_from/valid_to, is_current). "
    "Filter is_current = TRUE for the current catalog.",
    "dim_store": "Store master (Type-1).",
    "dim_promotion": "Promotion windows (Type-1).",
    "dim_date": "Calendar: season, is_weekend, is_holiday_period, quarter, year.",
}


def _describe(con: duckdb.DuckDBPyConnection, qualified: str) -> list[tuple[str, str]]:
    """[(column, type), ...] for a view, or [] if it isn't present."""
    try:
        return [(r[0], r[1]) for r in con.execute(f"DESCRIBE {qualified}").fetchall()]
    except duckdb.Error:
        return []


def schema_prompt(cfg: LLMConfig) -> str:
    """Render the allowed ``gold.*`` views (columns + hints) as a compact prompt block.

    Reads the serving DuckDB read-only. Raises ``FileNotFoundError`` if the serving DB
    hasn't been built yet (run ``python -m src.serving.views`` first).
    """
    if not cfg.serving_db.exists():
        raise FileNotFoundError(
            f"serving DB not found at {cfg.serving_db} — build it with "
            "`uv run python -m src.serving.views`"
        )
    con = duckdb.connect(str(cfg.serving_db), read_only=True)
    try:
        con.execute("INSTALL delta; LOAD delta;")
        lines: list[str] = []
        for table in cfg.allowed_tables:
            qualified = f"{cfg.schema}.{table}"
            cols = _describe(con, qualified)
            if not cols:
                continue
            hint = _TABLE_HINTS.get(table, "")
            lines.append(f"TABLE {qualified}" + (f"  -- {hint}" if hint else ""))
            for name, dtype in cols:
                lines.append(f"    {name} {dtype}")
            lines.append("")
    finally:
        con.close()
    return "\n".join(lines).rstrip()
