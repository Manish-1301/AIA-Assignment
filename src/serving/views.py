"""Create DuckDB serving views over the gold Delta tables, in schema ``gold``.

Each gold table becomes ``gold.<table>`` defined as ``delta_scan('<abs path>')``.
A view is zero-copy and lazy: DuckDB re-reads the Delta transaction log on every
query, so the serving layer is always consistent with the latest gold MERGE — no
materialized copy to refresh. The view SQL stores a path relative to the repo/app
root, so the persisted ``serving.duckdb`` is portable across host and container
(it resolves against the process CWD in both); the ``delta`` extension auto-loads
on first ``delta_scan`` (we also load it explicitly here).

Idempotent: ``CREATE OR REPLACE VIEW`` — safe to re-run after a gold rebuild or
after adding a new gold table.

Run:  ``uv run python -m src.serving.views``
"""

from __future__ import annotations

from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]

# The persisted serving database the API / UI / forecast connect to. Lives next to
# the audit DB under data/warehouse/ but is a separate file (the audit DB is written
# concurrently by Airflow; serving is read-mostly, so keep their locks apart).
SERVING_DB = ROOT / "data" / "warehouse" / "serving.duckdb"
GOLD_DIR = ROOT / "data" / "gold"
SERVING_SCHEMA = "gold"

# The gold star schema (dims + facts). Adding a gold table later = add it here.
GOLD_TABLES = (
    "dim_date",
    "dim_product",
    "dim_store",
    "dim_promotion",
    "fact_sales",
    "fact_sales_daily",
)


def build_serving_views(
    db_path: Path = SERVING_DB,
    gold_dir: Path = GOLD_DIR,
    tables: tuple[str, ...] = GOLD_TABLES,
) -> list[str]:
    """(Re)create one ``gold.<table>`` view per gold Delta table. Returns the views made."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    made: list[str] = []
    try:
        con.execute("INSTALL delta; LOAD delta;")
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {SERVING_SCHEMA};")
        for table in tables:
            path = (gold_dir / table).resolve()
            if not (path / "_delta_log").exists():
                print(f"[serving] skip {table}: no Delta table at {path}")
                continue
            view = f"{SERVING_SCHEMA}.{table}"
            # Store a path RELATIVE to ROOT in the view, not the absolute one, so the
            # persisted serving.duckdb is portable: the same file works whether queried
            # on the host (CWD = repo root) or inside a container (WORKDIR = /app), where
            # data/gold lives at a different absolute prefix. delta_scan resolves a
            # relative path against the process CWD, which is the repo/app root in both.
            # (Fall back to absolute if gold lives outside ROOT, e.g. a custom gold_dir.)
            try:
                scan_path = path.relative_to(ROOT)
            except ValueError:
                scan_path = path
            con.execute(
                f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM delta_scan('{scan_path}');"
            )
            n = con.execute(f"SELECT count(*) FROM {view}").fetchone()[0]
            print(f"[serving] {view:<28} -> {n:>10,} rows  ({scan_path})")
            made.append(view)
    finally:
        con.close()
    print(f"[serving] wrote {len(made)} view(s) to {db_path}")
    return made


if __name__ == "__main__":
    build_serving_views()
