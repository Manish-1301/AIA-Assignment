"""Metrics service — read-only aggregations over the ``gold.fact_sales_daily`` serving view.

All numbers come straight from DuckDB (the same serving DB the LLM/forecast read), so the API
never recomputes business logic — it just shapes gold rows into a JSON payload. The connection
is opened **read-only** per request; gold is a zero-copy ``delta_scan`` view, so every call sees
the latest gold MERGE with nothing to refresh.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from .settings import ApiSettings

# Free-form filter strings get parameterised, never f-string-interpolated, into SQL.
_FACT = "fact_sales_daily"

# Sales whose store/SKU didn't resolve to a dim carry NULL category/region (a small
# unattributable DQ tail in the rebuilt gold). They belong to none of the category×region
# series the rest of the platform reports on — the forecast layer (src/forecast/data.py)
# excludes them too — and a NULL category/region breaks the typed UI filter contract
# (Dimensions.categories is list[str]). So the serving layer reports only attributable sales.
_ATTRIBUTED = "category IS NOT NULL AND region IS NOT NULL"


def _connect(settings: ApiSettings) -> duckdb.DuckDBPyConnection:
    if not settings.serving_db.exists():
        raise FileNotFoundError(
            f"serving DB not found at {settings.serving_db} — build it with "
            "`uv run python -m src.serving.views`"
        )
    con = duckdb.connect(str(settings.serving_db), read_only=True)
    con.execute("INSTALL delta; LOAD delta;")
    return con


def dimensions(settings: ApiSettings) -> dict:
    """Distinct categories/regions and the available date range — populates UI filters."""
    fact = f"{settings.schema}.{_FACT}"
    con = _connect(settings)
    try:
        cats = (
            con.execute(
                f"SELECT DISTINCT category FROM {fact} WHERE category IS NOT NULL ORDER BY 1"
            )
            .df()["category"]
            .tolist()
        )
        regs = (
            con.execute(
                f"SELECT DISTINCT region FROM {fact} WHERE region IS NOT NULL ORDER BY 1"
            )
            .df()["region"]
            .tolist()
        )
        lo, hi = con.execute(
            f"SELECT min(event_date), max(event_date) FROM {fact}"
        ).fetchone()
    finally:
        con.close()
    return {
        "categories": cats,
        "regions": regs,
        "date_min": str(lo),
        "date_max": str(hi),
    }


def _resolve_window(
    con, fact: str, start: str | None, end: str | None, lookback_days: int
) -> tuple[str, str]:
    """Resolve the (start, end) window: explicit dates win; otherwise last ``lookback_days``."""
    max_date = con.execute(f"SELECT max(event_date) FROM {fact}").fetchone()[0]
    if max_date is None:
        raise ValueError(f"{fact} is empty")
    end_d = pd.Timestamp(end).date() if end else pd.Timestamp(max_date).date()
    start_d = (
        pd.Timestamp(start).date()
        if start
        else end_d - pd.Timedelta(days=lookback_days)
    )
    return str(start_d), str(end_d)


def metrics(
    settings: ApiSettings,
    *,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int = 90,
    category: str | None = None,
    region: str | None = None,
) -> dict:
    """Totals + per-category + per-region + daily timeseries over a filtered window."""
    fact = f"{settings.schema}.{_FACT}"
    con = _connect(settings)
    try:
        start_s, end_s = _resolve_window(con, fact, start, end, lookback_days)

        where = [_ATTRIBUTED, "event_date >= ?", "event_date <= ?"]
        params: list = [start_s, end_s]
        if category:
            where.append("category = ?")
            params.append(category)
        if region:
            where.append("region = ?")
            params.append(region)
        clause = " AND ".join(where)

        totals = (
            con.execute(
                f"""
            SELECT COALESCE(sum(net_revenue), 0)     AS net_revenue,
                   COALESCE(sum(gross_revenue), 0)   AS gross_revenue,
                   COALESCE(sum(discount_amount), 0) AS discount_amount,
                   COALESCE(sum(total_quantity), 0)  AS total_quantity,
                   COALESCE(sum(txn_count), 0)       AS txn_count,
                   COALESCE(sum(promo_txn_count), 0) AS promo_txn_count
            FROM {fact} WHERE {clause}
            """,
                params,
            )
            .df()
            .iloc[0]
            .to_dict()
        )

        by_category = con.execute(
            f"""
            SELECT category AS name, sum(net_revenue) AS net_revenue,
                   sum(total_quantity) AS total_quantity
            FROM {fact} WHERE {clause}
            GROUP BY category ORDER BY net_revenue DESC
            """,
            params,
        ).df()
        by_region = con.execute(
            f"""
            SELECT region AS name, sum(net_revenue) AS net_revenue,
                   sum(total_quantity) AS total_quantity
            FROM {fact} WHERE {clause}
            GROUP BY region ORDER BY net_revenue DESC
            """,
            params,
        ).df()
        timeseries = con.execute(
            f"""
            SELECT event_date, sum(net_revenue) AS net_revenue,
                   sum(total_quantity) AS total_quantity, sum(txn_count) AS txn_count
            FROM {fact} WHERE {clause}
            GROUP BY event_date ORDER BY event_date
            """,
            params,
        ).df()
    finally:
        con.close()

    timeseries["event_date"] = timeseries["event_date"].astype(str)
    return {
        "window_start": start_s,
        "window_end": end_s,
        "filters": {"category": category, "region": region},
        "totals": {
            k: (
                int(v)
                if k in {"total_quantity", "txn_count", "promo_txn_count"}
                else float(v)
            )
            for k, v in totals.items()
        },
        "by_category": by_category.to_dict("records"),
        "by_region": by_region.to_dict("records"),
        "timeseries": timeseries.to_dict("records"),
    }
