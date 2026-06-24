"""NL trend summary — compute the numbers in SQL, let the model write the prose.

The safe division of labour for "summarize sales trends": **DuckDB computes the aggregates
deterministically** (totals, per-category and per-region revenue, and a recent-vs-prior
period-over-period change), and **the model only narrates the table it is handed**. It never
sees raw rows and is told not to invent figures, so the summary can't drift from the data —
it just turns a correct table into a few sentences a business reader can act on.

Reads the ``gold.fact_sales_daily`` serving view read-only over the configured lookback
window. Returns both the prose and the underlying aggregates, so the API/UI can show the
narrative next to the table it came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd

from .client import LLMClient
from .config import LLMConfig


@dataclass
class SummaryResult:
    text: str
    window_start: str
    window_end: str
    aggregates: dict[str, pd.DataFrame] = field(default_factory=dict)


def _fetch_aggregates(cfg: LLMConfig) -> tuple[str, str, dict[str, pd.DataFrame]]:
    """Pull the deterministic trend aggregates from ``gold.fact_sales_daily``.

    Returns (window_start, window_end, {overall, by_category, by_region, category_trend}).
    The window is the last ``summary_lookback_days`` ending at the latest date on record;
    ``category_trend`` splits it into prior/recent halves for a period-over-period delta.
    """
    if not cfg.serving_db.exists():
        raise FileNotFoundError(
            f"serving DB not found at {cfg.serving_db} — build it with "
            "`uv run python -m src.serving.views`"
        )
    fact = f"{cfg.schema}.fact_sales_daily"
    con = duckdb.connect(str(cfg.serving_db), read_only=True)
    try:
        con.execute("INSTALL delta; LOAD delta;")
        end = con.execute(f"SELECT max(event_date) FROM {fact}").fetchone()[0]
        if end is None:
            raise ValueError(f"{fact} is empty — nothing to summarize")
        end = pd.Timestamp(end).date()
        start = end - pd.Timedelta(days=cfg.summary_lookback_days)
        mid = end - pd.Timedelta(days=cfg.summary_lookback_days // 2)
        # Exclude the unattributable NULL category/region DQ tail so the per-category and
        # per-region aggregates the model narrates match the rest of the platform (the API
        # metrics and forecast layers drop these rows too).
        win = (
            f"event_date > DATE '{start}' AND event_date <= DATE '{end}' "
            "AND category IS NOT NULL AND region IS NOT NULL"
        )

        overall = con.execute(
            f"""
            SELECT sum(net_revenue) AS net_revenue, sum(total_quantity) AS quantity,
                   sum(txn_count) AS transactions, sum(promo_txn_count) AS promo_transactions
            FROM {fact} WHERE {win}
            """
        ).df()
        by_category = con.execute(
            f"""
            SELECT category, sum(net_revenue) AS net_revenue, sum(total_quantity) AS quantity,
                   round(100.0 * sum(promo_txn_count) / nullif(sum(txn_count), 0), 1) AS promo_pct
            FROM {fact} WHERE {win}
            GROUP BY category ORDER BY net_revenue DESC
            """
        ).df()
        by_region = con.execute(
            f"""
            SELECT region, sum(net_revenue) AS net_revenue, sum(total_quantity) AS quantity
            FROM {fact} WHERE {win}
            GROUP BY region ORDER BY net_revenue DESC
            """
        ).df()
        halves = con.execute(
            f"""
            SELECT category,
                   sum(CASE WHEN event_date > DATE '{mid}' THEN net_revenue ELSE 0 END) AS recent,
                   sum(CASE WHEN event_date <= DATE '{mid}' THEN net_revenue ELSE 0 END) AS prior
            FROM {fact} WHERE {win}
            GROUP BY category
            """
        ).df()
    finally:
        con.close()

    halves["change_pct"] = (
        100.0
        * (halves["recent"] - halves["prior"])
        / halves["prior"].where(halves["prior"] != 0)
    ).round(1)
    category_trend = halves.sort_values("change_pct", ascending=False).reset_index(
        drop=True
    )
    aggregates = {
        "overall": overall,
        "by_category": by_category,
        "by_region": by_region,
        "category_trend": category_trend,
    }
    return str(start), str(end), aggregates


def _render(aggregates: dict[str, pd.DataFrame]) -> str:
    """Aggregates -> compact text the model narrates (CSV-ish, no index)."""
    blocks = []
    for name, df in aggregates.items():
        blocks.append(f"[{name}]\n{df.to_string(index=False)}")
    return "\n\n".join(blocks)


_SYSTEM = (
    "You are a CPG sales analyst. Write a concise trend summary (4-6 sentences) for a "
    "business reader, using ONLY the aggregate tables provided. Do not invent or estimate "
    "any numbers beyond what is shown. Call out the top categories and regions by revenue, "
    "the categories rising or falling most (category_trend, recent vs prior half of the "
    "window), and note where promotions are concentrated (promo_pct). Be specific and "
    "plain-spoken; no preamble, no bullet lists — just the summary."
)


def summarize_trends(client: LLMClient, cfg: LLMConfig | None = None) -> SummaryResult:
    """Compute the aggregates, then have the model narrate them into a trend summary."""
    cfg = cfg or LLMConfig()
    start, end, aggregates = _fetch_aggregates(cfg)
    user = (
        f"Sales aggregates for {start} to {end} (the most recent "
        f"{cfg.summary_lookback_days} days). Summarize the trends.\n\n{_render(aggregates)}"
    )
    text = client.complete(_SYSTEM, user)
    return SummaryResult(
        text=text, window_start=start, window_end=end, aggregates=aggregates
    )
