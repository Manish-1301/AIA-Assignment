"""Gold transform: Type 1 promotion dimension, INCREMENTAL (§0.3).

Reads only the silver ``promotions_clean`` rows whose content changed at this snapshot
(``snapshot_date == ds``, via ``mode: window, date_col: snapshot_date, lookback: 0``) —
that month's new promos — with a deterministic ``promo_sk`` (bounded on ``snapshot_date``,
not the now-wall-clock ``trans_timestamp``). Carries the flexible-match scope columns
(``sku`` NULL == category-level, ``category``, ``region``, ``start_date``/``end_date``)
and ``discount_pct`` that fact_sales resolves against (§0.4). Engine upserts on
``promo_sk`` with a ``compare: [row_hash]`` guard.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from src.utils import surrogate_key


def dim_promotion(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    dim = inputs["promotions"].select(
        surrogate_key("promo_id").alias("promo_sk"),
        "promo_id",
        "sku",
        "category",
        "region",
        "start_date",
        "end_date",
        "discount_pct",
        "promo_type",
        "row_hash",
    )
    return {"dim_promotion": dim}
