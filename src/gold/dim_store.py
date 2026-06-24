"""Gold transform: Type 1 store dimension (current state), INCREMENTAL (§0.3).

Reads only the silver ``store_clean`` rows whose content changed at this snapshot
(``snapshot_date == ds``, via ``mode: window, date_col: snapshot_date, lookback: 0``) —
that quarter's opened/closed deltas — and shapes a Type-1 row with a deterministic
``store_sk`` (bounded on ``snapshot_date``, not the now-wall-clock ``trans_timestamp``). The
engine upserts on ``store_sk`` with a ``compare: [row_hash]`` guard. On a non-snapshot day
the read is empty -> no-op.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from src.utils import surrogate_key


def dim_store(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    dim = inputs["stores"].select(
        surrogate_key("store_id").alias("store_sk"),
        "store_id",
        "region",
        "city",
        "population",
        "climate_zone",
        "opened_date",
        "closed_date",
        "is_active",
        "row_hash",
    )
    return {"dim_store": dim}
