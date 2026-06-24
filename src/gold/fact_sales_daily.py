"""Gold transform: daily aggregate at event_date x category x region (forecast input).

Per-date and point-in-time: ``facts`` is a bounded window of ``fact_sales`` —
``event_date`` in ``[ds-4, ds]`` (``mode: window`` in the spec) — i.e. all rows of the
last few days and never anything after ``ds``. We recompute each of those days' aggregate
and MERGE on ``[event_date, category, region]``. ``category`` is carried on ``fact_sales``
already (the as-of product category), so no dim join is needed. Measures: total_quantity,
gross/discount/net revenue, txn_count, promo_txn_count, promo_net_revenue.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def fact_sales_daily(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    daily = (
        inputs["facts"]
        .groupBy("event_date", "category", "region")
        .agg(
            F.sum("quantity").alias("total_quantity"),
            F.round(F.sum("gross_revenue"), 2).alias("gross_revenue"),
            F.round(F.sum("discount_amount"), 2).alias("discount_amount"),
            F.round(F.sum("net_revenue"), 2).alias("net_revenue"),
            F.count("*").alias("txn_count"),
            F.sum(F.when(F.col("is_promo"), 1).otherwise(0)).alias("promo_txn_count"),
            F.round(
                F.sum(F.when(F.col("is_promo"), F.col("net_revenue")).otherwise(0.0)), 2
            ).alias("promo_net_revenue"),
        )
    )
    return {"fact_sales_daily": daily}
