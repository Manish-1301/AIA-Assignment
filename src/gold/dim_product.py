"""Gold transform: SCD Type 2 product dimension — Option B (incremental).

PLAN.md §0.3. Reads ONLY this run's silver change-points (``product_clean`` filtered to
``snapshot_date == ds`` via ``mode: window, lookback: 0``) and shapes each into an *open*
version: deterministic ``product_sk = sha2(sku‖valid_from)``, ``valid_from = ds``,
``valid_to`` = high sentinel, ``is_current = true``, carrying the silver ``row_hash``. The
engine's ``write: scd2`` then performs the two-leg merge (close the prior current version,
open this one), reading only the gold current slice — no full-history re-derivation. A
discontinuation is just another change-point (``status = discontinued``); it opens a
terminal current version so historical/late sales still resolve to it.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils import surrogate_key

SCD_MAX = "9999-12-31"  # current version's open-ended valid_to
PRODUCT_ATTRS = [
    "category",
    "brand",
    "product_family",
    "package_size",
    "list_price",
    "launch_date",
    "discontinued_date",
    "status",
]


def dim_product(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    versions = (
        inputs["products"]
        .withColumn("valid_from", F.lit(date.isoformat()).cast("date"))
        .withColumn("valid_to", F.lit(SCD_MAX).cast("date"))
        .withColumn("is_current", F.lit(True))
        .withColumn(
            "product_sk",
            surrogate_key("sku", F.date_format("valid_from", "yyyy-MM-dd")),
        )
        .select(
            "product_sk",
            "sku",
            *PRODUCT_ATTRS,
            "valid_from",
            "valid_to",
            "is_current",
            "row_hash",
        )
    )
    return {"dim_product": versions}
