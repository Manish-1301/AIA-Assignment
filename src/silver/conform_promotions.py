"""Silver transform: conform one promotions snapshot (incremental, Type-1).

Reads ONE monthly bronze snapshot (the run's ``date``) — that month's NEW promos — and
types/trims to one row per promo_id. A blank ``sku`` means a category-level promo, so it
is normalized to NULL (gold's flexible promo match keys off ``sku IS NULL``). The engine
upserts on promo_id with a ``compare: [row_hash]`` guard so an unchanged re-sent promo is
skipped. dim_promotion stays Type-1.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils import row_hash

HASH_COLS = [
    "sku",
    "category",
    "region",
    "start_date",
    "end_date",
    "discount_pct",
    "promo_type",
]


def conform_promotions(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    promotions_clean = (
        inputs["snapshot"]
        .withColumn(
            "sku", F.nullif(F.trim("sku"), F.lit(""))
        )  # blank == category-level promo
        .withColumn("category", F.trim("category"))
        .withColumn("region", F.initcap(F.trim("region")))
        .withColumn("start_date", F.to_date("start_date"))
        .withColumn("end_date", F.to_date("end_date"))
        .withColumn("discount_pct", F.col("discount_pct").cast("double"))
        .withColumn("promo_type", F.upper(F.trim("promo_type")))
        .withColumn("row_hash", row_hash(*HASH_COLS))
        # snapshot_date = this snapshot's date. The engine's compare guard only updates a
        # matched row (incl. snapshot_date) when row_hash changes, so snapshot_date advances
        # ONLY on a real change — gold's incremental dim read bounds on `snapshot_date == ds`
        # (replay-safe; the now-wall-clock trans_timestamp can't be used for that). Excluded
        # from row_hash (not in HASH_COLS) since it's lineage, not content.
        .withColumn("snapshot_date", F.lit(date.isoformat()).cast("date"))
        .select("promo_id", *HASH_COLS, "row_hash", "snapshot_date")
    )
    return {"promotions_clean": promotions_clean}
