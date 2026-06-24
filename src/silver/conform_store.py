"""Silver transform: conform one store-master snapshot (incremental, Type-1).

Reads ONE quarterly bronze snapshot (the run's ``date``) — only that quarter's opened /
closed store deltas — and types/trims it to one row per store_id, deriving the
point-in-time ``is_active = (closed_date IS NULL)`` indicator. The engine upserts on
store_id with a ``compare: [row_hash]`` guard (an "opened" row inserts; a "closed" row
updates the existing store's ``closed_date``/``is_active``), so a re-seen unchanged row
is skipped. dim_store stays Type-1.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils import row_hash

HASH_COLS = [
    "region",
    "city",
    "population",
    "climate_zone",
    "opened_date",
    "closed_date",
    "is_active",
]


def conform_store(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    store_clean = (
        inputs["snapshot"]
        .withColumn("region", F.initcap(F.trim("region")))
        .withColumn("city", F.trim("city"))
        .withColumn("population", F.col("population").cast("int"))
        .withColumn("climate_zone", F.trim("climate_zone"))
        .withColumn("opened_date", F.to_date("opened_date"))
        .withColumn(
            "closed_date", F.to_date(F.nullif(F.trim("closed_date"), F.lit("")))
        )
        .withColumn("is_active", F.col("closed_date").isNull())
        .withColumn("row_hash", row_hash(*HASH_COLS))
        # snapshot_date = this snapshot's date. The engine's compare guard only updates a
        # matched row (incl. snapshot_date) when row_hash changes, so snapshot_date advances
        # ONLY on a real change — gold's incremental dim read bounds on `snapshot_date == ds`
        # (replay-safe; the now-wall-clock trans_timestamp can't be used for that). Excluded
        # from row_hash (not in HASH_COLS) since it's lineage, not content.
        .withColumn("snapshot_date", F.lit(date.isoformat()).cast("date"))
        .select("store_id", *HASH_COLS, "row_hash", "snapshot_date")
    )
    return {"store_clean": store_clean}
