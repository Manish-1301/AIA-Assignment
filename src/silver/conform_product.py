"""Silver transform: SCD-2 change-points from the changes-only product_master feed.

Per PLAN.md §0.3 the bronze ``product_master`` feed is ALREADY changes-only (the genesis
seed + each Monday's launches / modifications / discontinuations), so every row in a
snapshot *is* a change-point — no diff against prior state is needed. This transform just
conforms types/casing, stamps ``snapshot_date = date``, and computes the ``row_hash``
content fingerprint over the tracked attributes. The engine INSERT-only merges on
``(sku, snapshot_date)`` so a re-run is a no-op; gold ``dim_product`` walks these
change-points into SCD-2 versions and uses ``row_hash`` to suppress no-op versions.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils import canonical_casing, row_hash

# The 8 catalog categories in canonical casing; bronze carries ~10% mis-cased.
CANONICAL_CATEGORIES = [
    "Beverages",
    "Snacks",
    "Dairy",
    "Bakery",
    "Frozen",
    "Household",
    "PersonalCare",
    "PetCare",
]
# Any change in a tracked attribute opens a new SCD-2 version (and changes row_hash).
# snapshot_date is EXCLUDED from the hash (content is compared across snapshots, §0.2).
TRACKED_ATTRS = [
    "category",
    "brand",
    "product_family",
    "package_size",
    "list_price",
    "launch_date",
    "discontinued_date",
    "status",
]


def conform_product(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    product_clean = (
        inputs["snapshot"]
        .withColumn(
            "category", canonical_casing(F.col("category"), CANONICAL_CATEGORIES)
        )
        .withColumn("brand", F.trim("brand"))
        .withColumn("product_family", F.trim("product_family"))
        .withColumn("package_size", F.trim("package_size"))
        .withColumn("list_price", F.col("list_price").cast("double"))
        .withColumn("launch_date", F.to_date("launch_date"))
        .withColumn(
            "discontinued_date",
            F.to_date(F.nullif(F.trim("discontinued_date"), F.lit(""))),
        )
        .withColumn("status", F.lower(F.trim("status")))
        .withColumn("snapshot_date", F.lit(date.isoformat()).cast("date"))
        .withColumn("row_hash", row_hash(*TRACKED_ATTRS))
        .select("sku", *TRACKED_ATTRS, "snapshot_date", "row_hash")
    )
    return {"product_clean": product_clean}
