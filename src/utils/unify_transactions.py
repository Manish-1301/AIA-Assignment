"""Silver transform: unify the 3 sales sources into transactions_clean (+ quarantine).

Canonicalize each source (rename columns, parse the mixed per-source timestamp formats),
union, normalize currency, derive ``event_date``, dedup retry duplicates, and split
invalid rows to ``quarantine`` (kept with a ``reject_reasons`` array, never dropped).

Per PLAN.md §0.3 silver transactions reads ONLY the three bronze sales feeds — it does
NOT join the reference tables: ``region`` for POS rows and promo enrichment are resolved
downstream in gold (against ``dim_store`` and the flexible promo match), and unknown
sku/store referential gaps flow through to gold (no matching dim) rather than being
quarantined here. Validation is therefore purely structural.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.utils import normalize_currency, parse_timestamp, row_hash

# Per-source timestamp formats (default + the injected alternate). Parsing is per-source —
# knowing the source disambiguates dd/MM (legacy alt) from MM/dd (modern default).
LEGACY_TS_FORMATS = ["yyyy-MM-dd HH:mm:ss", "dd/MM/yyyy HH:mm"]
MODERN_TS_FORMATS = ["MM/dd/yyyy HH:mm:ss", "yyyy-MM-dd HH:mm:ss"]
ONLINE_TS_FORMATS = ["yyyy-MM-dd'T'HH:mm:ss'Z'"]

# Canonical pre-validation schema every source maps onto before union. Raw copies
# (raw_*) are carried so the quarantine table can show *why* a row failed.
CANON_COLS = [
    "transaction_id",
    "event_ts",
    "sku",
    "store_id",
    "region",
    "channel",
    "quantity",
    "unit_price",
    "discount",
    "currency_raw",
    "source_system",
    "file_date",
    "trans_timestamp",
    "source_file",
    "raw_quantity",
    "raw_unit_price",
    "raw_event_ts",
]

# Payload columns for the content fingerprint (excl. key / lineage / trans_timestamp).
HASH_COLS = [
    "sku",
    "store_id",
    "region",
    "channel",
    "quantity",
    "unit_price",
    "discount",
    "currency",
    "event_ts",
]


def _canon_pos(df, *, id_col, ts_col, qty_col, price_col, ts_formats, has_discount):
    """Map a POS source (legacy/modern) onto the canonical pre-validation schema."""
    discount = (
        F.coalesce(F.col("discount").try_cast("double"), F.lit(0.0))
        if has_discount
        else F.lit(0.0)
    )
    return df.select(
        F.col(id_col).alias("transaction_id"),
        parse_timestamp(F.col(ts_col), ts_formats).alias("event_ts"),
        F.col("sku"),
        F.col("store_id"),
        F.lit(None)
        .cast("string")
        .alias("region"),  # POS region resolved at gold (dim_store)
        F.lit("store").alias("channel"),
        F.col(qty_col)
        .try_cast("int")
        .alias("quantity"),  # bad/empty -> null -> quarantine
        F.col(price_col).try_cast("double").alias("unit_price"),
        discount.alias("discount"),
        F.col("currency").alias("currency_raw"),
        "source_system",
        "file_date",
        "trans_timestamp",
        "source_file",
        F.col(qty_col).cast("string").alias("raw_quantity"),
        F.col(price_col).cast("string").alias("raw_unit_price"),
        F.col(ts_col).cast("string").alias("raw_event_ts"),
    )


def unify_transactions(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    legacy = _canon_pos(
        inputs["pos_legacy"],
        id_col="transaction_id",
        ts_col="timestamp",
        qty_col="quantity",
        price_col="unit_price",
        ts_formats=LEGACY_TS_FORMATS,
        has_discount=False,
    )
    modern = _canon_pos(
        inputs["pos_modern"],
        id_col="txn_id",
        ts_col="event_time",
        qty_col="qty",
        price_col="price",
        ts_formats=MODERN_TS_FORMATS,
        has_discount=True,
    )
    online = inputs["online"].select(
        F.concat_ws("-", F.col("order_id"), F.col("item_index")).alias(
            "transaction_id"
        ),
        parse_timestamp(F.col("order_ts"), ONLINE_TS_FORMATS).alias("event_ts"),
        F.col("sku"),
        F.lit(None).cast("string").alias("store_id"),  # online has no store
        F.col("customer_region").alias("region"),  # online carries its own region
        F.lit("online").alias("channel"),
        F.col("quantity").try_cast("int").alias("quantity"),
        F.col("unit_price").try_cast("double").alias("unit_price"),
        F.coalesce(F.col("discount").try_cast("double"), F.lit(0.0)).alias("discount"),
        F.col("currency").alias("currency_raw"),
        "source_system",
        "file_date",
        "trans_timestamp",
        "source_file",
        F.col("quantity").cast("string").alias("raw_quantity"),
        F.col("unit_price").cast("string").alias("raw_unit_price"),
        F.col("order_ts").cast("string").alias("raw_event_ts"),
    )

    unioned = (
        legacy.unionByName(modern)
        .select(CANON_COLS)
        .unionByName(online.select(CANON_COLS))
    )

    # clean-in-place: currency + derive event_date from the parsed timestamp; type
    # file_date (bronze lineage string) to DATE so it is a real silver partition column.
    u = (
        unioned.withColumn("currency", normalize_currency(F.col("currency_raw")))
        .withColumn(
            "region", F.when(F.col("region").isNotNull(), F.initcap(F.trim("region")))
        )
        .withColumn("event_date", F.to_date("event_ts"))
        .withColumn("file_date", F.to_date("file_date"))
        .drop("currency_raw")
    )

    # dedup retry duplicates: same transaction_id, keep the latest-arriving copy. A dup may
    # now land in a different file than its original (independent delivery offset), so order
    # by file_date then trans_timestamp (the bronze wall-clock load moment — later load wins).
    dedup_w = Window.partitionBy("transaction_id").orderBy(
        F.col("file_date").desc(),
        F.col("trans_timestamp").desc(),
        F.col("source_file").desc(),
    )
    u = u.withColumn("_rn", F.row_number().over(dedup_w)).filter("_rn = 1").drop("_rn")

    # validate (structural only): collect failed rules into reject_reasons (nulls removed).
    is_store = F.col("channel") == "store"
    reasons = F.array_except(
        F.array(
            F.when(is_store & F.col("store_id").isNull(), F.lit("null_store_id")),
            F.when(
                F.col("quantity").isNull() | (F.col("quantity") <= 0),
                F.lit("invalid_quantity"),
            ),
            F.when(F.col("event_ts").isNull(), F.lit("unparseable_timestamp")),
        ),
        F.array(F.lit(None).cast("string")),
    )
    validated = u.withColumn("reject_reasons", reasons)
    clean = validated.filter(F.size("reject_reasons") == 0)
    rejected = validated.filter(F.size("reject_reasons") > 0)

    transactions_clean = clean.select(
        "transaction_id",
        "event_ts",
        "event_date",
        "sku",
        "store_id",
        "region",
        "channel",
        "quantity",
        "unit_price",
        "discount",
        "currency",
        "source_system",
        "file_date",
        "trans_timestamp",
        row_hash(*HASH_COLS).alias("row_hash"),
    )
    quarantine = rejected.select(
        "transaction_id",
        "source_system",
        "channel",
        "sku",
        "store_id",
        "region",
        "raw_quantity",
        "raw_unit_price",
        "raw_event_ts",
        "currency",
        "event_ts",
        "event_date",
        "reject_reasons",
        "file_date",
        "trans_timestamp",
        "source_file",
    )
    return {"transactions_clean": transactions_clean, "quarantine": quarantine}
