"""Gold transform: transaction-line fact (PLAN.md §0.3/§0.4).

* Product joined **AS-OF** ``event_date`` against SCD-2 ``dim_product``
  (``event_date BETWEEN valid_from AND valid_to``) -> ``product_sk`` + the as-of category.
* ``region`` resolved from ``dim_store`` for POS rows (online carries its own region).
* **Flexible promo match**: a line matches a promo when ``event_date`` is in the promo
  window, region matches, and (``promo.sku = line.sku`` OR ``promo.sku IS NULL AND
  promo.category = line.category``). Ties broken by a deterministic total order —
  sku-level > category-level, then highest ``discount_pct``, then ``promo_id`` — so exactly
  one ``promo_sk`` wins; ``promo_match_count`` records how many matched (a DQ signal).
* ``discount_amount`` uses the feed's discount when present (modern/online), else the
  matched promo's ``discount_pct`` (legacy POS sends none). ``is_promo`` = a promo matched.

Partitioned by ``event_date``; MERGEd on ``transaction_id``.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def fact_sales(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    tx = inputs["transactions"]
    prod = inputs["products"].select(
        "product_sk",
        F.col("sku").alias("_p_sku"),
        F.col("category").alias("_p_category"),
        "valid_from",
        "valid_to",
    )
    store = inputs["stores"].select(
        "store_sk",
        F.col("store_id").alias("_s_id"),
        F.col("region").alias("_store_region"),
    )
    dates = inputs["dates"].select("date_sk", F.col("date").alias("_d_date"))

    asof = (
        (tx["sku"] == prod["_p_sku"])
        & (tx["event_date"] >= prod["valid_from"])
        & (tx["event_date"] <= prod["valid_to"])
    )
    base = (
        tx.join(prod, asof, "left")
        .join(store, tx["store_id"] == store["_s_id"], "left")
        .join(dates, tx["event_date"] == dates["_d_date"], "left")
        .withColumn("region", F.coalesce(tx["region"], F.col("_store_region")))
        .select(
            "transaction_id",
            "product_sk",
            "store_sk",
            "date_sk",
            "event_date",
            "channel",
            "source_system",
            "region",
            F.col("_p_category").alias("category"),
            "sku",
            "quantity",
            "unit_price",
            "discount",
        )
    ).cache()

    # ---- flexible promo match + deterministic tie-break (§0.4) ----
    promos = inputs["promotions"].select(
        "promo_sk",
        F.col("promo_id").alias("_pr_id"),
        F.col("sku").alias("_pr_sku"),
        F.col("category").alias("_pr_cat"),
        F.col("region").alias("_pr_region"),
        F.col("start_date").alias("_pr_start"),
        F.col("end_date").alias("_pr_end"),
        F.col("discount_pct").alias("_pr_disc"),
    )
    cand = base.select("transaction_id", "sku", "category", "region", "event_date")
    cond = (
        (cand["event_date"] >= promos["_pr_start"])
        & (cand["event_date"] <= promos["_pr_end"])
        & (cand["region"] == promos["_pr_region"])
        & (
            (promos["_pr_sku"] == cand["sku"])
            | (promos["_pr_sku"].isNull() & (promos["_pr_cat"] == cand["category"]))
        )
    )
    matches = cand.join(F.broadcast(promos), cond, "inner")
    order = Window.partitionBy("transaction_id").orderBy(
        F.when(F.col("_pr_sku").isNotNull(), F.lit(1))
        .otherwise(F.lit(0))
        .desc(),  # specificity
        F.col("_pr_disc").desc(),  # best deal within a level
        F.col("_pr_id").desc(),  # final deterministic tiebreak
    )
    winner = (
        matches.withColumn("_rk", F.row_number().over(order))
        .filter("_rk = 1")
        .select("transaction_id", "promo_sk", F.col("_pr_disc").alias("promo_disc"))
    )
    counts = matches.groupBy("transaction_id").agg(
        F.count("*").alias("promo_match_count")
    )

    f = (
        base.join(winner, "transaction_id", "left")
        .join(counts, "transaction_id", "left")
        .withColumn("promo_match_count", F.coalesce("promo_match_count", F.lit(0)))
        .withColumn("is_promo", F.col("promo_sk").isNotNull())
    )

    gross = F.col("quantity") * F.col("unit_price")
    disc_pct = F.when(F.col("discount") > 0, F.col("discount")).otherwise(
        F.coalesce(F.col("promo_disc"), F.lit(0.0))
    )
    discount_amount = gross * disc_pct
    fact = f.select(
        "transaction_id",
        "product_sk",
        "store_sk",
        "date_sk",
        "promo_sk",
        "region",
        "category",
        "channel",
        "is_promo",
        "promo_match_count",
        "source_system",
        "quantity",
        F.round(gross, 2).alias("gross_revenue"),
        F.round(discount_amount, 2).alias("discount_amount"),
        F.round(gross - discount_amount, 2).alias("net_revenue"),
        "event_date",  # partition column
    )
    return {"fact_sales": fact}
