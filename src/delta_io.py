"""Delta Lake write strategies + Change Data Feed helpers (silver/gold only).

Plain Parquet (bronze) can't upsert, so silver/gold are Delta tables. That buys two
things the medallion needs to be *incremental* rather than full-rebuild:

* **MERGE** — idempotent upserts: SCD-2 dimensions (merge on the deterministic
  surrogate key) and fact rows (merge on the natural key). Late-arriving rows simply
  upsert into their correct partition instead of forcing a whole-table rebuild.
* **Change Data Feed (CDF)** — gold reads only the silver rows that changed since it
  last ran (a small delta) instead of rescanning all of history. CDF is on by default
  for every Delta table we create (``spark_session`` sets the table-property default).

These are the named *writer strategies* and the CDF read the metadata-driven engine
(:mod:`src.layer_job`) dispatches to from each spec's ``write:`` / ``mode: cdf``.
"""

from __future__ import annotations

from pathlib import Path

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

# Metadata columns Delta prepends to a change-feed read; stripped before we MERGE.
_CDF_COLS = ["_change_type", "_commit_version", "_commit_timestamp"]


def is_delta(spark: SparkSession, path: Path) -> bool:
    """True if ``path`` is an existing Delta table (False when it doesn't exist yet)."""
    return DeltaTable.isDeltaTable(spark, str(path))


def write_overwrite(
    df: DataFrame,
    path: Path,
    *,
    partition_by: str | None = None,
    replace_where: str | None = None,
) -> None:
    """Overwrite a Delta table (whole table, or a single partition via ``replace_where``).

    ``replace_where`` (e.g. ``"file_date = '2024-04-01'"``) makes the overwrite touch
    only the matching partition — the idempotent per-date write silver transactions use,
    now ACID. The partition column must stay in ``df`` (Delta stores + filters on it).
    """
    w = df.write.format("delta").mode("overwrite")
    if partition_by:
        w = w.partitionBy(partition_by)
    if replace_where:
        w = w.option("replaceWhere", replace_where)
    w.save(str(path))


def merge_upsert(
    spark: SparkSession,
    df: DataFrame,
    path: Path,
    *,
    keys: list[str],
    partition_by: str | None = None,
    prune: str | None = None,
    insert_only: bool = False,
    compare_cols: list[str] | None = None,
) -> None:
    """Idempotent upsert: create the table on first write, else ``MERGE`` on ``keys``.

    Matched rows are updated, unmatched inserted — so SCD-2 dimensions (key = surrogate
    key) and facts (key = natural key) converge to the recomputed source. Two knobs keep
    the Change Data Feed *clean* (only genuinely-changed rows emit events, so downstream
    consumers stay incremental):

    * ``insert_only`` — never update matched rows, only insert new keys. For immutable
      append-style outputs like product SCD **change-points** (key = ``sku, snapshot_date``):
      re-running the same snapshot matches existing rows and leaves them untouched.
    * ``compare_cols`` — for Type-1 upserts (store/promo), only update a matched row when
      one of these columns actually differs (null-safe ``<=>``); an unchanged row re-seen
      in a later full-dump snapshot is skipped instead of re-written.

    ``prune`` names a partition column added to the match condition so Delta prunes to the
    touched partitions instead of scanning the whole table — what keeps MERGE cheap.
    """
    if not is_delta(spark, path):  # first write: just create the table
        w = df.write.format("delta").mode("overwrite")
        if partition_by:
            w = w.partitionBy(partition_by)
        w.save(str(path))
        return

    cond = [f"t.{k} = s.{k}" for k in keys]
    if prune:
        cond.append(f"t.{prune} = s.{prune}")
    target = DeltaTable.forPath(spark, str(path))
    builder = target.alias("t").merge(df.alias("s"), " AND ".join(cond))
    if not insert_only:
        if compare_cols:  # update only when something actually changed (clean CDF)
            change = " OR ".join(f"NOT (t.{c} <=> s.{c})" for c in compare_cols)
            builder = builder.whenMatchedUpdateAll(condition=change)
        else:
            builder = builder.whenMatchedUpdateAll()
    builder.whenNotMatchedInsertAll().execute()


def merge_scd2(
    spark: SparkSession,
    incoming: DataFrame,
    path: Path,
    *,
    business_key: str,
    ds,
) -> None:
    """SCD-2 **Option B** (incremental) merge — PLAN.md §0.3.

    ``incoming`` is this snapshot's change-points already shaped as *open* versions
    (``<business_key>``, attrs, ``valid_from = ds``, ``valid_to`` = high sentinel,
    ``is_current = true``, ``row_hash``, ``trans_timestamp`` + the deterministic
    ``product_sk = sha2(key‖valid_from)``). We read only the **current slice** of the
    target (``is_current = true``) for the affected keys, then a single two-leg /
    null-``mergeKey`` Delta MERGE closes the prior version and opens the new one:

    * **open leg** (``mergeKey = NULL``) → never matches → INSERT the new version.
    * **close leg** (``mergeKey = prior product_sk``) → matches the current row →
      UPDATE ``is_current = false, valid_to = ds - 1``.

    ``row_hash`` is the idempotency guard: staging is filtered to genuinely-changed keys
    (``cur_hash <> row_hash``), so a re-run of ``ds`` yields empty staging (no-op) instead
    of inserting a duplicate ``product_sk``. An out-of-order change-point
    (``ds <= current valid_from``) is dropped rather than corrupting the dimension.
    """
    if not is_delta(spark, path):  # first write (e.g. genesis seed): all open versions
        incoming.write.format("delta").mode("overwrite").save(str(path))
        return

    target = DeltaTable.forPath(spark, str(path))
    current = (
        target.toDF()
        .filter("is_current = true")
        .select(
            F.col(business_key).alias("_bk"),
            F.col("row_hash").alias("_cur_hash"),
            F.col("product_sk").alias("_cur_sk"),
            F.col("valid_from").alias("_cur_vf"),
        )
    )
    ds_lit = F.lit(ds.isoformat()).cast("date")
    j = incoming.join(current, incoming[business_key] == F.col("_bk"), "left")
    # out-of-order guard, then keep only genuinely-changed keys (new or different hash)
    j = j.filter(F.col("_cur_vf").isNull() | (ds_lit > F.col("_cur_vf")))
    changed = j.filter(
        F.col("_cur_hash").isNull() | (F.col("_cur_hash") != F.col("row_hash"))
    )

    tcols = incoming.columns
    types = {f.name: f.dataType for f in incoming.schema}
    open_leg = changed.select(
        F.lit(None).cast("string").alias("mergeKey"),
        F.lit(None).cast("date").alias("close_valid_to"),
        *[changed[c] for c in tcols],
    )
    close_leg = changed.filter(F.col("_cur_sk").isNotNull()).select(
        F.col("_cur_sk").alias("mergeKey"),
        F.date_sub(ds_lit, 1).alias("close_valid_to"),
        *[F.lit(None).cast(types[c]).alias(c) for c in tcols],
    )
    staged = open_leg.unionByName(close_leg)

    (
        target.alias("t")
        .merge(staged.alias("s"), "t.product_sk = s.mergeKey AND t.is_current = true")
        .whenMatchedUpdate(
            set={"is_current": F.lit(False), "valid_to": F.col("s.close_valid_to")}
        )
        .whenNotMatchedInsert(values={c: F.col(f"s.{c}") for c in tcols})
        .execute()
    )


def latest_version(spark: SparkSession, path: Path) -> int:
    """The Delta table's current commit version (its newest snapshot)."""
    return (
        DeltaTable.forPath(spark, str(path))
        .history(1)
        .select("version")
        .collect()[0][0]
    )


def read_changes(
    spark: SparkSession,
    path: Path,
    since_version: int | None,
    *,
    dedup_keys: list[str] | None = None,
) -> tuple[DataFrame | None, int]:
    """Rows changed *after* ``since_version`` plus the table's current version.

    * ``since_version is None`` → initial load: the whole current table (caller upserts
      it all).
    * ``since_version >= current`` → ``(None, current)``: nothing new, caller skips.
    * otherwise → the CDF rows committed after ``since_version`` (latest image per row).

    ``dedup_keys`` collapses a key touched across several commits in the range to its
    latest image, so a downstream single-target MERGE never sees duplicate source rows.
    """
    current = latest_version(spark, path)
    if since_version is None:
        return spark.read.format("delta").load(str(path)), current
    if since_version >= current:
        return None, current

    changes = (
        spark.read.format("delta")
        .option("readChangeFeed", "true")
        .option("startingVersion", since_version + 1)
        .load(str(path))
        .filter(F.col("_change_type").isin("insert", "update_postimage"))
    )
    if dedup_keys:
        w = Window.partitionBy(*dedup_keys).orderBy(F.col("_commit_version").desc())
        changes = (
            changes.withColumn("_rn", F.row_number().over(w))
            .filter("_rn = 1")
            .drop("_rn")
        )
    return changes.drop(*_CDF_COLS), current
