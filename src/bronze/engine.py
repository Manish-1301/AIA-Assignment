"""Shared bronze-ingestion engine.

The bronze layer is deliberately *faithful to raw*: parse each source just enough
to land it as columnar Parquet, do **no cleaning** (mixed date formats, currency
variants, nulls, duplicates, referential gaps all flow through untouched for
silver), and stamp lineage. Each source keeps its own schema.

This module is the *engine*: the :class:`Source` descriptor, lineage stamping,
and the idempotent partition write (:func:`ingest`). Sources are not hand-written
modules anymore — they are declared as YAML job specs under ``jobs/bronze/`` and
turned into a :class:`Source` by :func:`src.bronze.readers.source_from_spec`,
then run through here by :mod:`src.run_job`. The per-source *parsing* lives in the
named reader strategies of :mod:`src.bronze.readers`.

Two source shapes
-----------------
* **Daily sales** (``pos_legacy``, ``pos_modern``, ``online``) — one file per
  business date, partitioned ``date=YYYY-MM-DD``.
* **Snapshot reference** (``product_master`` weekly, ``promotions`` monthly,
  ``store_reference`` quarterly) — periodic full re-dumps partitioned
  ``snapshot_date=YYYY-MM-DD``, landed verbatim so price/attribute drift history
  survives for silver/gold. ``seasonal_calendar`` is static (no partition).

Lineage stamped on every row: ``source_system``, ``source_file``, ``file_date``
(the date in the path; null for static), and ``trans_timestamp`` — the single
wall-clock load timestamp (PLAN.md §0.2; ``ingest_ts`` removed / folded into it).

Writes overwrite exactly one partition directory, so reruns/retries are
idempotent. Airflow drives one date per task.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.audit import DEFAULT_AUDIT_DB, record_ingestion
from src.spark_session import get_spark

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "data" / "raw"
DEFAULT_BRONZE = ROOT / "data" / "bronze"
LAYER = "bronze"

Reader = Callable[[SparkSession, str], DataFrame]


@dataclass(frozen=True)
class Source:
    """In-memory description of one bronze source (built from a YAML job spec)."""

    name: str  # source_system value + bronze output subdir
    reader: Reader  # (spark, file_path) -> raw DataFrame, native schema
    raw_subdir: str  # path under data/raw, e.g. "sales/pos_legacy" or "product_master"
    filename: (
        str  # "pos_legacy_{ymd}.csv" (daily) or "product_master.csv" (snapshot/static)
    )
    partition: str  # "date" | "snapshot_date" | "" (static, no partition)


def _with_lineage(
    df: DataFrame,
    source_name: str,
    source_file: str,
    file_date: str | None,
    load_ts: dt.datetime,
) -> DataFrame:
    # `trans_timestamp` = the single wall-clock moment the row was loaded (PLAN.md §0.2;
    # `ingest_ts` removed / folded in). Pure audit: it records when / which batch loaded the
    # row, drives no merge logic, and is excluded from `row_hash`.
    return (
        df.withColumn("source_system", F.lit(source_name))
        .withColumn("source_file", F.lit(source_file))
        .withColumn("file_date", F.lit(file_date))
        .withColumn("trans_timestamp", F.lit(load_ts.isoformat()).cast("timestamp"))
    )


def ingest(
    src: Source,
    date: dt.date | None,
    raw_root: Path = DEFAULT_RAW,
    bronze_root: Path = DEFAULT_BRONZE,
    *,
    spark: SparkSession | None = None,
    load_ts: dt.datetime | None = None,
    audit_db: Path = DEFAULT_AUDIT_DB,
) -> int:
    """Ingest one ``src`` for one ``date`` (None for the static source).

    Returns rows written (0 if nothing landed). On a successful write, appends an
    audit row (layer=bronze, table_name, last_process_date) so the watermark
    advances only when data actually lands — a no-op skip records nothing. Pass an
    existing ``spark`` to reuse a session (tests / a future combined driver); only
    sessions created here are stopped.
    """
    own_session = spark is None
    if own_session:
        spark = get_spark(f"cpg-bronze-{src.name}")
    if load_ts is None:
        load_ts = dt.datetime.now(dt.timezone.utc)

    try:
        if src.partition:  # partitioned source (daily or snapshot)
            date_str = date.isoformat()
            fname = src.filename.format(ymd=date.strftime("%Y%m%d"), date=date_str)
            src_path = (
                Path(raw_root) / src.raw_subdir / f"{src.partition}={date_str}" / fname
            )
            out = Path(bronze_root) / src.name / f"{src.partition}={date_str}"
        else:  # static source (seasonal_calendar): no partition, whole-table refresh
            date_str = None
            fname = src.filename
            src_path = Path(raw_root) / src.raw_subdir / fname
            out = Path(bronze_root) / src.name

        label = date_str or "static"
        if not src_path.exists():
            print(f"[bronze] {src.name} {label}: no landing file, skipping")
            return 0

        # trans_timestamp = wall-clock load moment (§0.2) — the single audit timestamp.
        df = _with_lineage(
            src.reader(spark, str(src_path)), src.name, fname, date_str, load_ts
        ).cache()
        n = df.count()  # cached -> the write below reuses the materialized rows
        df.write.mode("overwrite").parquet(str(out))
        df.unpersist()
        # Watermark advances only after a real write (static source -> NULL date).
        record_ingestion(LAYER, src.name, date, audit_db)
        print(f"[bronze] {src.name} {label}: wrote {n} rows -> {out}")
        return n
    finally:
        if own_session:
            spark.stop()
