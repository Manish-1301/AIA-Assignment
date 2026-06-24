"""Generic metadata-driven transform engine — shared by silver and gold.

Bronze is special (a single source + lineage stamping, written as plain Parquet).
Silver and gold are structurally identical: load some declared **inputs** (from one or
more layers), run a named **transform**, and write the declared **outputs** as *Delta*
tables. Delta is what makes the layers incremental rather than full-rebuild — see
:mod:`src.delta_io`.

Inputs (``mode:``):

* ``full`` — the whole table (silver reference tables, dimensions for an as-of join).
* ``date`` — the run date's ``date=<ds>`` partition (silver reading a bronze sales day).
* ``window`` — a *bounded, point-in-time* slice of a Delta source: rows whose
  ``date_col`` (default ``event_date``) falls in ``[ds - lookback, ds]`` (``lookback``
  defaults to 5 days). This is how gold facts read silver: a run for date ``ds`` never
  sees data *after* ``ds`` (no future leakage), yet still re-processes the last few days
  so an up-to-``lookback``-day-late arrival lands in its correct partition. Replaces the
  earlier ``cdf`` read for facts (version-based CDF couldn't be date-bounded).
* ``cdf`` — only the rows that changed in a Delta source since this job last ran
  (Change Data Feed), so gold processes a small delta instead of all of history. The
  position is tracked per ``(job, source)`` in the audit DB; first run = full load.
  (No spec uses this today — kept for generality.)

Outputs (``write:``):

* ``overwrite`` — whole-table refresh (small conformed reference tables, ``dim_date``).
* ``replace_where`` — overwrite just the run date's partition (silver ``transactions``,
  idempotent per ``file_date``).
* ``merge`` — idempotent upsert on ``keys`` (SCD-2 dims on the surrogate key; facts on
  the natural key), with an optional ``prune`` partition predicate for partition pruning.

Input format is inferred from the source layer: ``bronze`` is Parquet, ``silver``/
``gold`` are Delta.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

from src.audit import (
    DEFAULT_AUDIT_DB,
    get_cdf_version,
    record_ingestion,
    set_cdf_version,
)
from src.delta_io import (
    is_delta,
    merge_scd2,
    merge_upsert,
    read_changes,
    write_overwrite,
)
from src.spark_session import get_spark

# A transform takes the loaded inputs (keyed as in the spec) and returns one
# DataFrame per declared output table.
Transform = Callable[..., dict[str, DataFrame]]


@dataclass(frozen=True)
class LayerJob:
    """In-memory description of one silver/gold job (built from a YAML job spec)."""

    name: str
    transform: Transform  # (spark, inputs, *, date, params) -> {table_name: DataFrame}
    inputs: tuple[
        dict, ...
    ]  # each: {key, layer, table, mode: full|date|cdf, [cdf_key]}
    outputs: tuple[
        dict, ...
    ]  # each: {table, write: overwrite|replace_where|merge, ...}
    date_partition: str | None  # set => date-driven job (requires a date)
    params: dict

    @property
    def needs_date(self) -> bool:
        # Date-driven if it writes a per-date partition OR reads a per-date/-snapshot
        # bronze partition (silver transactions = mode:date; reference jobs = mode:snapshot)
        # OR a bounded date window of a Delta source (gold facts = mode:window).
        return self.date_partition is not None or any(
            i.get("mode") in ("date", "snapshot", "window") for i in self.inputs
        )


def _input_format(layer: str) -> str:
    """Bronze is plain Parquet; silver/gold are Delta."""
    return "parquet" if layer == "bronze" else "delta"


def _load_input(
    spark: SparkSession,
    spec_in: dict,
    date: dt.date | None,
    roots: dict[str, Path],
    job_name: str,
    audit_db: Path,
) -> tuple[DataFrame | None, tuple[str, int] | None]:
    """Load one declared input.

    Returns ``(df, cdf_advance)`` where ``cdf_advance`` is ``(source_table, version)``
    to persist *after* a successful write (only for ``mode: cdf``), else ``None``.
    ``df`` is ``None`` for a CDF input with no new changes (the job is then a no-op).
    """
    layer = spec_in["layer"]
    base = roots[layer] / spec_in["table"]
    mode = spec_in.get("mode", "full")
    fmt = _input_format(layer)

    if mode in ("date", "snapshot"):
        if date is None:
            raise ValueError(
                f"input {spec_in['key']} is mode={mode} but no date was given"
            )
        part = "snapshot_date" if mode == "snapshot" else "date"
        return spark.read.format(fmt).load(
            str(base / f"{part}={date.isoformat()}")
        ), None

    if mode == "window":
        # Bounded point-in-time read: [ds - lookback, ds] on date_col. Never future data,
        # but re-reads the last `lookback` days so a late arrival upserts into its correct
        # partition. date_col is the partition column; compare it WITHOUT casting the column
        # so Delta/Spark pushes the predicate down to PARTITION PRUNING. (A cast on the
        # column defeats file-skipping → a full-table scan whose cost grows with history,
        # making a long backfill quadratic.)
        if date is None:
            raise ValueError(
                f"input {spec_in['key']} is mode=window but no date was given"
            )
        date_col = spec_in.get("date_col", "event_date")
        lookback = int(spec_in.get("lookback", 5))
        start = date - dt.timedelta(days=lookback)
        df = spark.read.format(fmt).load(str(base))
        col = F.col(date_col)
        if isinstance(df.schema[date_col].dataType, StringType):
            # bronze parquet path partition (string 'YYYY-MM-DD'): ISO dates sort
            # lexicographically == chronologically, so a string compare prunes correctly.
            lo, hi = start.isoformat(), date.isoformat()
        else:  # Delta date/timestamp-typed partition column: compare to date literals
            lo = F.lit(start.isoformat()).cast("date")
            hi = F.lit(date.isoformat()).cast("date")
        df = df.filter((col >= lo) & (col <= hi))
        return df, None

    if mode == "cdf":
        since = get_cdf_version(job_name, spec_in["table"], audit_db)
        keys = [spec_in["cdf_key"]] if spec_in.get("cdf_key") else None
        df, current = read_changes(spark, base, since, dedup_keys=keys)
        return df, (spec_in["table"], current)

    return spark.read.format(fmt).load(str(base)), None  # mode: full


def run(
    job: LayerJob,
    date: dt.date | None,
    roots: dict[str, Path],
    out_layer: str,
    *,
    spark: SparkSession | None = None,
    audit_db: Path = DEFAULT_AUDIT_DB,
) -> dict[str, int]:
    """Run one job: load inputs, transform, write each output, advance CDF watermarks.

    ``roots`` maps each layer name to its data root (so inputs resolve across layers and
    outputs land under ``roots[out_layer]``). Returns ``{table: rows}`` (empty when a CDF
    input had no new changes — a no-op). Pass an existing ``spark`` to reuse a session;
    only sessions created here are stopped.
    """
    if job.needs_date and date is None:
        raise ValueError(f"job '{job.name}' is date-driven; a date is required")

    own_session = spark is None
    if own_session:
        spark = get_spark(f"cpg-{out_layer}-{job.name}")

    try:
        inputs: dict[str, DataFrame] = {}
        cdf_advances: list[tuple[str, int]] = []
        for spec_in in job.inputs:
            # An optional input (e.g. a job reading its own prior output for incremental
            # SCD) is simply absent on the first run — skip it; the transform copes.
            if spec_in.get("optional") and not is_delta(
                spark, roots[spec_in["layer"]] / spec_in["table"]
            ):
                print(
                    f"[{out_layer}] {job.name}: optional input {spec_in['table']} not present yet; skipping it"
                )
                continue
            df, advance = _load_input(spark, spec_in, date, roots, job.name, audit_db)
            if df is None:  # CDF source with nothing new -> this job has no work
                print(
                    f"[{out_layer}] {job.name} {date or 'full'}: no new changes in "
                    f"{spec_in['table']}; skipping"
                )
                return {}
            inputs[spec_in["key"]] = df
            if advance is not None:
                cdf_advances.append(advance)

        results = job.transform(spark, inputs, date=date, params=job.params)

        # trans_timestamp = the wall-clock moment this run loaded the row (PLAN.md §0.2) —
        # the single audit timestamp, stamped on EVERY silver/gold table (insert AND update
        # via whenMatchedUpdateAll). Pure audit: drives no merge logic, excluded from
        # row_hash. Idempotency comes from MERGE/replaceWhere, not this value, so it may
        # legitimately differ across reruns; the row_hash compare guard still suppresses
        # no-op churn on the Type-1 dims (an unchanged row is never re-stamped).
        trans_ts = dt.datetime.now(dt.timezone.utc).isoformat()

        out_root = roots[out_layer]
        counts: dict[str, int] = {}
        for out in job.outputs:
            table = out["table"]
            write = out.get("write", "overwrite")
            partition = out.get("partition")
            target = out_root / table
            df = (
                results[table]
                .withColumn("trans_timestamp", F.lit(trans_ts).cast("timestamp"))
                .cache()
            )
            n = df.count()  # materialize once; the write reuses the cached rows

            if write == "replace_where":  # idempotent single-partition overwrite
                if date is None:
                    raise ValueError(
                        f"output {table} is write=replace_where but no date was given"
                    )
                where = f"{partition} = '{date.isoformat()}'"
                write_overwrite(df, target, partition_by=partition, replace_where=where)
                process_date = date
            elif write == "merge":  # idempotent upsert (Type-1 dims / fact natural key)
                merge_upsert(
                    spark,
                    df,
                    target,
                    keys=out["keys"],
                    partition_by=partition,
                    prune=out.get("prune"),
                    insert_only=out.get("insert_only", False),
                    compare_cols=out.get("compare"),
                )
                process_date = date if job.needs_date else None
            elif write == "scd2":  # SCD-2 Option B incremental (dim_product, §0.3)
                if date is None:
                    raise ValueError(
                        f"output {table} is write=scd2 but no date was given"
                    )
                merge_scd2(spark, df, target, business_key=out["business_key"], ds=date)
                process_date = date
            else:  # overwrite: whole-table refresh
                write_overwrite(df, target, partition_by=partition)
                process_date = date if job.needs_date else None

            df.unpersist()
            record_ingestion(out_layer, table, process_date, audit_db)
            counts[table] = n
            print(
                f"[{out_layer}] {table} {date or 'full'} ({write}): {n} rows -> {target}"
            )

        # Only advance CDF positions once every output landed (so a failed write reruns
        # the same source range next time rather than silently skipping it).
        for source_table, version in cdf_advances:
            set_cdf_version(job.name, source_table, version, audit_db)
        return counts
    finally:
        if own_session:
            spark.stop()
