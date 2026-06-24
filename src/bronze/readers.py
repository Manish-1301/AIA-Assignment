"""Named, parameterized reader strategies — the *code* a job spec selects.

A bronze job spec (YAML) is pure metadata except for one thing it cannot hold:
the actual parsing of a source. The three sales sources genuinely parse
differently, so that logic lives here as a small registry of named strategies a
spec picks by name (``reader:``) and tunes via ``params:``. Everything else
(paths, partition, schedule, arrival window) stays declarative in the YAML.

Each strategy has signature ``(spark, path, **params) -> DataFrame`` and returns
the source's *native* schema; lineage and the idempotent write are added by the
shared engine in :mod:`.engine`.
"""

from __future__ import annotations

from functools import partial

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.bronze.engine import Source


def csv_raw(spark: SparkSession, path: str) -> DataFrame:
    """Header CSV read all-string, so raw values survive verbatim (no coercion)."""
    return spark.read.option("header", True).option("inferSchema", False).csv(path)


def csv_schema_drift(
    spark: SparkSession, path: str, *, columns: list[str]
) -> DataFrame:
    """All-string CSV with a fixed column list; pad any missing column null.

    Handles temporal schema drift (e.g. pos_modern's ``discount`` only appears
    after the 2025-01-01 POS upgrade): detect by *presence*, pad pre-cutover days
    null, and project to ``columns`` so every partition shares one stable schema.
    """
    df = csv_raw(spark, path)
    for col in columns:
        if col not in df.columns:
            df = df.withColumn(col, F.lit(None).cast("string"))
    return df.select(*columns)


def json_explode(
    spark: SparkSession,
    path: str,
    *,
    keep: list[str],
    explode: str,
    item_fields: list[str],
    item_index: str = "item_index",
) -> DataFrame:
    """Newline-delimited JSON exploded to line-item grain.

    ``keep`` top-level order columns are carried through; the ``explode`` array is
    posexploded (its position kept as ``item_index`` for line identity) and each
    of ``item_fields`` is flattened out of the struct. JSON-native types are
    preserved; unification is silver's job.
    """
    raw = spark.read.json(path)
    exploded = raw.select(*keep, F.posexplode(explode).alias(item_index, "item"))
    return exploded.select(
        *keep,
        item_index,
        *[F.col(f"item.{f}").alias(f) for f in item_fields],
    )


# reader name (as written in a job spec) -> strategy callable
READERS = {
    "csv_raw": csv_raw,
    "csv_schema_drift": csv_schema_drift,
    "json_explode": json_explode,
}


def source_from_spec(spec: dict) -> Source:
    """Build a :class:`Source` from a job-spec dict, resolving + binding its reader.

    ``params`` are bound onto the named reader so the engine still calls a plain
    ``(spark, path)`` callable. ``partition: none`` (static source) maps to the
    engine's empty-string "no partition" convention.
    """
    base = READERS[spec["reader"]]
    params = spec.get("params") or {}
    reader = partial(base, **params) if params else base

    partition = spec.get("partition", "date")
    if partition in (None, "none"):
        partition = ""

    return Source(
        name=spec["name"],
        reader=reader,
        raw_subdir=spec["raw_subdir"],
        filename=spec["filename"],
        partition=partition,
    )
