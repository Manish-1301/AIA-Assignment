"""Shared SparkSession factory for the CPG medallion pipeline.

One place to keep the local-mode tuning so every job (bronze/silver/gold) and
the tests build an identically-configured session. Sized for a single box per
the plan: local mode, 4 GB driver, modest shuffle parallelism, UTC throughout.
"""

from __future__ import annotations

import os

from pyspark.sql import SparkSession

# Each job is its own local-mode driver, and Airflow's cpg_spark pool caps how many
# run at once. Keep (pool slots x this heap) under the box's RAM. Override per-host
# without touching code, e.g. SPARK_DRIVER_MEMORY=2g on an 8 GB Mac.
_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "4g")

# Delta Lake powers the merge-capable silver/gold tables. The ``_4.1`` artifact pairs
# with Spark 4.1.x and must match the installed ``delta-spark`` (4.3.0). Resolved via
# Ivy on the first local run (cached in ~/.ivy2); the Airflow image bakes the jars so
# containers need no network. Set ``SPARK_DELTA_JARS`` to a path to skip the download.
DELTA_VERSION = "4.3.0"
DELTA_PACKAGE = f"io.delta:delta-spark_4.1_2.13:{DELTA_VERSION}"


def get_spark(
    app_name: str = "cpg-pipeline", *, local_threads: str = "*"
) -> SparkSession:
    """Build (or fetch) the shared local SparkSession (Delta-enabled).

    Args:
        app_name: shows up in the Spark UI / logs; one per job is nice.
        local_threads: ``"*"`` uses all cores; pass ``"1"`` for deterministic tests.
    """
    builder = (
        SparkSession.builder.appName(app_name)
        .master(f"local[{local_threads}]")
        .config("spark.driver.memory", _DRIVER_MEMORY)
        # Business dates are timezone-agnostic; pin everything to UTC so parsing
        # and current_timestamp() are reproducible regardless of the host TZ.
        .config("spark.sql.session.timeZone", "UTC")
        # Local box: the default 200 shuffle partitions just makes tiny tasks.
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.showConsoleProgress", "false")
        # Delta Lake: SQL extension + catalog so DeltaTable / MERGE / time-travel work.
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # Every new Delta table gets Change Data Feed by default — gold reads only the
        # silver rows that changed (incremental) instead of rescanning history.
        .config(
            "spark.databricks.delta.properties.defaults.enableChangeDataFeed", "true"
        )
        # Dynamic partition overwrite: a partition-scoped write replaces only the
        # partitions it touches (used by replaceWhere / affected-date rebuilds).
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
    )
    # Prefer pre-baked jars (container) over an Ivy fetch when a path is provided.
    # SPARK_DELTA_JARS may be a comma-separated list or a glob (e.g. ".../jars/*.jar");
    # a glob is expanded here so a baked Ivy/jars dir can be pointed at directly. Using
    # spark.jars (not spark.jars.packages) skips Ivy entirely at runtime — no resolution
    # cache writes (which fail when the container UID != the image's build UID) and no
    # network.
    delta_jars = os.environ.get("SPARK_DELTA_JARS")
    if delta_jars:
        if any(ch in delta_jars for ch in "*?[") and "," not in delta_jars:
            import glob

            delta_jars = ",".join(sorted(glob.glob(delta_jars)))
        builder = builder.config("spark.jars", delta_jars)
    else:
        builder = builder.config("spark.jars.packages", DELTA_PACKAGE)
    return builder.getOrCreate()
