"""Silver layer — metadata-driven clean/conform (mirrors bronze).

Each silver table is a YAML job spec under ``jobs/silver/`` selecting a named transform
(one file per transform in this package), assembled by :mod:`.registry` and executed by
the shared engine :mod:`src.layer_job`. The only layer-specific glue lives here: the
default data roots and a ``run`` that binds the ``{bronze, silver}`` roots::

    python -m src.run_job --layer silver --job product_clean
    python -m src.run_job --layer silver --job transactions --date 2024-04-01
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from pyspark.sql import SparkSession

from src.audit import DEFAULT_AUDIT_DB
from src.layer_job import LayerJob, run as _run
from src.silver.registry import TRANSFORMS, job_from_spec

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BRONZE = ROOT / "data" / "bronze"
DEFAULT_SILVER = ROOT / "data" / "silver"


def run(
    job: LayerJob,
    date: dt.date | None,
    bronze_root: Path = DEFAULT_BRONZE,
    silver_root: Path = DEFAULT_SILVER,
    *,
    spark: SparkSession | None = None,
    audit_db: Path = DEFAULT_AUDIT_DB,
) -> dict[str, int]:
    """Run one silver job (reads bronze + silver, writes silver)."""
    roots = {"bronze": Path(bronze_root), "silver": Path(silver_root)}
    return _run(job, date, roots, "silver", spark=spark, audit_db=audit_db)


__all__ = ["run", "job_from_spec", "TRANSFORMS", "DEFAULT_BRONZE", "DEFAULT_SILVER"]
