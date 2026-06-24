"""Gold layer — the dimensional star schema (metadata-driven, mirrors silver).

Each gold table is a YAML job spec under ``jobs/gold/`` selecting a named transform
(one file per transform in this package), assembled by :mod:`.registry` and executed by
the shared engine :mod:`src.layer_job`. The only layer-specific glue lives here: the
default data roots and a ``run`` that binds the ``{silver, gold}`` roots::

    python -m src.run_job --layer gold --job dim_product
    python -m src.run_job --layer gold --job fact_sales
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from pyspark.sql import SparkSession

from src.audit import DEFAULT_AUDIT_DB
from src.layer_job import LayerJob, run as _run
from src.gold.registry import TRANSFORMS, job_from_spec

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SILVER = ROOT / "data" / "silver"
DEFAULT_GOLD = ROOT / "data" / "gold"


def run(
    job: LayerJob,
    date: dt.date | None = None,
    silver_root: Path = DEFAULT_SILVER,
    gold_root: Path = DEFAULT_GOLD,
    *,
    spark: SparkSession | None = None,
    audit_db: Path = DEFAULT_AUDIT_DB,
) -> dict[str, int]:
    """Run one gold job (reads silver + gold, writes gold). Gold jobs are incremental:
    dims MERGE on their surrogate key, facts upsert the rows that changed (CDF)."""
    roots = {"silver": Path(silver_root), "gold": Path(gold_root)}
    return _run(job, date, roots, "gold", spark=spark, audit_db=audit_db)


__all__ = ["run", "job_from_spec", "TRANSFORMS", "DEFAULT_SILVER", "DEFAULT_GOLD"]
