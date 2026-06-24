"""Gold transform registry — maps each spec's ``transform:`` name to its task fn.

Each transform lives in its own file (``dim_product.py``, ``fact_sales.py``, …); this
module assembles them into the lookup the engine uses and builds a ``GoldJob`` from a
spec. File name = function name = the YAML ``transform:`` value.
"""

from __future__ import annotations

from src.layer_job import LayerJob
from src.gold.dim_date import dim_date
from src.gold.dim_product import dim_product
from src.gold.dim_promotion import dim_promotion
from src.gold.dim_store import dim_store
from src.gold.fact_sales import fact_sales
from src.gold.fact_sales_daily import fact_sales_daily

TRANSFORMS: dict[str, object] = {
    "dim_product": dim_product,
    "dim_store": dim_store,
    "dim_promotion": dim_promotion,
    "dim_date": dim_date,
    "fact_sales": fact_sales,
    "fact_sales_daily": fact_sales_daily,
}


def job_from_spec(spec: dict) -> LayerJob:
    """Build a :class:`~src.layer_job.LayerJob` from a job spec, resolving its transform."""
    return LayerJob(
        name=spec["name"],
        transform=TRANSFORMS[spec["transform"]],
        inputs=tuple(spec["inputs"]),
        outputs=tuple(spec["outputs"]),
        date_partition=spec.get("date_partition"),
        params=spec.get("params") or {},
    )
