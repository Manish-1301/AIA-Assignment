"""Silver transform registry — maps each spec's ``transform:`` name to its task fn.

Each transform lives in its own file (``conform_product.py``, ``unify_transactions.py``,
…); this module just assembles them into the lookup the engine uses and builds a
``SilverJob`` from a spec. File name = function name = the YAML ``transform:`` value.
"""

from __future__ import annotations

from src.layer_job import LayerJob
from src.silver.conform_product import conform_product
from src.silver.conform_promotions import conform_promotions
from src.silver.conform_seasonal import conform_seasonal
from src.silver.conform_store import conform_store
from src.utils.unify_transactions import unify_transactions

TRANSFORMS: dict[str, object] = {
    "conform_product": conform_product,
    "conform_store": conform_store,
    "conform_promotions": conform_promotions,
    "conform_seasonal": conform_seasonal,
    "unify_transactions": unify_transactions,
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
