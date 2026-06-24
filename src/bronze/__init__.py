"""Bronze layer — a metadata-driven ingestion engine.

Sources are no longer hand-written modules; each is a YAML job spec under
``jobs/bronze/`` that selects a named reader strategy. The pieces:

* :mod:`.engine` — the engine: ``Source``, lineage stamping, idempotent write.
* :mod:`.readers` — named reader strategies + ``source_from_spec``.
* :mod:`src.job_spec` — load the YAML specs.
* :mod:`src.run_job` — the generic CLI Airflow calls, one task per job::

      python -m src.run_job --job pos_legacy --date 2024-04-01
"""

from src.bronze.engine import Source, ingest
from src.bronze.readers import READERS, source_from_spec

__all__ = ["Source", "ingest", "READERS", "source_from_spec"]
