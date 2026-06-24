"""Load the YAML job specs that drive the metadata-driven pipeline.

A job spec is one YAML file per job under ``jobs/<layer>/<name>.yaml``. It is the
single source of truth for a job: which reader strategy parses it, where its
files land, how it partitions, its schedule, and its file-arrival window. Both
the runner (:mod:`src.run_job`) and the Airflow DAG generator read these — so the
task graph and the actual processing can never drift apart.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOBS_DIR = ROOT / "jobs"


def load_spec(
    name: str, layer: str = "bronze", jobs_dir: Path = DEFAULT_JOBS_DIR
) -> dict:
    """Load one job spec by name, e.g. ``load_spec("pos_legacy")``."""
    path = jobs_dir / layer / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no job spec for {layer}/{name} at {path}")
    return yaml.safe_load(path.read_text())


def all_specs(layer: str = "bronze", jobs_dir: Path = DEFAULT_JOBS_DIR) -> list[dict]:
    """Load every job spec for a layer, sorted by file name (stable ordering)."""
    return [
        yaml.safe_load(p.read_text()) for p in sorted((jobs_dir / layer).glob("*.yaml"))
    ]
