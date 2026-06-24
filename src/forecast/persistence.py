"""Persist / load the forecast artifact — the train -> serve handoff.

Each scheduled retrain **overwrites a single artifact in place** (``models/forecast/``):
there is always exactly one fitted model on disk, the most recent one. Serving never fits
— it only reads that single folder, so a retrain is a straight overwrite from the reader's
view (the four files are replaced; the run's identity lives in ``meta.joblib['run_date']``).
No dated/versioned subdirectories are kept.

Layout::

    models/forecast/
        statsforecast.pkl     # the fitted StatsForecast object (sf.save)
        meta.joblib           # model_name, exog_cols, run_date, cfg
        predictions.parquet   # the horizon forecast produced at retrain (optional)
        metrics.parquet       # the rolling-origin backtest (optional)
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import joblib
import pandas as pd
from statsforecast import StatsForecast

from .config import ForecastConfig
from .model import ForecastArtifact

_SF_FILE = "statsforecast.pkl"
_META_FILE = "meta.joblib"
PREDICTIONS_FILE = "predictions.parquet"
METRICS_FILE = "metrics.parquet"


def save_artifact(
    artifact: ForecastArtifact,
    predictions: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
) -> Path:
    """Overwrite the single fitted artifact (and optional outputs) in ``models/forecast/``."""
    out = artifact.cfg.model_dir
    out.mkdir(parents=True, exist_ok=True)
    artifact.sf.save(str(out / _SF_FILE))
    joblib.dump(
        {
            "model_name": artifact.model_name,
            "exog_cols": artifact.exog_cols,
            "run_date": artifact.run_date,
            "cfg": artifact.cfg,
        },
        out / _META_FILE,
    )
    # Overwrite (or clear) the optional outputs so they never trail a stale prior run.
    if predictions is not None:
        predictions.to_parquet(out / PREDICTIONS_FILE, index=False)
    if metrics is not None:
        metrics.to_parquet(out / METRICS_FILE, index=False)
    return out


def latest_run_date(model_dir: Path) -> dt.date | None:
    """The ``run_date`` of the persisted artifact, or None if nothing has been trained yet."""
    meta_path = model_dir / _META_FILE
    if not meta_path.exists():
        return None
    return joblib.load(meta_path)["run_date"]


def load_latest_artifact(cfg: ForecastConfig) -> ForecastArtifact:
    """Reconstruct the persisted artifact for on-demand serving."""
    out = cfg.model_dir
    if not (out / _META_FILE).exists():
        raise FileNotFoundError(
            f"no forecast artifact under {out} — run the retrain first"
        )
    sf = StatsForecast.load(str(out / _SF_FILE))
    meta = joblib.load(out / _META_FILE)
    return ForecastArtifact(
        sf=sf,
        model_name=meta["model_name"],
        exog_cols=meta["exog_cols"],
        run_date=meta["run_date"],
        cfg=meta["cfg"],
    )
