"""Forecast service — serve the Step 7 artifact's predictions on demand.

The design's train→serve handoff: each scheduled retrain **overwrites the single artifact**
in ``models/forecast/`` (the fitted models **plus** the horizon projection it produced); the
API loads that one artifact and returns it in milliseconds — only *training* is scheduled, never
served inline. We read the persisted ``predictions.parquet`` (the artifact's own projection at its
run date); if it is absent we fall back to loading the fitted models and projecting on demand.
Both paths are cached per ``run_date`` so repeat requests don't re-read disk.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from src.forecast.config import ForecastConfig
from src.forecast.persistence import METRICS_FILE, PREDICTIONS_FILE, latest_run_date


class ForecastService:
    """Loads + caches the persisted forecast for the API's ``/forecast`` routes."""

    def __init__(self, cfg: ForecastConfig | None = None) -> None:
        self.cfg = cfg or ForecastConfig()
        self._preds: tuple[dt.date, pd.DataFrame] | None = None

    def latest_run_date(self) -> dt.date | None:
        return latest_run_date(self.cfg.model_dir)

    def predictions(self) -> pd.DataFrame:
        """The latest run's horizon predictions (cached). Reads the persisted projection, or
        projects on demand from the fitted artifact if no predictions file was saved."""
        run_date = self.latest_run_date()
        if run_date is None:
            raise FileNotFoundError(
                f"no forecast artifact under {self.cfg.model_dir} — run the retrain first "
                "(`uv run python -m src.forecast.run retrain`)"
            )
        if self._preds and self._preds[0] == run_date:
            return self._preds[1]

        parquet = self.cfg.model_dir / PREDICTIONS_FILE
        preds = (
            pd.read_parquet(parquet) if parquet.exists() else self._project(run_date)
        )
        preds = preds.copy()
        preds["target_date"] = preds["target_date"].astype(str)
        preds["run_date"] = preds["run_date"].astype(str)
        self._preds = (run_date, preds)
        return preds

    def _project(self, run_date: dt.date) -> pd.DataFrame:
        """On-demand projection: load the fitted models and run the horizon (no retrain)."""
        from src.forecast.data import future_frame, load_history
        from src.forecast.model import predict
        from src.forecast.persistence import load_latest_artifact

        artifact = load_latest_artifact(self.cfg)
        history = load_history(self.cfg, as_of=artifact.run_date)
        return predict(
            artifact, future_frame(self.cfg, history, run_date=artifact.run_date)
        )

    def filtered(
        self,
        *,
        category: str | None = None,
        region: str | None = None,
        horizon: int | None = None,
    ) -> tuple[dt.date, pd.DataFrame]:
        """Latest predictions narrowed by category/region and capped at ``horizon`` days."""
        run_date = self.latest_run_date()
        preds = self.predictions()
        if category:
            preds = preds[preds["category"] == category]
        if region:
            preds = preds[preds["region"] == region]
        if horizon is not None:
            preds = preds[preds["horizon"] <= horizon]
        return run_date, preds.reset_index(drop=True)

    def metrics(self) -> tuple[dt.date, pd.DataFrame]:
        """The latest run's rolling-origin backtest (model vs. seasonal-naive baseline)."""
        run_date = self.latest_run_date()
        if run_date is None:
            raise FileNotFoundError(f"no forecast artifact under {self.cfg.model_dir}")
        path = self.cfg.model_dir / METRICS_FILE
        if not path.exists():
            raise FileNotFoundError(f"no metrics saved for run_date={run_date}")
        return run_date, pd.read_parquet(path)
