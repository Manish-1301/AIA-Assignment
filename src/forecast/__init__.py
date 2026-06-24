"""Step 7 forecast — per-series classical time-series over gold ``fact_sales_daily``.

Design (locked, see docs/PLAN.md): one model per (category x region) = 32 series,
target ``net_revenue`` at daily grain, promo + season as known-future exogenous
regressors, expanding training window, weekly data-gated retrain, on-demand serving
from a persisted artifact. A seasonal-naive baseline rides alongside to show uplift.

Engine = **statsforecast** (AutoARIMA / AutoETS / SeasonalNaive) — the lightweight
classical alternative to Prophet (numpy/numba, ~1-2 min for 32 series, no heavy deps).

Public surface = the swappable interface (extension point #4):
    train(history, cfg)          -> ForecastArtifact
    predict(artifact, future)    -> tidy predictions
    evaluate(history, cfg)       -> rolling-origin backtest metrics
plus save_artifact / load_latest_artifact for the train->serve handoff.
"""

from .config import ForecastConfig
from .model import ForecastArtifact, evaluate, predict, train
from .persistence import latest_run_date, load_latest_artifact, save_artifact

__all__ = [
    "ForecastConfig",
    "ForecastArtifact",
    "train",
    "predict",
    "evaluate",
    "save_artifact",
    "load_latest_artifact",
    "latest_run_date",
]
