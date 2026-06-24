"""The forecast model — train / predict / evaluate behind one swappable interface.

Engine is **statsforecast**: per-series classical models fit independently for each
``unique_id`` (= ``category::region``), 32 series in one vectorized call. The
configured model (AutoARIMA / AutoETS / SeasonalNaive) is always fit *alongside*
``SeasonalNaive`` so every prediction and every backtest carries the baseline next to
the model — that's how we *show* uplift instead of asserting it.

Conventions that make the design's promises hold:
- **Exogenous regressors** (promo + calendar/season, all known-future) are passed as
  extra columns on the training frame and as ``X_df`` at predict time. ``data.py``
  guarantees train-time and serve-time exog share identical columns.
- **log1p target.** Revenue is non-negative and right-skewed; we fit on
  ``log1p(y)`` and invert with ``expm1`` on the point forecast *and* both interval
  bounds. ``expm1(log-space lower)`` stays a valid (>= -1, effectively >= 0) bound.
- **Single-shot multi-horizon.** Because every regressor is known for future dates,
  ``predict`` emits the whole horizon at once — no recursive lag feedback.

The interface (``train`` / ``predict`` / ``evaluate``) is the extension point: swap in
Prophet or a global GBM behind these three functions without touching data/serving.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

from .config import ForecastConfig
from .data import DS_COL, ID_COL, Y_COL, exog_columns, split_series_id

# Map the config's model knob to a statsforecast model and its output column name.
BASELINE_NAME = "SeasonalNaive"
_MODELS = {
    "auto_arima": ("AutoARIMA", lambda sl: AutoARIMA(season_length=sl)),
    "auto_ets": ("AutoETS", lambda sl: AutoETS(season_length=sl)),
    "seasonal_naive": (BASELINE_NAME, lambda sl: SeasonalNaive(season_length=sl)),
}


@dataclass
class ForecastArtifact:
    """Everything needed to serve forecasts later, latest-wins per ``run_date``."""

    sf: StatsForecast  # fitted statsforecast object (32 series x models)
    model_name: str  # the chosen model's output column (e.g. "AutoARIMA")
    exog_cols: list[str]  # exogenous columns the models were fit with
    run_date: dt.date  # retrain anchor (max history date, or override)
    cfg: ForecastConfig


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _build_models(cfg: ForecastConfig):
    """The configured model + the seasonal-naive baseline (deduped if they coincide)."""
    if cfg.model not in _MODELS:
        raise ValueError(
            f"unknown model {cfg.model!r}; choose one of {sorted(_MODELS)}"
        )
    chosen_name, chosen = _MODELS[cfg.model]
    models = [chosen(cfg.season_length)]
    if chosen_name != BASELINE_NAME:
        models.append(SeasonalNaive(season_length=cfg.season_length))
    return chosen_name, models


def _to_log(df: pd.DataFrame, cfg: ForecastConfig) -> pd.DataFrame:
    if cfg.use_log1p:
        df = df.copy()
        df[Y_COL] = np.log1p(df[Y_COL].clip(lower=0))
    return df


def _fit_exog(history: pd.DataFrame, cfg: ForecastConfig) -> list[str]:
    """The exog columns safe to fit a regression-with-ARIMA-errors on (full rank).

    Two degeneracies make ``auto_arima``'s xreg rank-deficient and must be removed:
    1. **Constant columns** — e.g. ``promo_*`` all-zero over a short/quiet window, or a
       season that never occurs. A zero-variance regressor carries no information and
       sinks the design matrix.
    2. **The season dummy trap** — the present season one-hots sum to 1 (every date has
       exactly one season), so the full set is collinear with the intercept ARIMA fits.
       We drop one as the reference level.
    The kept list is recorded on the artifact so ``predict`` builds an aligned ``X_df``.
    """
    cols = [
        c for c in exog_columns(cfg, history) if history[c].nunique(dropna=False) > 1
    ]
    season = sorted(c for c in cols if c.startswith("season_"))
    if len(season) > 1:
        cols.remove(season[0])  # reference level absorbed into the intercept
    return cols


def _inv(values: pd.Series | np.ndarray, cfg: ForecastConfig):
    return np.expm1(values) if cfg.use_log1p else values


# --------------------------------------------------------------------------- #
# Interface: train / predict / evaluate
# --------------------------------------------------------------------------- #


def train(
    history: pd.DataFrame, cfg: ForecastConfig, run_date: dt.date | None = None
) -> ForecastArtifact:
    """Fit the per-series models on the full (expanding) history. Returns the artifact.

    ``history`` is the tidy panel from ``data.load_history`` (unique_id, ds, y, exog...).
    """
    if history.empty:
        raise ValueError("empty history — build gold fact_sales_daily before training")
    model_name, models = _build_models(cfg)
    exog = _fit_exog(history, cfg)
    train_df = _to_log(history[[ID_COL, DS_COL, Y_COL, *exog]], cfg)

    sf = StatsForecast(models=models, freq=cfg.freq, n_jobs=-1)
    sf.fit(train_df)

    anchor = run_date or history[DS_COL].max().date()
    return ForecastArtifact(
        sf=sf, model_name=model_name, exog_cols=exog, run_date=anchor, cfg=cfg
    )


def predict(artifact: ForecastArtifact, future: pd.DataFrame) -> pd.DataFrame:
    """Project the horizon from a fitted artifact onto the known-future frame.

    Returns the locked predictions schema:
    ``(run_date, target_date, category, region, horizon, yhat, yhat_lower, yhat_upper)``.
    """
    cfg = artifact.cfg
    if future.empty:
        return _empty_predictions()
    # X_df carries exactly the columns the models were fit with (None if none survived).
    X_df = future[[ID_COL, DS_COL, *artifact.exog_cols]] if artifact.exog_cols else None
    raw = artifact.sf.predict(h=cfg.horizon, X_df=X_df, level=[cfg.level])

    m = artifact.model_name
    lo, hi = f"{m}-lo-{cfg.level}", f"{m}-hi-{cfg.level}"
    out = raw[[ID_COL, DS_COL, m, lo, hi]].rename(
        columns={m: "yhat", lo: "yhat_lower", hi: "yhat_upper"}
    )
    for col in ("yhat", "yhat_lower", "yhat_upper"):
        out[col] = np.clip(_inv(out[col], cfg), a_min=0.0, a_max=None)

    cats_regions = out[ID_COL].map(split_series_id)
    out["category"] = [cr[0] for cr in cats_regions]
    out["region"] = [cr[1] for cr in cats_regions]
    out["target_date"] = pd.to_datetime(out[DS_COL]).dt.date
    out["run_date"] = artifact.run_date
    out = out.sort_values([ID_COL, DS_COL])
    out["horizon"] = out.groupby(ID_COL).cumcount() + 1
    return out[
        [
            "run_date",
            "target_date",
            "category",
            "region",
            "horizon",
            "yhat",
            "yhat_lower",
            "yhat_upper",
        ]
    ].reset_index(drop=True)


def evaluate(history: pd.DataFrame, cfg: ForecastConfig) -> pd.DataFrame:
    """Rolling-origin backtest: model vs. seasonal-naive baseline, WAPE/MAPE/RMSE.

    Uses statsforecast cross-validation (``eval_windows`` folds, ``eval_step`` days
    apart, each forecasting ``horizon`` ahead). Metrics are computed in the *original*
    revenue space (errors inverted out of log) so they're directly interpretable.
    Returns one row per (model, metric-set), so the chosen model sits next to baseline.
    """
    if history.empty:
        raise ValueError("empty history — nothing to backtest")
    model_name, models = _build_models(cfg)
    exog = _fit_exog(history, cfg)
    cv_df = _to_log(history[[ID_COL, DS_COL, Y_COL, *exog]], cfg)

    sf = StatsForecast(models=models, freq=cfg.freq, n_jobs=-1)
    cv = sf.cross_validation(
        df=cv_df,
        h=cfg.horizon,
        step_size=cfg.eval_step,
        n_windows=cfg.eval_windows,
        level=[cfg.level],
    ).reset_index()

    y_true = _inv(cv[Y_COL].to_numpy(), cfg)
    rows = []
    pred_names = [model_name] + ([BASELINE_NAME] if model_name != BASELINE_NAME else [])
    for name in pred_names:
        y_pred = _inv(cv[name].to_numpy(), cfg)
        rows.append(
            {
                "model": name,
                "is_baseline": name == BASELINE_NAME,
                "n_obs": len(y_true),
                "WAPE": _wape(y_true, y_pred),
                "MAPE": _mape(y_true, y_pred),
                "RMSE": _rmse(y_true, y_pred),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Metrics (revenue space)
# --------------------------------------------------------------------------- #


def _wape(y: np.ndarray, yhat: np.ndarray) -> float:
    denom = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / denom) if denom else float("nan")


def _mape(y: np.ndarray, yhat: np.ndarray) -> float:
    mask = y != 0
    return (
        float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])))
        if mask.any()
        else float("nan")
    )


def _rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "run_date",
            "target_date",
            "category",
            "region",
            "horizon",
            "yhat",
            "yhat_lower",
            "yhat_upper",
        ]
    )
