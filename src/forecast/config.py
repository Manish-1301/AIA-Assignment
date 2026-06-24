"""Forecast configuration — one dataclass, all the knobs in one place.

The Step 7 design is locked (see docs/PLAN.md): per-series *classical* time-series,
one model per (category x region) = 8 x 4 = 32 series, target = ``net_revenue`` at daily
grain over gold ``fact_sales_daily``. Promo + season enter as **exogenous regressors**
(scheduled promos are known-future, so the future regressor matrix is buildable).
The seasonal-naive baseline is reported alongside to show uplift.

Nothing here reaches out to Spark — forecasting is plain pandas/statsforecast and runs
*off* the cpg_spark pool (cheap, ~1-2 min). Training window is **expanding** by default
(``train_window_days = None``); set an int to switch to a rolling window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Forecast artifacts (one dir per retrain run_date; "latest wins"). The API loads the
# newest manifest and projects on-demand — only *training* is scheduled, not serving.
DEFAULT_MODEL_DIR = ROOT / "models" / "forecast"
DEFAULT_AUDIT_DB = ROOT / "data" / "warehouse" / "audit.duckdb"

# Gold/silver Delta tables the data layer reads via DuckDB ``delta_scan`` (Step 5 serving
# views supersede these once they exist — see data.py ``source`` override).
DEFAULT_GOLD_DIR = ROOT / "data" / "gold"
DEFAULT_SILVER_DIR = ROOT / "data" / "silver"


@dataclass(frozen=True)
class ForecastConfig:
    # --- target / grain --------------------------------------------------------
    target: str = "net_revenue"  # measure to forecast off fact_sales_daily
    group_keys: tuple[str, ...] = ("category", "region")  # 8 x 4 = 32 series
    freq: str = "D"  # daily grain
    season_length: int = 7  # weekly seasonality at daily grain

    # --- horizon / training window --------------------------------------------
    horizon: int = 28  # forecast 4 weeks ahead (single-shot, no recursion)
    data_start: str = "2024-04-01"  # first sales date; expanding window anchors here
    train_window_days: int | None = (
        None  # None = expanding (full history); int = rolling
    )

    # --- regressors (all known-future) ----------------------------------------
    # Calendar/season come from gold dim_date (region-invariant, pre-generated to 2027);
    # promo_* are built from the promotions schedule mapped to category (data.py).
    regressors: tuple[str, ...] = (
        "is_weekend",
        "is_holiday_period",
        "promo_active",  # # of active scheduled promos for the category x region that day
        "promo_depth",  # mean discount_pct of those promos (0 when none)
    )
    season_dummies: bool = True  # one-hot dim_date.season into season_* exog columns

    # --- model -----------------------------------------------------------------
    model: str = "auto_arima"  # swappable: "auto_arima" | "auto_ets" | "seasonal_naive"
    use_log1p: bool = True  # fit on log1p(target); expm1 back on predict
    level: int = 80  # prediction-interval % -> yhat_lower / yhat_upper

    # --- evaluation (rolling-origin backtest) ---------------------------------
    eval_windows: int = 4  # number of rolling-origin folds
    eval_step: int = 28  # days between fold cutoffs

    # --- io --------------------------------------------------------------------
    model_dir: Path = field(default=DEFAULT_MODEL_DIR)
    gold_dir: Path = field(default=DEFAULT_GOLD_DIR)
    silver_dir: Path = field(default=DEFAULT_SILVER_DIR)
    audit_db: Path = field(default=DEFAULT_AUDIT_DB)
    # Optional SQL override for the history source (e.g. a Step 5 DuckDB serving view
    # name like ``gold.fact_sales_daily``); None -> delta_scan over ``gold_dir``.
    source_view: str | None = None

    @property
    def exog_base(self) -> tuple[str, ...]:
        """Regressor column names excluding the season one-hot (added at runtime)."""
        return self.regressors
