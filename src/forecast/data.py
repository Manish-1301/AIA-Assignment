"""Data access for the forecast — reads gold/silver via DuckDB, returns tidy pandas.

Two things the forecast needs, both produced here so the model layer stays pure:

1. ``load_history(cfg)`` — the observed panel: one row per (category, region, date) with
   the target and the *exogenous regressors* aligned to it. This is the training frame.
2. ``future_frame(cfg, ...)`` — the **known-future** regressor matrix for the horizon.
   Calendar/season come from gold ``dim_date`` (pre-generated to 2027); promo_* come from
   the promotions *schedule* (silver ``promotions_clean`` mapped to category) — promos are
   scheduled, so their windows are known ahead of time. Same builder feeds both frames,
   so train-time and serve-time exog are guaranteed consistent.

DuckDB reads the gold/silver Delta tables with ``delta_scan``. Once the Step 5 serving
views exist, point ``cfg.source_view`` at one (e.g. ``main.fact_sales_daily``) and that
is used verbatim instead of the raw delta path.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import pandas as pd

from .config import ForecastConfig

# statsforecast's long-frame contract: a series id + timestamp + target.
ID_COL = "unique_id"
DS_COL = "ds"
Y_COL = "y"
SEP = "::"  # series id = f"{category}::{region}"


def _connect(cfg: ForecastConfig) -> duckdb.DuckDBPyConnection:
    """Read-only DuckDB connection with the delta extension loaded."""
    con = duckdb.connect(database=":memory:")
    con.execute("INSTALL delta; LOAD delta;")
    return con


def _fact_relation(cfg: ForecastConfig) -> str:
    """SQL relation for the daily fact: a Step 5 serving view if configured, else delta_scan."""
    if cfg.source_view:
        return cfg.source_view
    return f"delta_scan('{cfg.gold_dir / 'fact_sales_daily'}')"


def series_id(category: str, region: str) -> str:
    return f"{category}{SEP}{region}"


def split_series_id(uid: str) -> tuple[str, str]:
    category, region = uid.split(SEP, 1)
    return category, region


# --------------------------------------------------------------------------- #
# Exogenous regressors (calendar + season + promo) — shared by history & future
# --------------------------------------------------------------------------- #


def _calendar(
    cfg: ForecastConfig, con: duckdb.DuckDBPyConnection, start: str, end: str
) -> pd.DataFrame:
    """One row per date: is_weekend, is_holiday_period, season — from gold dim_date.

    dim_date is region-invariant and pre-generated through 2027, so this covers the
    forecast horizon with no extrapolation.
    """
    rel = (
        cfg.source_view and "gold.dim_date"
    ) or f"delta_scan('{cfg.gold_dir / 'dim_date'}')"
    df = con.execute(
        f"""
        SELECT date AS {DS_COL},
               CAST(is_weekend AS INTEGER)        AS is_weekend,
               CAST(is_holiday_period AS INTEGER) AS is_holiday_period,
               season
        FROM {rel}
        WHERE date BETWEEN DATE '{start}' AND DATE '{end}'
        ORDER BY date
        """
    ).df()
    df[DS_COL] = pd.to_datetime(df[DS_COL])
    return df


def _promo_schedule(
    cfg: ForecastConfig, con: duckdb.DuckDBPyConnection, start: str, end: str
) -> pd.DataFrame:
    """Promo intensity per (category, region, date) from the *schedule* — known-future.

    The rebuilt promotions_clean carries (promo_id, sku, **category**, region, start_date,
    end_date, **discount_pct**) at flexible grain — a promo targets a specific sku or a whole
    category, but ``category`` is populated on every row either way (sku-level promos inherit
    their sku's category). So we read ``category`` directly (no product_clean join needed),
    explode each promo window to daily rows, and aggregate to category x region x date:
    ``promo_active`` (how many promos overlap that day) and ``promo_depth`` (their mean
    ``discount_pct``). Because promo windows are scheduled, this is fully computable forward.
    """
    promos = f"delta_scan('{cfg.silver_dir / 'promotions_clean'}')"
    df = con.execute(
        f"""
        WITH promo_cat AS (
            SELECT category, region, start_date, end_date,
                   COALESCE(discount_pct, 0.0) AS discount_pct
            FROM {promos}
            WHERE category IS NOT NULL
              AND start_date IS NOT NULL AND end_date IS NOT NULL
              AND end_date >= DATE '{start}' AND start_date <= DATE '{end}'
        ),
        exploded AS (   -- one row per promo per covered day, clipped to [start, end]
            SELECT category, region,
                   UNNEST(generate_series(
                       GREATEST(start_date, DATE '{start}'),
                       LEAST(end_date,   DATE '{end}'),
                       INTERVAL 1 DAY)) AS ds,
                   discount_pct
            FROM promo_cat
        )
        SELECT category, region, CAST(ds AS DATE) AS {DS_COL},
               COUNT(*)        AS promo_active,
               AVG(discount_pct) AS promo_depth
        FROM exploded
        GROUP BY category, region, ds
        ORDER BY category, region, ds
        """
    ).df()
    if not df.empty:
        df[DS_COL] = pd.to_datetime(df[DS_COL])
    return df


def _attach_exog(
    cfg: ForecastConfig,
    panel: pd.DataFrame,
    calendar: pd.DataFrame,
    promo: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join calendar (by date) and promo (by category/region/date) onto a panel that
    already carries category, region and ``ds``; fill promo gaps with 0 and one-hot season.
    """
    out = panel.merge(calendar, on=DS_COL, how="left")
    if promo.empty:
        out["promo_active"] = 0.0
        out["promo_depth"] = 0.0
    else:
        out = out.merge(promo, on=["category", "region", DS_COL], how="left")
        out["promo_active"] = out["promo_active"].fillna(0.0)
        out["promo_depth"] = out["promo_depth"].fillna(0.0)

    if cfg.season_dummies and "season" in out.columns:
        dummies = pd.get_dummies(
            out["season"].fillna("Unknown"), prefix="season"
        ).astype(int)
        out = pd.concat([out.drop(columns=["season"]), dummies], axis=1)
    return out


def exog_columns(cfg: ForecastConfig, frame: pd.DataFrame) -> list[str]:
    """Regressor columns present on ``frame`` (base regressors + any season_* dummies)."""
    cols = [c for c in cfg.exog_base if c in frame.columns]
    cols += [c for c in frame.columns if c.startswith("season_")]
    return cols


# --------------------------------------------------------------------------- #
# Public: history panel and known-future frame
# --------------------------------------------------------------------------- #


def load_history(cfg: ForecastConfig, as_of: dt.date | None = None) -> pd.DataFrame:
    """Observed training panel: (unique_id, ds, y, <exog...>) over the configured window.

    Applies the rolling/expanding training window: expanding anchors at ``data_start``;
    a rolling window keeps only the last ``train_window_days`` before the latest date.

    ``as_of`` caps the history at a point in time (``event_date <= as_of``) so a weekly
    retrain trains only on what was known on its run date — no future leakage. ``None``
    (the default) uses all available data. The rolling-window trim is applied *after* the
    cap, so it slides relative to ``as_of``, not the absolute latest date on disk.
    """
    con = _connect(cfg)
    try:
        fact = _fact_relation(cfg)
        as_of_clause = f"AND event_date <= DATE '{as_of.isoformat()}'" if as_of else ""
        # Forecast grain is (category x region); rows with a null key are *unattributable*
        # sales (a small DQ tail where a sale's store/sku didn't resolve to a dim) and belong
        # to no series — exclude them so we model exactly the well-defined series (no NaN
        # unique_id, which statsforecast cannot sort/fit).
        panel = con.execute(
            f"""
            SELECT category, region,
                   CAST(event_date AS DATE) AS {DS_COL},
                   CAST({cfg.target} AS DOUBLE) AS {Y_COL}
            FROM {fact}
            WHERE event_date >= DATE '{cfg.data_start}' {as_of_clause}
              AND category IS NOT NULL AND region IS NOT NULL
            ORDER BY category, region, event_date
            """
        ).df()
        if panel.empty:
            return panel.assign(**{ID_COL: pd.Series(dtype=str)})
        panel[DS_COL] = pd.to_datetime(panel[DS_COL])

        # Rolling window: trim history to the last N days (expanding keeps everything).
        if cfg.train_window_days is not None:
            cutoff = panel[DS_COL].max() - pd.Timedelta(days=cfg.train_window_days)
            panel = panel[panel[DS_COL] > cutoff]

        start = panel[DS_COL].min().date().isoformat()
        end = panel[DS_COL].max().date().isoformat()
        calendar = _calendar(cfg, con, start, end)
        promo = _promo_schedule(cfg, con, start, end)
    finally:
        con.close()

    panel = _attach_exog(cfg, panel, calendar, promo)
    panel[ID_COL] = panel["category"] + SEP + panel["region"]
    return panel.sort_values([ID_COL, DS_COL]).reset_index(drop=True)


def future_frame(
    cfg: ForecastConfig, history: pd.DataFrame, run_date: dt.date | None = None
) -> pd.DataFrame:
    """Known-future regressor matrix for the next ``horizon`` days per series.

    Future dates start the day after each series' last observation (``run_date`` overrides
    the anchor). Carries the SAME exog columns as ``history`` so statsforecast's ``X_df``
    lines up exactly — promos and season are knowable ahead, so no value is imputed.
    """
    if history.empty:
        return history
    last = history.groupby([ID_COL, "category", "region"], as_index=False)[DS_COL].max()
    anchor = pd.Timestamp(run_date) if run_date else last[DS_COL].max()

    rows = []
    for _, r in last.iterrows():
        start = max(r[DS_COL], anchor) + pd.Timedelta(days=1)
        dates = pd.date_range(start, periods=cfg.horizon, freq=cfg.freq)
        rows.append(
            pd.DataFrame(
                {
                    ID_COL: r[ID_COL],
                    "category": r["category"],
                    "region": r["region"],
                    DS_COL: dates,
                }
            )
        )
    fut = pd.concat(rows, ignore_index=True)

    con = _connect(cfg)
    try:
        start = fut[DS_COL].min().date().isoformat()
        end = fut[DS_COL].max().date().isoformat()
        calendar = _calendar(cfg, con, start, end)
        promo = _promo_schedule(cfg, con, start, end)
    finally:
        con.close()

    fut = _attach_exog(cfg, fut, calendar, promo)
    # Guarantee the future frame exposes every exog column the history had (a season that
    # never occurs in the horizon would otherwise be a missing dummy -> column mismatch).
    for col in exog_columns(cfg, history):
        if col not in fut.columns:
            fut[col] = 0
    return fut.sort_values([ID_COL, DS_COL]).reset_index(drop=True)
