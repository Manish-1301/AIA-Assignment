"""Tests for the Step 7 forecast — model interface, persistence, and exog wiring.

The model layer (train/predict/evaluate, log1p, baseline, metrics, artifacts) is
exercised on a **synthetic pandas panel** shaped exactly like ``data.load_history``'s
output — so these run in milliseconds with no Spark/Delta. The end-to-end read from
gold Delta is already covered by the gold suite + a manual smoke run; here we pin the
contract the rest of the platform (API, serving) depends on:

- ``predict`` returns the locked schema, the right shape, non-negative & ordered
  intervals, and 1..H horizons per series;
- the **seasonal-naive baseline** always rides alongside the chosen model;
- ``save_artifact`` / ``load_latest_artifact`` round-trip with latest-wins;
- the pure exog helpers align calendar/promo/season correctly.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.forecast import (
    evaluate,
    latest_run_date,
    load_latest_artifact,
    predict,
    save_artifact,
    train,
)
from src.forecast.config import ForecastConfig
from src.forecast.data import (
    DS_COL,
    ID_COL,
    Y_COL,
    _attach_exog,
    exog_columns,
    series_id,
    split_series_id,
)

SERIES = [("Bakery", "East"), ("Dairy", "West")]
SEASON_COLS = ["season_Fall", "season_Spring", "season_Summer", "season_Winter"]
PRED_SCHEMA = [
    "run_date",
    "target_date",
    "category",
    "region",
    "horizon",
    "yhat",
    "yhat_lower",
    "yhat_upper",
]


def _season_of(ts) -> str:
    m = ts.month
    return {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
    }.get(m, "Fall")


def _exog_row(ts) -> dict:
    weekend = 1 if ts.weekday() >= 5 else 0
    row = {
        "is_weekend": weekend,
        "is_holiday_period": 0,
        "promo_active": 0.0,
        "promo_depth": 0.0,
    }
    for c in SEASON_COLS:
        row[c] = 0
    row[f"season_{_season_of(ts)}"] = 1
    return row


def _panel(days: int = 140, start=dt.date(2024, 4, 1)) -> pd.DataFrame:
    """Synthetic history with weekly seasonality + gentle trend, in load_history's shape."""
    rows = []
    for cat, reg in SERIES:
        base = 1000.0 + (200.0 if cat == "Dairy" else 0.0)
        for i in range(days):
            ts = pd.Timestamp(start + dt.timedelta(days=i))
            y = base + 150 * np.sin(2 * np.pi * ts.weekday() / 7) + 2 * i
            rows.append(
                {
                    ID_COL: series_id(cat, reg),
                    "category": cat,
                    "region": reg,
                    DS_COL: ts,
                    Y_COL: max(y, 0.0),
                    **_exog_row(ts),
                }
            )
    return pd.DataFrame(rows).sort_values([ID_COL, DS_COL]).reset_index(drop=True)


def _future(history: pd.DataFrame, cfg: ForecastConfig) -> pd.DataFrame:
    """Known-future frame with the same exog columns as history (mirrors data.future_frame)."""
    rows = []
    for uid, g in history.groupby(ID_COL):
        cat, reg = split_series_id(uid)
        last = g[DS_COL].max()
        for h in range(1, cfg.horizon + 1):
            ts = last + pd.Timedelta(days=h)
            rows.append(
                {
                    ID_COL: uid,
                    "category": cat,
                    "region": reg,
                    DS_COL: ts,
                    **_exog_row(ts),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path) -> ForecastConfig:
    # seasonal_naive = instant; small horizon/folds keep the suite fast.
    return replace(
        ForecastConfig(),
        model="seasonal_naive",
        horizon=14,
        eval_windows=2,
        eval_step=14,
        model_dir=tmp_path / "models" / "forecast",
    )


# --------------------------------------------------------------------------- #
# predict: schema / shape / sanity
# --------------------------------------------------------------------------- #


def test_predict_returns_locked_schema_and_shape(cfg):
    history = _panel()
    artifact = train(history, cfg)
    preds = predict(artifact, _future(history, cfg))

    assert list(preds.columns) == PRED_SCHEMA
    assert len(preds) == len(SERIES) * cfg.horizon  # one row per series x horizon
    assert set(zip(preds["category"], preds["region"])) == set(SERIES)

    # log1p round-trip keeps revenue non-negative; intervals are ordered.
    assert (preds["yhat"] >= 0).all()
    assert (preds["yhat_lower"] <= preds["yhat"]).all()
    assert (preds["yhat"] <= preds["yhat_upper"]).all()

    # horizons are 1..H within each series, anchored at the artifact run_date.
    for _, g in preds.groupby(["category", "region"]):
        assert sorted(g["horizon"]) == list(range(1, cfg.horizon + 1))
    assert (preds["run_date"] == artifact.run_date).all()
    assert preds["target_date"].min() > artifact.run_date


def test_predict_empty_future_returns_empty_schema(cfg):
    artifact = train(_panel(), cfg)
    preds = predict(artifact, pd.DataFrame())
    assert list(preds.columns) == PRED_SCHEMA
    assert preds.empty


# --------------------------------------------------------------------------- #
# evaluate: baseline alongside model, finite metrics
# --------------------------------------------------------------------------- #


def test_evaluate_includes_baseline_alongside_model(tmp_path):
    cfg = replace(
        ForecastConfig(),
        model="auto_arima",
        horizon=7,
        eval_windows=1,
        eval_step=7,
        model_dir=tmp_path,
    )
    metrics = evaluate(_panel(days=120), cfg)

    names = set(metrics["model"])
    assert (
        "AutoARIMA" in names and "SeasonalNaive" in names
    )  # uplift comparison present
    assert metrics["is_baseline"].sum() == 1
    for col in ("WAPE", "MAPE", "RMSE"):
        assert np.isfinite(metrics[col]).all()
        assert (metrics[col] >= 0).all()


def test_evaluate_seasonal_naive_dedupes_baseline(cfg):
    metrics = evaluate(_panel(), cfg)
    # chosen == baseline -> a single row, not a duplicate.
    assert list(metrics["model"]) == ["SeasonalNaive"]


def test_unknown_model_raises(cfg):
    with pytest.raises(ValueError, match="unknown model"):
        train(_panel(), replace(cfg, model="bogus"))


# --------------------------------------------------------------------------- #
# persistence: round-trip + overwrite-in-place (single artifact, no versioned dirs)
# --------------------------------------------------------------------------- #


def test_save_load_roundtrip_and_overwrite_in_place(cfg):
    history = _panel()
    first = train(history, cfg, run_date=dt.date(2026, 6, 8))
    second = train(history, cfg, run_date=dt.date(2026, 6, 15))
    save_artifact(first)
    save_artifact(second)

    # Each retrain overwrites the single artifact — the last write wins, and no per-run
    # ``run_date=…`` subdirectories accumulate.
    assert latest_run_date(cfg.model_dir) == dt.date(2026, 6, 15)
    assert not any(
        p.is_dir() and p.name.startswith("run_date=") for p in cfg.model_dir.iterdir()
    )
    loaded = load_latest_artifact(cfg)
    assert loaded.run_date == dt.date(2026, 6, 15)
    assert loaded.model_name == "SeasonalNaive"

    # a reloaded artifact still predicts the locked schema.
    preds = predict(loaded, _future(history, cfg))
    assert list(preds.columns) == PRED_SCHEMA
    assert len(preds) == len(SERIES) * cfg.horizon


def test_load_latest_without_artifact_raises(cfg):
    assert latest_run_date(cfg.model_dir) is None
    with pytest.raises(FileNotFoundError):
        load_latest_artifact(cfg)


# --------------------------------------------------------------------------- #
# data.py pure helpers: exog alignment
# --------------------------------------------------------------------------- #


def test_series_id_roundtrip():
    assert split_series_id(series_id("Bakery", "East")) == ("Bakery", "East")


def test_attach_exog_fills_promo_gaps_and_one_hots_season():
    cfg = ForecastConfig()
    panel = pd.DataFrame(
        {
            "category": ["Bakery", "Bakery"],
            "region": ["East", "East"],
            DS_COL: pd.to_datetime(["2024-04-01", "2024-04-02"]),
        }
    )
    calendar = pd.DataFrame(
        {
            DS_COL: pd.to_datetime(["2024-04-01", "2024-04-02"]),
            "is_weekend": [0, 0],
            "is_holiday_period": [0, 1],
            "season": ["Spring", "Spring"],
        }
    )
    promo = pd.DataFrame(
        {  # promo only on the first day -> second day must fill 0
            "category": ["Bakery"],
            "region": ["East"],
            DS_COL: pd.to_datetime(["2024-04-01"]),
            "promo_active": [2.0],
            "promo_depth": [0.15],
        }
    )
    out = _attach_exog(cfg, panel, calendar, promo)

    assert "season" not in out.columns and "season_Spring" in out.columns
    assert out["season_Spring"].tolist() == [1, 1]
    assert out["promo_active"].tolist() == [2.0, 0.0]  # gap filled
    assert out["promo_depth"].tolist() == [0.15, 0.0]

    cols = exog_columns(cfg, out)
    assert "promo_active" in cols and "season_Spring" in cols
