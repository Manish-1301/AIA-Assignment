"""Step 9 API tests — hermetic, no network, no real data dependency.

A temporary DuckDB stands in for the Step 5 serving DB (a ``gold.fact_sales_daily`` table with
the real column shape) and a temporary ``models/forecast/`` holds a persisted
predictions + metrics parquet (the single overwritten artifact). The module-level ``settings`` and forecast service in
``src.api.main`` are monkeypatched to point at them, and the FastAPI ``TestClient`` exercises
the routes. The LLM routes are checked for the no-key 503 and, with the provider functions
stubbed, the happy path — so nothing here needs an API key or the network.
"""

from __future__ import annotations

import datetime as dt
import itertools

import duckdb
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main
from src.api.forecast_service import ForecastService
from src.api.settings import ApiSettings
from src.forecast.config import ForecastConfig
from src.llm.config import LLMConfig

CATEGORIES = ["Bakery", "Beverages", "Dairy"]
REGIONS = ["East", "West"]


def _build_serving_db(path) -> None:
    # Explicit DDL + INSERT...SELECT (not df.register): pandas 3.0's default string dtype
    # isn't recognised by DuckDB's replacement scan, and this also pins the real column types.
    cats = ", ".join(f"('{c}')" for c in CATEGORIES)
    regs = ", ".join(f"('{r}')" for r in REGIONS)
    con = duckdb.connect(str(path))
    con.execute("CREATE SCHEMA gold;")
    con.execute(
        """
        CREATE TABLE gold.fact_sales_daily (
            event_date DATE, category VARCHAR, region VARCHAR,
            total_quantity BIGINT, gross_revenue DOUBLE, discount_amount DOUBLE,
            net_revenue DOUBLE, txn_count BIGINT, promo_txn_count BIGINT
        );
        """
    )
    con.execute(
        f"""
        INSERT INTO gold.fact_sales_daily
        SELECT d::DATE, cat, reg,
               100 + (day(d) % 50), 1050.0, 50.0, 1000.0 + (day(d) % 50), 40, 1
        FROM generate_series(DATE '2026-04-01', DATE '2026-06-10', INTERVAL 1 DAY) t(d),
             (VALUES {cats}) c(cat),
             (VALUES {regs}) r(reg);
        """
    )
    con.close()


def _build_forecast_artifact(model_dir) -> None:
    # Single artifact written straight into model_dir (retrain overwrites in place — no
    # versioned run_date=… subdirectory).
    model_dir.mkdir(parents=True)
    rows = []
    for cat, reg in itertools.product(CATEGORIES, REGIONS):
        for h in range(1, 15):
            rows.append(
                {
                    "run_date": "2026-06-08",
                    "target_date": pd.Timestamp("2026-06-08") + pd.Timedelta(days=h),
                    "category": cat,
                    "region": reg,
                    "horizon": h,
                    "yhat": 1000.0 + h,
                    "yhat_lower": 900.0 + h,
                    "yhat_upper": 1100.0 + h,
                }
            )
    pd.DataFrame(rows).to_parquet(model_dir / "predictions.parquet", index=False)
    pd.DataFrame(
        [
            {
                "model": "AutoARIMA",
                "is_baseline": False,
                "n_obs": 100,
                "WAPE": 0.12,
                "MAPE": 0.12,
                "RMSE": 320.0,
            },
            {
                "model": "SeasonalNaive",
                "is_baseline": True,
                "n_obs": 100,
                "WAPE": 0.20,
                "MAPE": 0.20,
                "RMSE": 530.0,
            },
        ]
    ).to_parquet(model_dir / "metrics.parquet", index=False)
    # latest_run_date reads run_date from meta.joblib (a real date, as save_artifact writes).
    joblib.dump({"run_date": dt.date(2026, 6, 8)}, model_dir / "meta.joblib")


@pytest.fixture
def client(tmp_path, monkeypatch):
    db = tmp_path / "serving.duckdb"
    model_dir = tmp_path / "models" / "forecast"
    _build_serving_db(db)
    _build_forecast_artifact(model_dir)

    settings = ApiSettings(
        llm=LLMConfig(serving_db=db),
        forecast=ForecastConfig(model_dir=model_dir),
    )
    monkeypatch.setattr(api_main, "settings", settings)
    monkeypatch.setattr(api_main, "_forecast", ForecastService(settings.forecast))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return TestClient(api_main.app)


# --------------------------------------------------------------------------- #
# Health + dimensions
# --------------------------------------------------------------------------- #


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["serving_db_present"] is True
    assert h["llm_enabled"] is False
    assert h["forecast_run_date"] == "2026-06-08"


def test_dimensions(client):
    d = client.get("/dimensions").json()
    assert d["categories"] == CATEGORIES
    assert d["regions"] == REGIONS
    assert d["date_max"] == "2026-06-10"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_metrics_window_and_totals(client):
    m = client.get("/metrics", params={"lookback_days": 30}).json()
    assert m["window_end"] == "2026-06-10"
    assert m["totals"]["net_revenue"] > 0
    assert {r["name"] for r in m["by_category"]} == set(CATEGORIES)
    assert {r["name"] for r in m["by_region"]} == set(REGIONS)
    assert len(m["timeseries"]) == 31  # inclusive 30-day window


def test_metrics_filtered(client):
    m = client.get(
        "/metrics", params={"category": "Bakery", "region": "East", "lookback_days": 10}
    ).json()
    assert m["filters"] == {"category": "Bakery", "region": "East"}
    assert [r["name"] for r in m["by_category"]] == ["Bakery"]
    assert [r["name"] for r in m["by_region"]] == ["East"]


def test_metrics_explicit_dates(client):
    m = client.get(
        "/metrics", params={"start": "2026-05-01", "end": "2026-05-31"}
    ).json()
    assert m["window_start"] == "2026-05-01"
    assert m["window_end"] == "2026-05-31"


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #


def test_forecast_filter_and_horizon(client):
    f = client.get(
        "/forecast", params={"category": "Bakery", "region": "East", "horizon": 7}
    ).json()
    assert f["run_date"] == "2026-06-08"
    assert f["count"] == 7
    assert all(
        p["category"] == "Bakery" and p["region"] == "East" for p in f["predictions"]
    )
    assert max(p["horizon"] for p in f["predictions"]) == 7


def test_forecast_metrics(client):
    fm = client.get("/forecast/metrics").json()
    assert fm["run_date"] == "2026-06-08"
    names = {r["model"] for r in fm["metrics"]}
    assert names == {"AutoARIMA", "SeasonalNaive"}


# --------------------------------------------------------------------------- #
# LLM routes — disabled (no key) and stubbed-enabled
# --------------------------------------------------------------------------- #


def test_summary_requires_key(client):
    assert client.get("/summary").status_code == 503


def test_ask_requires_key(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 503


def test_summary_enabled_stubbed(client, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        api_main.llm_service,
        "summarize",
        lambda s: {
            "text": "Revenue is up.",
            "window_start": "2026-05-01",
            "window_end": "2026-06-10",
            "by_category": [],
            "by_region": [],
        },
    )
    r = client.get("/summary")
    assert r.status_code == 200
    assert r.json()["text"] == "Revenue is up."


def test_ask_enabled_stubbed(client, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        api_main.llm_service,
        "ask",
        lambda s, q, mode: {
            "question": q,
            "ok": True,
            "sql": "SELECT 1",
            "explanation": "demo",
            "row_count": 1,
            "rows": [{"x": 1}],
            "error": None,
        },
    )
    r = client.post("/ask", json={"question": "how many?", "mode": "single"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["rows"] == [{"x": 1}]


def test_ask_bad_mode(client, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    assert (
        client.post("/ask", json={"question": "hi", "mode": "bogus"}).status_code == 422
    )
