"""FastAPI app — the platform's HTTP front door (Step 9).

Routes (see /docs):
  GET  /health            liveness + what's wired up (serving DB, LLM key, latest forecast)
  GET  /dimensions        distinct categories/regions + date range (UI filters)
  GET  /metrics           totals + by-category/region + daily timeseries (filtered window)
  GET  /forecast          latest revenue forecast (filter by category/region/horizon)
  GET  /forecast/metrics  the model's rolling-origin backtest vs. the seasonal-naive baseline
  GET  /summary           NL trend summary (LLM; 503 if no Google key)
  POST /ask               guarded text-to-SQL Q&A (LLM; 503 if no Google key)

Each route is a thin adapter over a tested module; failures map to clean HTTP codes
(404 = nothing built yet, 503 = LLM not configured) rather than 500s.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from . import llm_service, metrics as metrics_svc
from .forecast_service import ForecastService
from .schemas import (
    AskRequest,
    AskResponse,
    Dimensions,
    ForecastMetricsResponse,
    ForecastResponse,
    HealthResponse,
    MetricsResponse,
    SummaryResponse,
)
from .settings import settings

app = FastAPI(
    title="CPG Sales Intelligence API",
    version="0.1.0",
    description="Metrics, revenue forecasts, NL summaries, and guarded text-to-SQL over the gold layer.",
)

# Streamlit (and any browser client) calls this API cross-origin; allow it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# One forecast service for the process — caches the latest artifact's predictions across requests.
_forecast = ForecastService(settings.forecast)


def _require_llm() -> None:
    if not settings.llm_enabled:
        raise HTTPException(
            status_code=503,
            detail="LLM features need a Google API key (set GOOGLE_API_KEY or GEMINI_API_KEY).",
        )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    run_date = None
    try:
        rd = _forecast.latest_run_date()
        run_date = rd.isoformat() if rd else None
    except Exception:  # noqa: BLE001 — health must never 500
        run_date = None
    return HealthResponse(
        status="ok",
        serving_db=str(settings.serving_db),
        serving_db_present=settings.serving_db.exists(),
        llm_enabled=settings.llm_enabled,
        forecast_run_date=run_date,
    )


@app.get("/dimensions", response_model=Dimensions)
def dimensions() -> Dimensions:
    try:
        return Dimensions(**metrics_svc.dimensions(settings))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics(
    start: str | None = Query(
        None, description="window start (YYYY-MM-DD); overrides lookback"
    ),
    end: str | None = Query(
        None, description="window end (YYYY-MM-DD); default = latest date"
    ),
    lookback_days: int = Query(90, ge=1, le=1000),
    category: str | None = None,
    region: str | None = None,
) -> MetricsResponse:
    try:
        payload = metrics_svc.metrics(
            settings,
            start=start,
            end=end,
            lookback_days=lookback_days,
            category=category,
            region=region,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return MetricsResponse(**payload)


@app.get("/forecast", response_model=ForecastResponse)
def get_forecast(
    category: str | None = None,
    region: str | None = None,
    horizon: int | None = Query(
        None, ge=1, description="cap predictions at this many days ahead"
    ),
) -> ForecastResponse:
    try:
        run_date, preds = _forecast.filtered(
            category=category, region=region, horizon=horizon
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return ForecastResponse(
        run_date=run_date.isoformat(),
        horizon=int(preds["horizon"].max()) if not preds.empty else 0,
        count=len(preds),
        filters={"category": category, "region": region},
        predictions=preds.to_dict("records"),
    )


@app.get("/forecast/metrics", response_model=ForecastMetricsResponse)
def get_forecast_metrics() -> ForecastMetricsResponse:
    try:
        run_date, m = _forecast.metrics()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return ForecastMetricsResponse(
        run_date=run_date.isoformat(),
        metrics=m[["model", "is_baseline", "WAPE", "MAPE", "RMSE"]].to_dict("records"),
    )


@app.get("/summary", response_model=SummaryResponse)
def get_summary() -> SummaryResponse:
    _require_llm()
    try:
        return SummaryResponse(**llm_service.summarize(settings))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.post("/ask", response_model=AskResponse)
def post_ask(req: AskRequest) -> AskResponse:
    _require_llm()
    if req.mode not in {"single", "agent"}:
        raise HTTPException(status_code=422, detail="mode must be 'single' or 'agent'")
    return AskResponse(**llm_service.ask(settings, req.question, req.mode))
