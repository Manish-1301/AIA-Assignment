"""Pydantic response/request models — the API's typed contract (powers /docs + validation).

Kept deliberately flat: each model mirrors what a route returns so FastAPI can validate the
payload and publish an OpenAPI schema the Streamlit UI (and any other client) can rely on.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    serving_db: str
    serving_db_present: bool
    llm_enabled: bool
    forecast_run_date: str | None = None


class Dimensions(BaseModel):
    """Filter options for the UI — the distinct categories/regions and the data date range."""

    categories: list[str]
    regions: list[str]
    date_min: str
    date_max: str


class Totals(BaseModel):
    net_revenue: float
    gross_revenue: float
    discount_amount: float
    total_quantity: int
    txn_count: int
    promo_txn_count: int


class NamedRevenue(BaseModel):
    name: str
    net_revenue: float
    total_quantity: int


class TimePoint(BaseModel):
    event_date: str
    net_revenue: float
    total_quantity: int
    txn_count: int


class MetricsResponse(BaseModel):
    window_start: str
    window_end: str
    filters: dict[str, str | None]
    totals: Totals
    by_category: list[NamedRevenue]
    by_region: list[NamedRevenue]
    timeseries: list[TimePoint]


class ForecastPoint(BaseModel):
    target_date: str
    category: str
    region: str
    horizon: int
    yhat: float
    yhat_lower: float
    yhat_upper: float


class ForecastResponse(BaseModel):
    run_date: str
    horizon: int
    count: int
    filters: dict[str, str | None]
    predictions: list[ForecastPoint]


class MetricRow(BaseModel):
    model: str
    is_baseline: bool
    WAPE: float
    MAPE: float
    RMSE: float


class ForecastMetricsResponse(BaseModel):
    run_date: str
    metrics: list[MetricRow]


class SummaryResponse(BaseModel):
    text: str
    window_start: str
    window_end: str
    by_category: list[dict]
    by_region: list[dict]


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        examples=["Which category had the highest net revenue last month?"],
    )
    mode: str = Field(
        default="single",
        description="'single' (one guarded SQL call) or 'agent' (ADK loop)",
    )


class AskResponse(BaseModel):
    question: str
    ok: bool
    answer: str | None = None  # agent mode: NL answer
    sql: str | None = None  # single mode: the guarded SQL executed
    explanation: str | None = None
    row_count: int | None = None
    rows: list[dict] | None = None
    sql_runs: list[dict] | None = None  # agent mode: trace of guarded run_sql calls
    error: str | None = None
