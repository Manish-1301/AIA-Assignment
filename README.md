# CPG Sales Intelligence Platform

An end-to-end skeleton for a mid-size CPG company that wants to understand sales
performance across **product categories** and **regions** — from raw multi-source
transactions through a clean lakehouse, revenue forecasting, an LLM insight layer,
a serving API, and a no-code dashboard.

Built for breadth: a **metadata-driven medallion lakehouse** (Bronze → Silver → Gold)
on Spark + Delta, orchestrated by Airflow, served through DuckDB → FastAPI → Streamlit,
with classical per-series forecasting and a guarded Gemini text-to-SQL layer.

---

## Architecture

![CPG platform architecture](docs/architecture.png)

</details>

**Why this shape**

| Layer         | Choice                                                           | Rationale                                                                                                  |
| ------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Lakehouse     | Medallion (Bronze/Silver/Gold)                                   | Clean separation of faithful ingest vs. conformed vs. serving; each layer independently testable           |
| Storage       | Parquet (bronze) +**Delta Lake** (silver/gold)             | Delta gives MERGE/upsert, partition pruning, and point-in-time reads for SCD-2 and idempotent reprocessing |
| Transform     | **PySpark** local mode                                     | One driver at a time via an Airflow pool; scales out later without rewriting jobs                          |
| Orchestration | **Airflow** (LocalExecutor, docker-compose)                | Per-source DAGs, data-readiness sensors, fully automatic catch-up                                          |
| Serving SQL   | **DuckDB** over `delta_scan`                             | Zero-copy views over the Gold Delta tables; fast analytical front door                                     |
| Forecast      | **statsforecast** (AutoARIMA/ETS) per (category × region) | Classical, explainable, light; seasonal-naïve baseline reported for uplift                                |
| LLM           | **Google Gemini** behind a swappable `LLMClient` seam    | Guarded, read-only text-to-SQL + NL trend summaries; another provider is one class                         |
| API / UI      | **FastAPI** + **Streamlit**                          | Thin adapters over already-tested modules; no business logic in the edges                                  |

The pipeline is **100% metadata-driven**: a table is a YAML spec under `jobs/<layer>/`.
**Adding a table = drop a YAML; no DAG edits.**


**[docs/adr/ADR-Log.xlsx](docs/adr/ADR-Log.xlsx) for the architecture decision records.**

---

## Platform walkthrough

A layer-by-layer tour of what the data looks like and what each component does.

### Raw inputs

Seven source feeds land in `data/raw/`, each on its own cadence:

| Source                | Format | Cadence       | What it carries                                                                                           |
| --------------------- | ------ | ------------- | --------------------------------------------------------------------------------------------------------- |
| `pos_legacy`        | CSV    | daily         | In-store sales lines, legacy schema (**no discount column**)                                        |
| `pos_modern`        | CSV    | daily         | In-store sales lines, newer schema (**discount included**, occasional schema drift)                 |
| `online`            | JSONL  | daily         | E-commerce orders,**nested** — one record explodes to many line items                              |
| `product_master`    | CSV    | weekly (Mon)  | Product catalog,**changes-only**: sku, name, category, brand, list_price, status, discontinued_date |
| `promotions`        | CSV    | monthly (1st) | Promo definitions: promo_id, sku (nullable), category, region, start/end_date, discount_pct               |
| `store_reference`   | CSV    | quarterly     | Store**opened/closed deltas**: store_id, region, opened_date, closed_date                           |
| `seasonal_calendar` | CSV    | static        | Date → seasonal factor (used downstream as a forecast regressor)                                         |

The three sales feeds (`pos_legacy`, `pos_modern`, `online`) describe the same business
event in three different shapes — unifying them is Silver's job. The other four are
reference / dimension sources.

### Data flow

Table-level lineage — every table is a node, arrows colour-coded by dependency type
(grey = layer promotion · amber = join/aggregate · green = serving reads):

![CPG table lineage and data flow](docs/dataflow.png)

Each family flows independently `bronze → silver → gold`; all the cross-table coupling is
concentrated at `fact_sales`, which joins every dimension as-of the event date.

### Bronze — faithful ingest (Parquet)

A **faithful, as-landed copy** of every feed — no business logic, read all-as-string. Its
job is to capture exactly what arrived, for replay and audit. Schema differences are handled
by **reader strategies** (`csv` / `csv-schema-drift` / `json-explode`) chosen in the spec, so
the nested JSONL feed is exploded to line grain here. Partitioned by **`file_date`** (when the
file landed, *not* the business date) and made idempotent via **dynamic partition overwrite** —
re-running a day yields the same partition with no duplicates. Every row gets lineage columns
plus a single **`trans_timestamp`** (wall-clock load time, pure audit).

### Silver — clean / conform / dedup / quarantine (Delta)

Cleans and conforms each feed and **unifies the three sales schemas** into one
`transactions_clean` table: ANSI `try_cast`, dedup **keep-latest-by-`file_date`** on
`transaction_id`. Validation is **structural and quarantines rather than drops** — bad rows
get a `reject_reasons` column and flow through, so nothing is silently lost. Late arrivals are
handled with a precise window: a run for day D reads bronze `file_date ∈ [D-3, D]` and resolves
`event_date ∈ [D-4, D-1]`. Every row carries a **`row_hash`** (content fingerprint over payload
columns), and reference tables carry a **`snapshot_date`** — both feed Gold's change detection
so no-op dimension versions are suppressed. Everything is a **MERGE on the business key**, so
re-running a date is safe.

### Gold + DuckDB — star schema & serving

Gold is the **star schema** — dimensions plus two facts, all built **idempotently** via Delta
`MERGE` / `replaceWhere`:

- **`dim_product`** — SCD-2 (`valid_from` / `valid_to` / `is_current`); any attribute change
  opens a new version, and a discontinuation is a terminal-but-current version so late sales
  still resolve.
- **`dim_store` / `dim_promotion`** — Type-1, overwritten in place and `row_hash`-guarded.
- **`fact_sales`** — line grain; joins `dim_product` **as-of `event_date`**, links
  `dim_promotion` on a flexible sku/category grain (with a `promo_match_count` DQ column),
  resolves region via `dim_store`. MERGE on `[transaction_id]`.
- **`fact_sales_daily`** — pre-aggregated to `[event_date, category, region]` — the serving
  and forecast source.

Gold is exposed through **DuckDB views** built over the Gold Delta tables with `delta_scan`
into `data/warehouse/serving.duckdb`. The views are **lazy and zero-copy**, so they
auto-reflect the latest MERGE with no rebuild — this is the single SQL front door the API, UI,
and forecast all read from.

### Forecasting

Per-series **classical** forecasting with **`statsforecast`** (AutoARIMA / ETS) — **one model
per (category × region) = 32 series** over `fact_sales_daily`, targeting net revenue.
Promotions and seasonality are passed as **known-future regressors**, and a **seasonal-naïve
baseline** is reported so uplift is demonstrable (AutoARIMA WAPE ≈ 0.11 vs ≈ 0.15). Training is
**point-in-time** — an as-of date caps history so there's no leakage — and the model retrains
**weekly via its own Airflow DAG**, persisting a single overwritten artifact in
`models/forecast/`. The `train / predict / evaluate` interface is swappable (Prophet or a GBM
drops in).

### API — FastAPI

A **thin HTTP layer with no business logic** — typed adapters over the already-tested serving,
forecast, and LLM modules. Routes:

| Route                     | What it does                                                                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /health`           | Liveness + readiness — serving-DB presence,`llm_enabled`, latest forecast date. Never 500s.                                                                |
| `GET /dimensions`       | Distinct categories & regions (powers the UI filters).                                                                                                        |
| `GET /metrics`          | Revenue/units totals, by-category, by-region, timeseries over`fact_sales_daily` (`start`/`end` or `lookback_days`, optional `category`/`region`). |
| `GET /forecast`         | Persisted forecast projections, filterable by`category` / `region` / `horizon`.                                                                         |
| `GET /forecast/metrics` | Accuracy scorecard (WAPE / MAPE / RMSE, baseline flag).                                                                                                       |
| `GET /summary`          | LLM NL trend summary.                                                                                                                                         |
| `POST /ask`             | LLM text-to-SQL Q&A (`mode`: `single` or `agent`).                                                                                                      |

`/metrics` and `/forecast` work with **no key**; the two LLM routes return a clean **503** when
`GOOGLE_API_KEY` is unset. Responses are typed Pydantic contracts — failures are **404 / 422 /
503, never 500**.

### LLM — Google Gemini

Two capabilities behind one **swappable `LLMClient` seam** (Gemini today; another provider is
one class):

- **NL trend summary** — aggregates are computed **in SQL** and the model only *narrates* them,
  so the numbers are always correct and never hallucinated.
- **Guarded text-to-SQL Q&A** — a natural-language question becomes a query that runs against
  the Gold views. The guard is the point: **single-`SELECT` only, no DDL, no file functions,
  read-only connection, enforced `LIMIT`**, plus a self-correction loop. Two modes: a one-shot
  `single` call and an `agent` (Google ADK) loop.

### UI — Streamlit

A dashboard that is a **pure API client — zero business logic**, just HTTP calls (swap the
backend with `CPG_API_URL`). Four tabs: **Metrics**, **Forecast**, **Trend Summary**, and
**Ask**. It **degrades gracefully** — if the API is down or the LLM key is missing, the affected
tabs show a friendly message instead of erroring — giving a business user a no-code interface to
everything the platform produces.

---

## Prerequisites

You only need **Docker Desktop** installed and running. Everything else (Python, Java,
Spark, the database, the API, the UI) is inside the containers — you do not install or
run any of it yourself.

*(Optional)* a **Google Gemini API key** turns on the two AI features (trend summary and
"ask a question"). Without it everything else still works; those two screens just say the
AI is disabled.

---

## How to run

Five steps. After this, the whole platform runs itself — you drive it from the Airflow
web page in your browser, not the command line.

### Step 1 — (Optional) add your AI key

Open the `.env` file in the project folder and find the line that reads `GOOGLE_API_KEY=`.
Type your key immediately after the `=`, so the line looks like:

```
GOOGLE_API_KEY=AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
```

Save the file. **No spaces around the `=`, and no quotes.** Skip this step entirely to run
without the AI features (the two AI screens will just say AI is disabled).

> If you add the key **after** the platform is already running, apply it by re-running
> `docker compose up -d` (this restarts the services with the new key — you won't lose any
> data). To check it worked, open http://localhost:8000/health and look for
> `"llm_enabled":true`.

### Step 2 — Start everything

In a terminal, from the project folder, run these two commands (the first sets up the
database once; the second starts the platform):

```bash
docker compose up airflow-init
docker compose up -d
```

Wait a minute or two for the containers to start. Three web pages are now available:

| What                                  | Open in your browser       | Login                     |
| ------------------------------------- | -------------------------- | ------------------------- |
| **Airflow** (runs the pipeline) | http://localhost:8080      | `airflow` / `airflow` |
| **API** (data + AI over HTTP)   | http://localhost:8000/docs | —                        |
| **Dashboard** (the UI)          | http://localhost:8501      | —                        |

### Step 3 — Generate the sample data

The raw data isn't shipped in the repo (it's large and fully reproducible). Create it
once with this command — this is the only command you run by hand:

```bash
docker compose exec api python -m data_generation.generate_raw_data --clean
```

### Step 4 — Turn on the pipeline in Airflow

Open **http://localhost:8080** and log in. You'll see a list of pipelines ("DAGs"). Flip
the **toggle on the left of each one to On** — turn them on in this order and let each
settle before the next:

1. the **`bronze_*`** pipelines (one per data source)
2. the **`silver_*`** pipelines
3. **`gold_pipeline`**
4. **`forecast_*`** (trains the revenue models)

That's it — Airflow now ingests, cleans, builds the star schema, and trains the forecast
automatically, in order, catching up through all the historical dates on its own. You can
watch each one go green in the UI. (This first full build takes a while; let it finish.)

### Step 5 — Publish the data to the dashboard

Once `gold_pipeline` has finished (all green), run this one command to build the views the
API and dashboard read from:

```bash
docker compose exec api python -m src.serving.views
```

Now open the **dashboard at http://localhost:8501** — explore metrics, request a forecast,
read the AI trend summary, and ask questions in plain English (the last two need the key
from Step 1).

**To stop everything:** `docker compose down`.

---

## Troubleshooting

| Symptom                                                      | What to do                                                                                                                                                                                                                                                                                                                |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The AI screens say**"AI is disabled"**                       | The key isn't reaching the app. Check`.env` has `GOOGLE_API_KEY=<your key>` (no spaces, no quotes), then run `docker compose up -d` again. Confirm at http://localhost:8000/health that `"llm_enabled":true`. Setting the key with `export` in your terminal is **not** enough — it must be in `.env`. |
| The dashboard shows an**error about reaching the API** | The API isn't up yet (or still starting). Give it a minute, then reload. Check it directly at http://localhost:8000/health — you want`"status":"ok"`.                                                                                                                                                                  |
| The dashboard loads but**charts are empty**            | The data hasn't been published yet. Make sure`gold_pipeline` has finished (all green) in Airflow, then run Step 5 (`docker compose exec api python -m src.serving.views`).                                                                                                                                            |
| **"port is already allocated"** when starting          | Another program is using port 8080, 8000, or 8501. Stop it, or stop a previous run with`docker compose down`, then try again.                                                                                                                                                                                           |
| A pipeline (DAG)**went red** in Airflow                | The pipelines stop on the first failed date by design (so nothing builds on bad data). Open the red task's log in Airflow, fix the cause, then click**Clear** on that task to retry from there.                                                                                                                     |

---

## Testing

```bash
uv run pytest -q                 # full suite
uv run pytest tests/test_gold.py # one module
```

The suite is **hermetic** — Spark tests use tiny inline fixtures (no generated data
required), and the API/LLM tests stub the model and use a temp DuckDB (no API key
required). It exercises bronze ingest, silver conform/dedup/quarantine, gold SCD-2 +
facts, point-in-time windowing, the forecast pipeline, the read-only SQL guard, and the
API routes.

---

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and PR:

- **lint** — `ruff check` + `ruff format --check` (via `uvx`, no extra deps)
- **test** — `uv sync --frozen` → `uv run pytest -q` on **Java 17**, with `~/.ivy2`
  cached so the Delta jar is fetched only once. No secrets required (tests are hermetic).

---

## Extension points

The system is built to be inherited and extended:

1. **Add a table** — drop a YAML spec under `jobs/<layer>/`; the runner and DAGs pick it
   up automatically (no DAG edits).
2. **Add a transform** — one file under `src/silver/` or `src/gold/`, registered in that
   layer's `registry.py`.
3. **Swap the forecast model** — implement the `train()/predict()/evaluate()` interface
   in `src/forecast/` (statsforecast → Prophet/GBM is a drop-in).
4. **Swap the LLM provider** — implement the `LLMClient` protocol in `src/llm/client.py`;
   the read-only SQL guard and NL logic stay provider-agnostic.
5. **New API/UI surface** — thin adapters in `src/api/` and `src/ui/` over the
   already-tested core modules.
6. **Add Alerting mechanism** - if a run fails , it should notify the user 
  (either through email or pagerDuty)
7. **Clean data** - Add more rules to clean the data which is relevant to business
8. **Error handling** - Add extensive error handling code blocks

---

## Project structure

```
src/
  run_job.py          layer-aware metadata runner (CLI entry point)
  job_spec.py         loads jobs/<layer>/*.yaml specs
  layer_job.py        shared silver+gold engine (modes: full/date/snapshot/window)
  spark_session.py    Delta-enabled SparkSession factory
  delta_io.py         write_overwrite / merge_upsert / read_changes helpers
  audit.py            DuckDB ingestion audit + watermarks
  bronze/             faithful ingest (readers + engine)
  silver/             conform_product / store / promotions / seasonal + registry
  gold/               dim_* (SCD-2 product) + fact_sales[_daily] + registry
  serving/            DuckDB delta_scan views → serving.duckdb
  forecast/           statsforecast per-series models (config/data/model/run)
  llm/                Gemini client, guarded text-to-SQL, ADK agent, summaries
  api/                FastAPI routes (metrics / forecast / summary / ask)
  ui/                 Streamlit dashboard (pure API client)
jobs/{bronze,silver,gold}/*.yaml   table specs — the metadata that drives everything
airflow/             LocalExecutor compose + Dockerfile + dags/
data_generation/     deterministic raw data generator (seed=42)
tests/               hermetic pytest suite
docs/                PLAN.md + adr/
docker/app.Dockerfile + docker-compose.yaml
```
