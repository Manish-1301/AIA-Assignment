# CPG Sales Intelligence Platform — Project Plan

> **Status (2026-06-24):** ingestion runs the **§0 per-source-cadence design**; gold is materialized over the
> business window (`fact_sales` ~3M rows, `fact_sales_daily`, `dim_product` SCD-2, `dim_store`, `dim_promotion`),
> and the downstream stack reads it live via `data/warehouse/serving.duckdb`. **Downstream stack:** Step 5
> (DuckDB serving), 7 (statsforecast, `models/`), 8 (LLM `src/llm/`, Gemini — live), 9 (FastAPI `src/api/`),
> 10 (Streamlit UI), 11 (full-stack `docker-compose.yaml`, project `cpg`).
> **Evaluation context:** AIA Engineer "vibe coding" project — build a working *skeleton*
> end-to-end. Breadth over depth; no production-grade infra or deep ML required.

---

## 0. Modeling Rebuild (2026-06-22 — deadline extended)

> Deadline extended → rebuilt the ingestion model with **explicit, per-source cadence
> semantics**. This section is the source of truth for the rebuild and **supersedes** the cadence,
> windowing, and reference-table notes elsewhere in this doc where they conflict. **Built + history loaded**
> — build/backfill mechanics and the per-date-vs-bulk perf lesson are in §0.8.

### 0.1 New window & volume
- **Business window:** `2025-01-01 → 2026-06-21` (**537** event-dates inclusive; 365 in 2025 + 172 in 2026).
- **Scale:** **~500 SKUs** (seed ~480 + launches over the window) **× ~125 stores** (within the 100–150 target;
  ~120 baseline + a few opens) → target **~2.7–3.2M** sales rows (sparse daily activity ~8–10% of store×SKU
  combos). Dial the daily active-rate to land near 2.5M if desired.

### 0.2 Cross-cutting rules
- **Layers:** raw → **Bronze** (Parquet) → **Silver** (Delta) → **Gold** (Delta). Unchanged.
- **`trans_timestamp` on EVERY table, EVERY layer** — the **wall-clock moment the row was loaded**
  (`now()` at write time), stamped on **insert *and* update**. It is a pure **audit/lineage** column: it
  tells you *when* a row was physically loaded / last-touched and by which batch — nothing more. It does
  **not** drive any merge logic and is **not** part of `row_hash`. (Idempotency comes from
  MERGE-on-business-key / `replaceWhere`, **not** from this value, so a wall-clock stamp that legitimately
  differs across reruns is fine.) `ingest_ts` is **removed** — folded into this single timestamp. On SCD-2,
  each version row carries the load time of the run that opened it; closing a version (an UPDATE) refreshes
  it to the closing run (`valid_from` remains the version's birth).
- **`row_hash` (change-detection) on every silver table (carried into gold)** — a content fingerprint
  (Data Vault `HASH_DIFF`) over the **business/tracked payload columns ONLY**, deliberately **EXCLUDING**
  the merge key, `trans_timestamp` (it's a load-time audit stamp, never content), and all bronze lineage
  metadata (and **`snapshot_date` for product**, since content is compared *across* snapshots). It is a *change-detection* column, NOT a unique
  row identifier — identical content collides on purpose. The **merge key still does the dedup**; `row_hash`
  suppresses **redundant content / no-op versions** the key can't see. It **drives merge logic** where SCD/Type-1
  decisions are content-based: gold `dim_product` SCD-2 opens a new version only when incoming `row_hash` ≠
  current version's; `store_clean`/`promotions_clean` Type-1 UPDATE (and bump `trans_timestamp`) only when
  `row_hash` differs (replaces the old multi-column compare guard). On `transactions_clean` it is **informational
  only** (transaction_id + keep-latest already dedups) — but doubles as a **surrogate dedup key** if a sales
  feed ever lacks a reliable `transaction_id`.
- **Idempotency:** every layer rerun-safe via `replaceWhere` (snapshot/date overwrite) or `MERGE` on a
  business key. No blind appends. Second run of date D ⇒ identical table state.
- **Scheduling — `CronTriggerTimetable` for ALL scheduled DAGs** (not just promotions/store). Fires *at*
  the cron instant with `logical_date == file/snapshot date`, no interval lag. **`_floor_to_cadence` is STILL
  needed** (correction): flooring did two jobs — (a) correct interval-cron *lag*, (b) map a daily gold date to
  the cadence snapshot date it waits on. `CronTriggerTimetable` removes (a) only (the floor now lands on a date
  that actually HAS a run — the real win), but (b) remains because gold is daily and silver isn't. See §0.6 DAG wiring.
- **Late arrivals (sales only):** spec = ≤3 days late ⇒ date-windowed reprocessing uses **lookback = 4**
  (1-day normal latency + 3 late), folded in via MERGE.
- **Fail-and-stop, NEVER skip (ingestion DAGs bronze→silver→gold):** `depends_on_past=True` +
  `max_active_runs=1` + `catchup=True` → dates run strictly one-at-a-time in order; a failed date blocks
  every later date. **No `soft_fail` sensors** — a sensor that can't find its upstream data **fails** (no
  skip/mark-success); bronze already hard-fails on a missing raw file, silver/gold sensors now match.
  A failed run stays `failed` at that date, downstream dates queue behind it, nothing advances until a
  human fixes + clears it. **Deliberate tradeoff:** one bad/missing day halts the whole pipeline
  (correctness over availability). Recovery = replay-in-order via catchup, NOT a re-derive job.

### 0.3 Per-source design

**Sales** — daily `0 0 * * *`; file for date D holds business **event_date D-1**; late ≤3 days.
- **Bronze (Parquet, faithful as-landed):** partition **`file_date`** (= landing/logical date), idempotent via
  **dynamic partition overwrite** (NOT MERGE — bronze is Parquet). `event_date` kept as a *column*; late rows
  simply live in the `file_date` partition of the file that carried them. Dedup + event_date reorg happen in silver.
- **Silver:** dedup keep-latest-by-`file_date`, conform/validate → **quarantine** (rows preserved with array
  `reject_reasons`, NOT dropped). MERGE `[transaction_id]`, partition+prune `event_date`.
  **Precise late-window read:** a record for event_date E can arrive in files `[E+1, E+4]` (on-time→3-late), so
  run D reads bronze **`file_date ∈ [D-3, D]`** (4 partitions), filters to **`event_date ∈ [D-4, D-1]`**, and
  merges. Event_date D-1 keeps refining over the next 3 runs as late rows trickle in — idempotent MERGE makes it safe.
- **Gold `fact_sales`** (line/transaction grain): `mode: window`, **lookback 4** on `event_date`; join
  `dim_product` **as-of** event_date (`event_date BETWEEN valid_from AND valid_to`); promo linkage (§0.4);
  MERGE `[transaction_id]`, partition+prune `event_date`.
- **Gold `fact_sales_daily`** (cat×region×date agg): re-aggregate the same window → MERGE `[event_date, category, region]`.

**Product_master** — weekly **Mondays** `0 0 * * 1`; changes-only → **SCD-2** in gold.
- **⚠ Genesis seed (the 2025-01-01 catch):** 2025-01-01 is a **Wednesday**; a Monday `CronTriggerTimetable`
  first fires **2025-01-06**. A "changes-only" feed can't establish the pre-existing catalog, and SCD-2
  needs a baseline. ⇒ a **one-off manual/bootstrap ingest** lands the **full opening catalog** at
  `snapshot_date=2025-01-01` (~480 SKUs, each `valid_from=2025-01-01`); ongoing weekly **launches grow active
  toward ~500**. The weekly timetable handles 2025-01-06 onward. Only the *trigger* is off-schedule — silver
  change-points & gold SCD-2 treat the seed as an ordinary change-point.
- **Bronze (Parquet):** snapshot per Monday, partition `snapshot_date`, idempotent via **dynamic partition overwrite**.
- **Silver:** keep change-point history, MERGE `[sku, snapshot_date]` **insert_only**.
- **Gold `dim_product` SCD-2 — Option B (incremental) ONLY:** `valid_from/valid_to/is_current`,
  deterministic `product_sk = sha2(sku‖valid_from)`; **ANY** attribute change opens a new version;
  discontinuation = terminal version (`status=discontinued`, open `valid_to`, `is_current=true`) so
  historical/late sales still resolve to it. **Build = Option B:** read scoped silver delta
  (`snapshot_date={ds}`) + scoped gold current slice (`is_current=true AND sku IN incoming`) to find each
  open version's `valid_from`; two-leg/null-`mergeKey` SCD-2 MERGE (close leg `mergeKey=sku` →
  `is_current=false, valid_to=ds-1`; open leg `mergeKey=NULL` → insert new). **`row_hash` is REQUIRED for
  idempotency** (staging filtered `current.row_hash <> incoming.row_hash` → a rerun of `ds` yields empty
  staging = no-op; without it the open leg would re-insert a duplicate `product_sk`). **Out-of-order guard:**
  `incoming snapshot_date <= current valid_from` → quarantine, never corrupt the dim (safe because product is
  weekly, in-order via `depends_on_past`, no late-arrival spec). **No Option-A re-derive/rebuild job** (rejected
  by user); recovery = ordered catchup replay. Closing a version is an UPDATE → its `trans_timestamp` = the
  closing run (last-touched); "version birth" is `valid_from`.

**Promotions** — monthly **1st** `0 0 1 * *`; **incremental** (no full load); each promo has a lifespan.
- **Row shape:** `promo_id, sku, category, region, start_date, end_date, discount_pct`.
- **Bronze (Parquet):** snapshot per month, partition `snapshot_date`, dynamic partition overwrite.
- **Silver:** MERGE `[promo_id]` upsert (handles a promo re-sent/adjusted in a later file); carries a
  **`snapshot_date`** column advanced only on a real `row_hash` change (bounds the gold incremental read).
- **Gold `dim_promotion` Type-1, INCREMENTAL** (see Type-1 build note below), carries `discount_pct`.

**Stores** — quarterly `0 0 1 1,4,7,10 *`; **opened/closed deltas only**; nullable `closed_date`.
- 2025-01-01 **is** a Q1 start → aligns, no special handling.
- **Bronze (Parquet):** snapshot per quarter, partition `snapshot_date`, dynamic partition overwrite.
- **Silver:** MERGE `[store_id]` — an "opened" row inserts; a "closed" row updates the existing row's
  `closed_date`; carries a **`snapshot_date`** column advanced only on a real `row_hash` change (bounds the gold incremental read).
- **Gold `dim_store` Type-1, INCREMENTAL** (see build note): `opened_date`, `closed_date`, derived `is_active = (closed_date IS NULL)`.

**Type-1 dim build (both `dim_store` & `dim_promotion`) = INCREMENTAL** (NOT full read — user choice):
read silver `WHERE snapshot_date == ds` (the rows whose content changed at that snapshot — silver carries a
`snapshot_date` column it advances only on a real `row_hash` change), MERGE on `store_sk`/`promo_sk`,
`row_hash`-guarded. **Replay-safe by design:** `snapshot_date` is the source's *logical* snapshot, independent
of wall-clock, so a catchup/replay of historical date D still reads exactly D's changed rows — this is why the
read is bounded by `snapshot_date` and **not** by `trans_timestamp` (now a wall-clock load stamp that on
replay equals the replay day, not D). Snapshot DAGs fire on dates that are also gold dates
(`CronTriggerTimetable`, logical_date = snapshot_date) so deltas align; **every non-snapshot day the read is
empty → no-op.** No watermark state — idempotent merge is the correctness guarantee, the `snapshot_date`
filter just bounds the read.

**Kept as-is:** static `dim_date` calendar + `seasonal` table.

### 0.3b Bronze ingest principle (all sources)
**Parquet, faithful as-landed** — bronze mirrors the file, no reshaping. **Idempotency = dynamic partition
overwrite** (rewrite the partition the run owns), **never MERGE** (MERGE is Delta-only; bronze is Parquet).
Each file fully owns its partition (sales→`file_date`, references→`snapshot_date`), so overwrite is clean.
- **All-string read** — no type coercion in bronze (silver does `try_cast` under Spark-4 ANSI).
- **JSONL (online) exploded to line grain**; **schema drift by column presence** (pos_modern discount col
  may be present/absent → carry or null, never fabricate).
- Reader strategies per shape: `csv_raw` (pos_legacy, references), `csv_schema_drift` (pos_modern), `json_explode` (online).
- Lineage cols: `source_file`, `file_date`/`snapshot_date` + **`trans_timestamp`** (the single timestamp =
  wall-clock load moment; `ingest_ts` removed/folded into it).

### 0.4 Promo ↔ fact linkage (flexible grain)
A sales line `(sku, store→region, sku→category, event_date)` matches a promo when:
`event_date BETWEEN promo.start_date AND promo.end_date` **AND** `region` matches **AND**
(`promo.sku = line.sku` **OR** `promo.sku IS NULL AND promo.category = line.category`).
**Tie-break for multiple matches = a deterministic total order (reproducible → idempotent):**
`ORDER BY (promo.sku IS NOT NULL) DESC` (sku-level beats category-level — "most specific wins"),
then `discount_pct DESC` (best deal within a level), then `promo_id DESC` (final unique tiebreak) → pick rank 1.
Result: `is_promo = true`; `discount_amount` derived from `discount_pct` when the feed carries no discount
(legacy POS sends none), else the POS-supplied value. **Also emit `promo_match_count`** on the fact (a DQ
signal — how many promos a line matched before tie-break; surfaces overlap rather than hiding it).

### 0.5 Generator design (for the later build)
**Outputs** (`data/raw/`): `sales/<source>/date=<file_date>/` (3 feeds, daily),
`product_master/snapshot_date=<monday>/` (weekly + 2025-01-01 seed), `promotions/snapshot_date=<1st>/` (monthly),
`stores/snapshot_date=<quarter-start>/` (quarterly), `seasonal/` (static).

**Rules (each falls out of a locked decision):**
1. **ALWAYS emit a file on every scheduled date — even empty.** Fail-and-stop sensors (§0.2) hard-wait on
   bronze `_SUCCESS`, so a quiet week/quarter still produces a **zero-change file** (silver merge of an empty
   snapshot = no-op). Applies to product/promo/store.
2. **Sales late-arrival = a delivery mechanic.** Route each business `event_date E`'s rows to
   `file_date = E + 1 + late_offset`, `late_offset ∈ {0,1,2,3}` decreasing-prob (most at 0). ⇒ `file_date D`
   holds mostly `event_date D-1` + a thinning tail from D-2…D-4 — exactly what silver `[D-3,D]` + gold lookback-4 catch.
3. **Genesis seeds @ 2025-01-01:** product opening catalog (~480 SKUs, `launch_date ≤ 2025-01-01`,
   `status=active`; launches over the window → ~500 active) + store baseline (~120, `opened_date ≤ 2025-01-01`,
   `closed_date=null`; a few opens → ~125–150). (2025-01-01 also = Q1 store start +
   month-1 promo start, so those align; only product is the off-cadence seed.)
4. **Changes-only feeds carry only deltas:** product weekly = launches + modifications (price/attr → exercise
   SCD-2) + discontinuations (`status=discontinued`, `discontinued_date`); promo monthly = that month's new
   `promo_id`s, **mixed grain** (some sku-level, some `sku=null` category-level), occasional **overlapping
   windows** (exercise tie-break + `promo_match_count`); store quarterly = that quarter's opens/closes only.
5. **3 real feed schemas + injected DQ errors** (feed silver validation/quarantine): `pos_legacy` CSV v1
   (legacy names, **no discount**, odd ts), `pos_modern` CSV v2 (has `discount`, ISO ts, **with schema drift** —
   discount col absent in some files), `online` JSONL (nested order→items, **exploded** in bronze, own ts).
   Sprinkle bad rows (null sku, negative qty, unparseable ts, unknown store/sku, bad currency).
6. **Deterministic + realistic coupling:** seeded RNG; demand per `(event_date, store, sku)` =
   base × seasonal(region×month) × promo-uplift(when active) × weekday/weekend × trend × noise; price = product's
   **as-of `list_price`** (so SCD-2 price changes move revenue); discount on modern/online when a promo matches.
   This gives SCD-2 / promo join / forecast real signal.

**Fix prior quirk:** old generator hard-bound `write_reference` to `END_DATE` (couldn't emit in-window cadence
snapshots — see [[airflow-incremental-demo-harness]]). Rebuild must emit **every cadence snapshot across the
window** as a first-class loop driven by the same cron calendars the DAGs use, not a single end-of-window dump.

### 0.6 DAG wiring
**Topology (keep prior 3-tier):** bronze DAGs one-per-source on their cadence (`bronze_pos_legacy/modern/online`
daily, `bronze_product_master` Mon, `bronze_promotions` monthly, `bronze_store_reference` quarterly,
`bronze_seasonal` static); silver DAGs one-per-table same cadence as their bronze; gold = the **single
consolidated daily `gold_pipeline`** (dims → `fact_sales` → `fact_sales_daily`, intra-DAG `depends_on` order).
Rebuild changes only the *task internals* (dim_product Option B, dims incremental, facts `mode: window`), not the DAG shape.
(`dim_date` + `seasonal` are **static** — built once / on data change, not on the daily critical path; the daily
"dims" that matter are `dim_product`/`dim_store`/`dim_promotion`, each a no-op except on its snapshot date.)

**Universal knobs (every scheduled DAG):** `CronTriggerTimetable` + `depends_on_past=True` + `max_active_runs=1`
+ `catchup=True`, **no `soft_fail`** (the §0.2 fail-and-stop contract).

**Cross-layer sensors:**
- **bronze → silver = NO flooring** — same cadence + same `logical_date`, so a plain same-date `_SUCCESS`
  sensor (`silver_transactions @ D` waits on 3 bronze sales `@ D`; `silver_product_clean @ D` waits on `bronze_product_master @ D`).
- **silver → gold = flooring REQUIRED** — `gold_pipeline` is daily but consumes weekly/monthly/quarterly silver,
  so each gold task's `ExternalTaskSensor` floors the gold date to the producer's cadence (gold `D` → last Monday /
  month-1st / quarter-start) and waits for `silver_<ref> @ floored_date`. On a snapshot date it's the real wait;
  other days it's a satisfied-immediately guard on a past, completed run (never a forever-wait).

**Why it stays simple — the decoupling property:** the fact window `[D-4, D-1]` is strictly **before** D, so
`fact_sales @ D` needs only dim versions valid **≤ D-1** — from snapshots that landed earlier and were already
applied by prior gold runs. The same-day snapshot (e.g. Monday-D product change, `valid_from=D`) never touches
the window. With intra-run dim→fact ordering + `depends_on_past`, **facts always see current dims with no extra
synchronization** — the floored silver sensor is the only cross-layer wait. (Kept `gold_pipeline` consolidated
rather than split into per-cadence gold DAGs: splitting just moves the same flooring onto a new gold-fact→gold-dim edge.)

**Genesis seed in DAG terms:** 2025-01-01 is off-schedule (Wed), so (1) **one-off manual trigger** of
`bronze_product_master` + `silver_product_clean` for `logical_date=2025-01-01`; (2) `gold_pipeline`'s own daily
2025-01-01 run reads `silver product_clean snapshot_date=2025-01-01` and applies the seed (no manual gold step).
**Footgun:** the product cadence-floor must **clamp to 2025-01-01** for the first partial week — naive "floor to
last Monday" on 01-02…05 → 2024-12-30 (pre-window, no run) → waits forever. Floor calendar = `{2025-01-01 seed} ∪ {Mondays ≥ 01-06}`.

### 0.7 Open / deferred
- Exact silver sales validation rule-set (FK validity, non-negative qty, parseable ts, event_date sanity) — pattern (quarantine, not drop) is locked; current rules are structural (null store, invalid qty, unparseable ts).
- Generator rebuild (§0.5) — **DONE** (raw staged for the full window: 536 sales files/source, 77 product snapshots incl. the 2025-01-01 seed, 18 monthly promos, 6 quarterly stores).

### 0.8 Build & backfill mechanics (2026-06-23)
**Code is on §0.** `trans_timestamp` = single wall-clock load stamp (`ingest_ts` removed; `bronze/engine.py` +
`layer_job.py` stamp `now()`); silver `store_clean`/`promotions_clean` carry `snapshot_date`; gold
`dim_store`/`dim_promotion` read `mode: window, date_col: snapshot_date, lookback 0`. Verified on real data.

**Historical load = BULK, not per-date** (`scripts/bulk_finish.py`). The per-date incremental backfill
(`scripts/backfill_all.py`) is **pathologically slow over a 530-date window**: per-date MERGE cost creeps
~linearly (46s → 180s/date, ⇒ 12–25h total) because every commit grows the Delta **`_delta_log`**, which each
subsequent MERGE's snapshot-reconstruction must read. `OPTIMIZE`/`VACUUM` bound *data* files but **not the
commit log**, so compaction only slows the creep. **Two fixes:**
1. **`src/layer_job.py` window read no longer casts the partition column** — the `F.col(date_col).cast("date")`
   defeated Delta **partition pruning** (full-table scan that grew with history). Now it branches on the column
   type (date literals for Delta date cols; lexicographic ISO-string compare for bronze string partitions),
   keeping the predicate prunable. ~8× per-date speedup, and it also speeds the live Airflow gold runs.
2. **Bulk historical load** reuses the *same* engine + transforms with inputs forced `mode: full` and output
   `write: overwrite` (one commit per table): finish bronze (skip-existing) → replay reference snapshots →
   dims in order (idempotent) → bulk-overwrite silver `transactions`, gold `fact_sales`, `fact_sales_daily`.
   **11 min vs 12–25h.** Proven **row-identical** to per-date (`scripts/verify_bulk.py`: 0 row diffs over 1.56M
   rows on the closed range; only the audit `trans_timestamp` differs). Equivalence holds because the fact
   transforms are **date-agnostic** pure joins, `dim_product` is joined **as-of** (stable once its snapshot
   lands), promos are **insert-only** (540 ids, never modified), and store deltas are `closed_date`-only
   (`region` — the joined attribute — is stable). After the overwrite, `OPTIMIZE` + `VACUUM(0)` the fact/
   transaction tables to compact (≈560 files/table). **Use bulk for the one-time history, per-date/Airflow for
   the ongoing tail.**

**Airflow handoff (06-15 → 06-21):** advance each DAG's `next_dagrun` to its cadence cutoff via the
mark-success trick (daily `bronze_pos_*`/`silver_transactions`/`gold_pipeline` → 2026-06-14; product →
2026-06-08; promo → 2026-06-01; store → 2026-04-01), `reserialize`, then unpause all → catchup fires only the
post-cutoff sales + the 06-15 weekly product SCD-2 snapshot (promo/store idle till July). The `fact_sales`
4-day late window finalizes event_dates 06-10→06-13 as their stragglers land. (Pointer mechanics: [[airflow-incremental-demo-harness]].)

---

## 1. Problem (recap)

A mid-size CPG company wants to understand sales performance across product
categories and regions. We must deliver, as a working skeleton:

1. A clean, reliable, queryable data foundation (with real DQ issues handled).
2. Predictive intelligence — revenue forecast by category / region / season.
3. An AI/LLM component — NL summaries of trends + question-answering over data.
4. An API serving predictions, summaries, and insights.
5. A simple no-code UI (view metrics, request predictions, ask questions).
6. Production readiness — containerized, tested, CI/CD, easy to inherit.

---

## 2. Target architecture

```
              ┌──────────────── AIRFLOW DAG (daily schedule, one run per business date) ───────────────┐
              │                                                                                          │
   RAW FILES  │  pos_legacy (CSV v1) ┐                                                                   │
   (data/raw) │  pos_modern (CSV v2) ┼─► BRONZE ──► SILVER ──► GOLD ──► (refresh DuckDB / forecast)      │
   daily      │  online (JSONL)      ┘   (Spark)    (Spark)   (Spark)                                    │
   landing    │  + reference snapshots                                                                   │
              └──────────────────────────────────────────────────────────────────────────────────────-─┘
                                                            │
                          GOLD (Delta) ──► DuckDB (views) ──► API (FastAPI) ──► UI (Streamlit)
                                                                  ├─► Forecast model
                                                                  └─► LLM (Gemini): NL summary + text-to-SQL Q&A
```

**Orchestration = Airflow. Storage truth = Parquet (bronze) + Delta Lake (silver/gold). SQL front door = DuckDB (views over gold Delta via `delta_scan`).**

### Tech stack

| Concern | Choice | Notes |
|---|---|---|
| Package / env | **uv** | already initialized; `pyproject.toml` + `uv.lock` committed |
| Orchestration | **Apache Airflow** (LocalExecutor) | daily DAG; one run per business date; backfill = replay history |
| Transform engine | **PySpark 4.1.1 (local mode, 1 container)** | `spark.driver.memory` env-tunable (default 4g); justified by ~3M rows; pinned to 4.1.1 = highest Spark delta-spark 4.3.0 supports |
| Storage | **Parquet** (bronze) + **Delta Lake** (silver/gold) | bronze = append-only raw Parquet; silver/gold = Delta for MERGE upserts + `replaceWhere` (idempotent incremental) |
| Serving / query | **DuckDB**, views over gold Delta (`delta_scan`) | embedded, no server, zero-copy |
| API | **FastAPI** (planned) | predictions, summaries, insights |
| Forecast | lightweight model (planned) | data-driven, not hardcoded |
| LLM | **Google Gemini** (single-call + **Gemini-native Google ADK agent**) | NL summary + text-to-SQL Q&A behind one swappable `LLMClient` seam (provider-pluggable) |
| UI | **Streamlit** (planned) | no-code business interface |
| Container | **Docker** + docker-compose | |
| CI | **GitHub Actions** | lint + tests |

---

## 3. Ingestion data model & medallion layers — see §0

**The Modeling Rebuild (§0) is the current ingestion design and supersedes this section.**
Sources / cadences / volumes / DQ → §0.1, §0.3, §0.5; bronze/silver/gold layer designs → §0.3,
§0.3b, §0.4; DAG wiring → §0.6.

---

## 4. Serving & forecast design

### Serving
- DuckDB **views over gold Delta** (`delta_scan`, zero-copy, always fresh). Powers metrics,
  forecast inputs, and text-to-SQL Q&A. Because the views are **lazy** and the API/LLM/forecast
  open a **fresh read-only connection per request**, every query auto-reflects the latest gold
  MERGE — **no rebuild on a data refresh**. Re-run `python -m src.serving.views` ONLY to first-create
  `serving.duckdb` or to onboard a **new** gold table; kept **manual** (the builder opens the file
  read-write → a brief DuckDB single-writer lock vs the read-only API, so a per-run auto-rebuild
  would add contention to solve a non-problem).
- **Serving reports only dim-attributed sales (2026-06-24 fix; ADR 0005).** The rebuilt gold carries a
  small **unattributable DQ tail** — line items whose store/SKU didn't resolve to a dim → **NULL
  category/region** (~10% of `fact_sales_daily` *rows* collapse here, ≈0.2–0.3% of revenue). The forecast
  layer already drops these (they belong to none of the 32 category×region series); the **serving/metrics +
  summary consumers now do too** (`src/api/metrics.py` `_ATTRIBUTED` predicate on `dimensions()` + all
  `metrics()` aggregations; `src/llm/summary.py` window). This is a consumer-side policy (not baked into the
  views, which stay a faithful gold mirror). It also **fixed a hard bug**: a NULL category flowing into the
  typed `Dimensions(list[str])`/`NamedRevenue(name:str)` API contract raised pydantic → **500** → the UI's
  `requests.json()` blew up with `JSONDecodeError`. All endpoints 200 after the fix.

### Forecast design (Step 7) — locked
**Problem framing.** "Revenue forecast by category / region / season." Forecast input is
`fact_sales_daily` (grain `event_date × category × region`). We forecast the **daily
`net_revenue`** series — **one series per (category × region) = 8 categories × 4 regions = 32
series**. "Season" is **not** a separate model: it's a feature / roll-up (`dim_date.season`,
`is_holiday_period`, and the `seasonal_clean` region×month index); daily predictions aggregate
up to season for reporting.

**Model family — per-series classical (Option B).** One purpose-built time-series model
**per series** via `statsforecast` (**AutoARIMA / ETS**) —
native trend + weekly/yearly seasonality and prediction intervals out of the box. Promo and
seasonal signals enter as **regressors** (scheduled promo windows from `promotions_clean` /
`dim_promotion` are **known for future dates**, as are calendar/seasonal features). A
**seasonal-naïve baseline** (same-day-last-week / last-year) is reported alongside so we can
*demonstrate* uplift, not assert it. (Considered and rejected for the skeleton: a single global
gradient-boosting regressor — simpler ops but doesn't natively model per-series trend; and a
hybrid — more moving parts than a skeleton needs.)

**Multi-step mechanism — known-future features, no recursion.** Forecasts use only features
known for future dates (calendar, seasonal index, scheduled promotions), so the model produces
**single-shot multi-horizon** output with no recursive lag feedback / error compounding. Lag /
autocorrelation features are a documented later enhancement.

**Training window — expanding (not rolling).** Each retrain fits on the **full history up to its
run date** (anchored start `2025-01-01`, end slides forward). Chosen over a rolling/sliding
window because we only have ~1.5 years (barely over one yearly cycle); trimming the front would erode the
already-thin yearly seasonality, and there's no concept-drift or compute reason to forget the
past on this volume. Exposed as a config knob (`train_window_days = None` = expanding;
set an int = rolling) so the real-world rolling pattern is available without a code change.

**Retrain cadence — weekly, data-gated.** Retrain is cheap (~1–2 min, 32 series, plain
pandas/numpy — **not** the `cpg_spark` pool) so it can be frequent; weekly keeps the model's
anchor fresh (classical models are anchored to their last training date, so staleness — not
training cost — is the real risk). **Cadence ≠ training window:** every weekly run still fits on
the full expanding history; "weekly" only controls how often we re-anchor.

**Serving — on-demand from a persisted artifact.** The scheduled retrain **overwrites a single
artifact in `models/forecast/`** (4 files: `statsforecast.pkl` / `meta.joblib` /
`predictions.parquet` / `metrics.parquet`) — there is always exactly one fitted model on disk, the
most recent; no per-run `run_date=…/` directories accumulate (`run_date` lives in `meta.joblib`).
The API loads that artifact and **projects forward in milliseconds** at request time — *inference*
is on-demand; only *training* is scheduled (a 1–2 min fit is too slow to run inside an HTTP call).
Output / predictions schema: `(run_date, target_date, category, region, horizon, yhat, yhat_lower,
yhat_upper)`.

**Evaluation.** Time-based split (no shuffling), rolling-origin backtest, hold out the last N
days. Metrics **WAPE/MAPE + RMSE** (WAPE suits revenue). Target transform `log1p(net_revenue)`.

**Code shape.** `src/forecast/` behind a **stable, swappable interface** (`train()`,
`predict(horizon)`, `evaluate()`) — extension point #4 (swap the model behind the interface).
Trains off the DuckDB serving view over `fact_sales_daily` (Step 5 lands first).

**Orchestration (forecast retrain DAG).** Weekly **`CronTriggerTimetable("0 0 * * 1")`** so its
`logical_date` is the Monday at 00:00 — the *same* logical date as that Monday's `gold_pipeline`
run. **Gated on that day's gold ingest, not a disk poke:** an **`ExternalTaskSensor` on
`gold_pipeline`** (same-date whole-DagRun success, reschedule mode, off the `cpg_spark` pool) holds
the retrain until the Monday gold run lands — the same downstream-waits-on-upstream pattern gold
uses for silver. Because the rebuilt gold is date-driven (run D ingests **event_date D-1**), after
Monday D's gold run `fact_sales_daily` holds data **through the prior Sunday**; the retrain trains
**as-of that Sunday** via **`--run-date {{ macros.ds_add(ds, -1) }}`**, which caps history at
`event_date <= D-1` (all that was known on the Monday — point-in-time, replay-safe) and anchors the
forecast origin there so predictions begin the Monday. **Fail-on-no-data (fail-and-stop):**
`cmd_retrain` aborts if the history is empty or `max(event_date) < run_date` (gold didn't reach the
as-of Sunday ⇒ incomplete ingest) rather than silently training on a truncated history; combined with
`depends_on_past=True` + `max_active_runs=1`, a failed/blocked week stops the next. **No full-history
backfill:** `start_date = 2026-06-08` + `catchup=True` anchor the first run at Jun 8 (not the dataset
start) and it runs every Monday onward — the gold-readiness sensor + fail-on-no-data guard naturally
park/stop any Monday whose gold data hasn't landed, so no fixed `end_date` is needed. (A temporary
`end_date 2026-06-21` was used to demo exactly the Jun 8 + Jun 15 runs, then removed.)

**Forecast↔gold schema coupling (kept current with the rebuilt silver).** `data.py` reads
`promotions_clean.discount_pct` (the rebuilt promo column; promos carry `category` directly, so no
`product_clean` sku→category join) and `load_history` excludes null `category`/`region` rows — a small
(~0.2–0.3%) line-grain DQ tail of *unattributable* sales whose store/sku didn't resolve to a dim, which
belong to none of the 32 (category×region) series.

### Orchestration — see §0.6

DAG topology, scheduling (`CronTriggerTimetable` on all ingestion DAGs), the fail-and-stop contract,
and cross-layer sensors for the bronze→silver→gold pipeline are in **§0.6**. (The forecast retrain DAG
is described above under Forecast design; it is modelling, not ingestion, and waits on a
gold-readiness `ExternalTaskSensor` with its own fail-on-no-data guard.)

---

## 5. Downstream (later steps, high level)

- **Forecast** (design locked — see "Forecast design" below). Per-series classical
  time-series models over `fact_sales_daily`; target = `net_revenue`; one model per
  **(category × region)** = **8 × 4 = 32 series**. Expanding-window training, weekly
  retrain (data-gated), on-demand serving from a persisted artifact.
- **LLM (Google Gemini, `src/llm/`)**: (a) NL summaries of trends from aggregates —
  DuckDB computes the numbers, the model only narrates them (can't invent figures);
  (b) text-to-SQL Q&A over the DuckDB `gold.*` serving views behind a **guarded** schema
  prompt (read-only single-SELECT validation + LIMIT cap + read-only connection). The
  provider sits behind a swappable `LLMClient` interface (extension point #5) —
  `GeminiClient` is the shipped implementation; another provider is one class away. Q&A has
  two paths sharing the same guard — a single-call self-correcting loop, and a **Gemini-native
  Google ADK agent** whose `run_sql` tool wraps the guard so the agent drives its own
  schema→query→answer loop safely.
- **API (FastAPI)**: `/metrics`, `/forecast`, `/summary`, `/ask`.
- **UI (Streamlit)**: metrics dashboard, prediction request, question box.
- **Ops**: Dockerfile(s) + docker-compose; GitHub Actions (ruff + pytest); ≥1 ADR;
  README run instructions; documented extension points.

---

## 6. Decision log (for methodology spreadsheet)

| # | Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|---|
| 1 | Architecture | Medallion (bronze/silver/gold) lakehouse | flat ETL | Clear separation, auditable, standard |
| 2 | Ingestion engine | PySpark local mode, 1 container | pandas; Spark cluster | ~3M rows justifies Spark; cluster is overkill for skeleton |
| 3 | Storage | Parquet (partitioned) | CSV; DB tables | Columnar, partitioned, open, Spark-native |
| 4 | Serving | DuckDB views over gold Delta (`delta_scan`) | Postgres; materialized DuckDB | Embedded, no server, zero-copy, analytical |
| 5 | Bad records | Quarantine table + reason | drop; let through | Auditable, testable, DQ story |
| 6 | Product dimension | SCD Type 2 | Type 1 | Captures deliberate list-price drift |
| 7 | Sources | 3 sales (2 CSV + 1 JSON) + 4 reference | single source | Mimics multi-POS + online heterogeneity |
| 8 | Data scale | ~3M sales rows, ~500 SKU, ~125 stores, 537 dates (2025-01-01→2026-06-21) | smaller | Enough seasonality + justifies Spark; light on 16 GB Mac |
| 9 | Package manager | uv | pip / poetry | Fast, reproducible lock |
| 10 | Orchestration | Apache Airflow (LocalExecutor) | cron; Prefect/Dagster; no orchestrator | Daily DAG maps to date partitions; backfill replays history; industry-standard |
| 11 | Silver/gold table format | **Delta Lake** | plain Parquet (full rebuild); Apache Iceberg | MERGE upserts (SCD-2, fact natural key) + `replaceWhere` = idempotent incremental gold at volume; tightest Spark fit; DuckDB `delta_scan`. Iceberg's multi-engine/catalog strengths unused on a single box |
| 12 | Gold load strategy | **Incremental MERGE** (read = bounded date window; see #18) | full rebuild every run | A daily file upserts only its rows (late arrivals land in the right `event_date` partition); never rescans history |
| 13 | Forecast model | **Per-series classical (`statsforecast` AutoARIMA/ETS), 32 series** | single global GBM regressor; hybrid | Native per-series trend + seasonality + intervals; uses promo/seasonal as known-future regressors; baseline-vs-model uplift demonstrable. GBM = simpler ops but no native trend; hybrid = more than a skeleton needs (Prophet is a drop-in via the swappable interface) |
| 14 | Forecast training window | **Expanding (full history)**, config knob for rolling | rolling/sliding window | Only ~1.5 yr (barely one yearly cycle); trimming the front erodes thin yearly seasonality; no concept-drift/compute reason to forget the past at this volume |
| 15 | Forecast retrain & serving | **Weekly retrain (data-gated) → artifact; on-demand inference** | fit-at-request; 6-month cadence; pure dataset-trigger | Retrain ~1–2 min (cheap, keeps anchor fresh); classical models decay if stale so frequent ≫ 6-month; inference is instant so on-demand serving is fine; weekly-cron + readiness sensor keeps cadence observable yet stops at the data frontier |
| 16 | LLM provider | **Google Gemini behind a swappable `LLMClient` seam** | hardcode the SDK with no seam; LangChain/LangGraph; LangChain SQL agent | Gemini = the available API key; the ~40-line `LLMClient` Protocol keeps the NL/SQL logic provider-pluggable (another provider is one class) with no framework dep; the read-only SQL **guard** stays first-class and auditable (a framework's SQL agent runs whatever SQL the model writes — you'd subclass to re-add the guard); "easy to inherit" is an explicit eval criterion |
| 17 | LLM agent (text-to-SQL) | **Google ADK agent**, `run_sql` tool wraps the guard | single LLM call only; native per-provider tool loop; LangGraph | ADK is Gemini-native (matches the chosen key); a real model-driven schema→query→answer loop that self-corrects on errors, while the guarded `run_sql` tool is the *only* data path so safety holds; single-call path kept alongside for the simpler/cheaper case |
| 18 | Gold fact read = **bounded date window** (`mode: window`, lookback 4 → event_date ∈ `[D-4, D-1]`) | CDF (version-based); pure per-date read; reprocess-all-touched-dates | Hard **point-in-time** isolation — a run for `D` provably never reads data **after** `D` (CDF is version-based, can't be date-bounded without breaking watermarks); the 4-day window still catches ≤3-day-late arrivals (a pure single-date read would miss them). Late > 3 days dropped = accepted tradeoff |
| 19 | Gold orchestration = **one ordered, per-date `gold_pipeline`** (daily + catchup + depends_on_past) | 6 per-table **dataset-triggered** DAGs; per-table DAGs + ExternalTaskSensors | Fully automatic with **no manual first trigger** and **guaranteed dim→fact ordering** (intra-DAG task edges from `depends_on` — fixes the SCD-2 as-of race the dataset design left open); cross-layer waits via cadence-floored `ExternalTaskSensor`. Cost: gold no longer one-DAG-per-table, but still 100% spec-driven |
| 20 | Reference-snapshot scheduling = **`CronTriggerTimetable` (fire-on-time)** for promotions + store (bronze+silver) | default interval cron; daily poll + ShortCircuit skip-days; `data_interval_end` template trick | A snapshot is point-in-time (effective AT its date, already sitting in raw); interval cron creates the run a full period **after** the period closes → current-period snapshot perpetually stale, `gold_pipeline` blocked, manual backfills every period. `CronTriggerTimetable` fires at the cron instant with `ds == snapshot_date` → ingests the day it lands, no backfill; `ds == snapshot_date` preserved so gold's cadence-floor is unchanged. **All ingestion DAGs (incl. `product_master`, weekly) use `CronTriggerTimetable`** (see #22) |
| 21 | Store master = **quarterly opened/closed deltas + closed indicator** (`opened_date`, `closed_date`/`is_active`) | flat all-stores-in-every-snapshot; Type-2 store history | A snapshot as-of D must not list a store opened after D (no future reference); the generator emits opened/closed deltas with dates and gates sales to the open/closed window. `is_active` closed-flag added (none closed yet) and wired bronze→silver→gold (`conform_store` defaults active when the column is absent; Type-1 dim). Existing data backfilled in-place as static `true` (no full regen) |
| 22 | Ingestion rebuild = **per-source cadence + idempotent replay + fail-and-stop** (ADR 0004) | one daily multi-source DAG; soft-fail/skip sensors; MERGE-everywhere | Each feed runs on its real cadence (sales daily, product weekly, promo monthly, store quarterly) via `CronTriggerTimetable` (`logical_date == file/snapshot date`); every layer rerun-safe (`replaceWhere`/MERGE-on-key + `row_hash` change-detection + single `trans_timestamp` audit col); ingestion DAGs are `depends_on_past`+`max_active_runs=1`+`catchup`+**no `soft_fail`** so a bad/missing day **halts** rather than silently skips (correctness over availability). See §0 |
| 23 | Serving reports **only dim-attributed sales** (exclude NULL category/region) (ADR 0005) | include the unattributable tail; filter in the view; fix the contract to accept null | The rebuilt gold has a small DQ tail of sales that didn't resolve to a dim (NULL category/region). Excluding it in the serving **consumers** (metrics + summary) matches the forecast universe (the 32 series), keeps category/region breakdowns summing to the headline, and keeps the typed API contract (`list[str]`) intact. Filtering in the view was rejected (the view stays a faithful gold mirror); a null in the contract was the actual 500/UI-crash bug being fixed |

> AI (Claude) proposed the overall medallion + lakehouse + DuckDB design; user
> directed: per-source-cadence incremental ingestion, promo flag via promotions calendar,
> product_family, scale to ~3M, SCD-2. Track per-decision AI-vs-chosen in the xlsx.

---

## 7. Roadmap / sequencing

> **Status:** ingestion runs the **§0 per-source-cadence design** over `2025-01-01 → 2026-06-21`; gold is
> materialized and the downstream stack reads it live. The steps below describe the **current** build.
> **Tests: `uv run pytest -q` = 76 passed, 0 failed** (whole suite updated to §0 — bronze/silver/gold/
> incremental + forecast/LLM/API).
- [x] **Step 0** — Plan + raw data generator (DONE)
- [ ] **Step 1** — `git init` + first commit (still NOT a git repo — no easy undo; do before further changes)
- [x] **Step 2** — Bronze ingestion, **metadata-driven** (parse + stamp → Parquet) + tests (DONE)
      YAML job specs `jobs/bronze/*.yaml` → named reader strategies `src/bronze/readers.py` →
      shared engine `src/bronze/engine.py`, run via `src/run_job.py`; audit watermark in DuckDB
      (`src/audit.py`); `src/spark_session.py`. `tests/test_bronze.py` (8 tests, driven from the
      real specs). Run (one per Airflow task): `uv run python -m src.run_job --job pos_legacy
      --date 2025-01-01` (reference jobs pass their snapshot date to `--date`; `seasonal_calendar`
      takes no date). Output: `data/bronze/<source>/{date|snapshot_date}=.../`. Idempotent overwrite.
- [x] **Step 3** — Silver, **metadata-driven** (clean/conform/dedup/**structural** quarantine; referential
      gaps + is_promo resolved downstream at gold, not here) — DONE
      (incremental backfill complete on Delta; all silver tables materialized). YAML specs `jobs/silver/*.yaml` → one-file-per
      transform in `src/silver/` (+ `unify_transactions` in `src/utils/`) → shared engine
      `src/layer_job.py`, run via `src.run_job --layer silver`. Outputs `data/silver/`
      (`transactions_clean` by `event_date`, `quarantine` by `file_date`, `product_clean` by `category`,
      `store_clean`/`promotions_clean` by `region`, `seasonal_clean` whole-table). Reference tables
      incremental (`mode: snapshot` + `write: merge`); `transactions_clean` merge on `transaction_id`.
      `tests/test_silver.py` (full raw→bronze→silver chain; green). Spec-driven silver
      Airflow DAGs done (`airflow/dags/silver_dags.py`, data-readiness sensors → bronze).
- [x] **Step 4** — Gold, **metadata-driven** (SCD-2 dims + facts + daily aggregate) — DONE
      (all gold tables built/materialized under `data/gold`). Specs `jobs/gold/*.yaml` → one-file-per
      transform in `src/gold/` → **shared engine `src/layer_job.py`** (silver+gold both use it). SCD-2
      `dim_product` (incremental from `product_clean` change-points; `fact_sales` joins it as-of event_date),
      Type-1 `dim_store`/`dim_promotion`, calendar `dim_date`, `fact_sales` (partitioned by `event_date`),
      `fact_sales_daily`. Dims read
      `snapshot`/`window` + `merge`; facts read `window` (lookback 4) + `merge`. Output `data/gold/`.
      Run: `src.run_job --layer gold --job <name>`. Consolidated `gold_pipeline` DAG (`airflow/dags/gold_dags.py`,
      dims → fact_sales → fact_sales_daily). `tests/test_gold.py`.
- [x] **Step 4.5** — Delta Lake + **idempotent incremental gold** (DONE). Silver+gold = Delta (bronze stays
      Parquet); `src/delta_io.py` writer strategies + `write: merge|replace_where`; engine `src/layer_job.py`
      reads a **bounded date window** (`mode: window`) so every run is rerun-safe and point-in-time isolated.
      `fact_sales` MERGE on `transaction_id`, SCD-2 `dim_product` MERGE on `product_sk`, `fact_sales_daily`
      MERGE on `[event_date, category, region]`. pyspark pinned 4.1.1 (delta-spark 4.3.0 cap).
      Tests: `tests/test_incremental.py` + the bronze/silver/gold suites.
- [~] **Step 5** — DuckDB serving views (over gold Delta via `delta_scan`) — CODE DONE.
      `src/serving/views.py` builds one `gold.<table>` view per gold Delta table into a persisted
      `data/warehouse/serving.duckdb` (schema **`gold`**; `delta_scan` = zero-copy, always fresh).
      Build: `uv run python -m src.serving.views`. Browse: `uv run python scripts/duckdb_ui.py`
      (DuckDB UI at http://localhost:4213). User runs these.
- [~] **Step 6** — Airflow on LocalExecutor **up and running** (`airflow/`: trimmed compose + Dockerfile,
      metadata-driven `bronze_dags.py` [one DAG per source, `CronTriggerTimetable`, file-arrival sensors] **and
      `silver_dags.py` [one DAG per table, data-readiness sensors → bronze] and a consolidated
      `gold_pipeline` (`gold_dags.py`, dims → facts, cadence-floored cross-layer sensors)**, all on the
      single-slot `cpg_spark` pool, all fail-and-stop (§0.6). Stack up via `docker compose up airflow-init`
      then `up -d`; UI on http://localhost:8080 (airflow/airflow).
- [x] **Step 7** — Forecast model (design locked) — DONE; **models trained via Airflow** (Jun 8 +
      Jun 15 2026, as-of the prior Sunday; single overwritten artifact in `models/forecast/`). Engine = **statsforecast**
      (lightweight classical: AutoARIMA/AutoETS/SeasonalNaive — no Prophet). `src/forecast/`:
      `config.py` (all knobs), `data.py` (history panel + known-future exog via DuckDB `delta_scan`;
      `load_history(as_of=…)` caps training at the run date → no future leakage), `model.py`
      (swappable `train`/`predict`/`evaluate`, log1p, seasonal-naïve baseline alongside, WAPE/MAPE/
      RMSE; `_fit_exog` drops constant cols + one season dummy so AutoARIMA xreg stays full-rank),
      `persistence.py` (**single overwritten artifact** in `models/forecast/`, no `run_date=…/` dirs;
      `run_date` in `meta.joblib`), `run.py` CLI (`retrain`/`backtest`/`predict`; retrain **fails on
      no-data** if gold didn't reach the as-of date). **32 series** (8 cat × 4 region), `net_revenue`
      target, known-future regressors (promo `discount_pct` + calendar/season one-hots; null-key rows
      excluded), **expanding** window (config knob). Tests `tests/test_forecast.py`.
      Weekly retrain DAG `airflow/dags/forecast_dags.py` (Monday `CronTriggerTimetable`,
      `start_date 2026-06-08` + catchup, **no end_date** → runs every Monday onward, no full backfill;
      `ExternalTaskSensor` on that Monday's `gold_pipeline` run, off the cpg_spark pool; trains as-of
      the prior Sunday via `--run-date {{ macros.ds_add(ds, -1) }}` = event_date `<= D-1`, point-in-time).
      Airflow image carries statsforecast/joblib + DuckDB delta extension; `models/` mounted.
      Optional: point `--source-view gold.fact_sales_daily` once Step 5 views are built.
- [x] **Step 8** — LLM, **Google Gemini** (`src/llm/`): NL trend summary + guarded
      text-to-SQL Q&A. One swappable `LLMClient` seam (extension point #5) — `GeminiClient`
      (`google-genai`) is the shipped implementation, built lazily (no key needed to
      import/test). `schema.py` builds a **guarded** schema prompt by introspecting the
      `gold.*` serving views; `text_to_sql.py` validates (read-only single SELECT), LIMIT-caps,
      and runs on a **read-only** DuckDB connection, with a Python **self-correction** loop.
      `summary.py` computes aggregates in SQL and has the model *narrate* them (no invented
      numbers). `adk_agent.py` = a **Gemini-native Google ADK agent** (`google-adk`) whose
      `run_sql` tool wraps `safe_run_sql` (same guard) so it self-drives schema→query→answer
      safely. CLI `src/llm/run.py` (`ask` / `agent` / `summarize` / `schema`). Tests
      `tests/test_llm.py` (21, hermetic — stub client + temp DuckDB, **no key/network**; guard,
      schema grounding, self-correction, agent tool guard all covered). **Verified green.**
      Default model `gemini-3.1-flash-lite` (override with `--model`); run a live demo after
      `uv sync` + `export GOOGLE_API_KEY=...`.
- [x] **Step 9** — FastAPI (`src/api/`) — DONE. Thin HTTP adapters over the already-tested
      modules (no business logic in the API). Routes: `GET /health` (liveness + wiring),
      `GET /dimensions` (categories/regions/date-range for UI filters), `GET /metrics`
      (totals + by-category/region + daily timeseries over a filtered window of
      `gold.fact_sales_daily`), `GET /forecast` (latest persisted Step 7 artifact projection,
      filter by category/region/horizon), `GET /forecast/metrics` (backtest WAPE/MAPE/RMSE vs.
      seasonal-naive), `GET /summary` + `POST /ask` (Step 8 LLM; **503 when no Google key** so
      the metrics/forecast half stays usable). `settings.py` reuses `LLMConfig`/`ForecastConfig`
      (same serving DB + model artifacts as the CLI). `ForecastService` caches the latest run's
      predictions (reads persisted `predictions.parquet`, falls back to on-demand projection).
      Pydantic response models = typed OpenAPI contract at `/docs`. Run:
      `uv run uvicorn src.api.main:app --reload`. Tests `tests/test_api.py` (12, hermetic —
      temp serving DB + temp artifact, stubbed LLM; **verified green**).
- [x] **Step 10** — Streamlit UI (`src/ui/app.py`) — DONE. Pure API client (no business logic):
      sidebar backend URL + category/region/lookback filters from `/dimensions`; four tabs —
      **Metrics** (KPIs, daily-revenue line, by-category/region bars), **Forecast** (projection
      line + interval band + backtest table), **Trend Summary** (LLM narrative + aggregates),
      **Ask** (NL Q&A, single or ADK-agent mode, shows SQL + rows). Degrades gracefully when the
      API is down or LLM is off. Run: `uv run streamlit run src/ui/app.py` (API must be up;
      `CPG_API_URL` overrides the backend). Boots clean against the live API (verified).
- [x] **Step 11** — Docker + docker-compose (full stack). Root `docker-compose.yaml` (project
      `cpg`, profiles `airflow`/`app`; postgres metadata = external volume `airflow_postgres-db-volume`),
      airflow image `airflow/Dockerfile` + app image `docker/app.Dockerfile` (uv, serves api+ui).
      Full stack verified up. Serving DB views made portable (relative paths). E2E incremental
      test staged for the demo (sales 06-11..21 + product_master 06-15 SCD-2 snapshot; 06-22 held
      for the live recording) — see memory.
- [ ] **Step 12** — GitHub Actions CI + ADR(s) + README + extension docs
- [~] **Step 13** — Video demo (5–10 min) + methodology spreadsheet (.xlsx) + architecture diagram.
      **Methodology spreadsheet DONE:** `docs/methodology.xlsx` via `scripts/make_methodology_xlsx.py`
      (3 sheets per brief — Time Log / Tool Usage Summary / Decision Log; ~90% AI-generated, ~10% modified;
      decision log marks AI-led vs user-directed calls). **Architecture diagram DONE:** `docs/architecture.png`
      via `scripts/make_architecture_diagram.py` (diagrams-as-code in matplotlib with auto-fit labels — exact
      text, regenerable). Both run ephemerally: `uv run --with openpyxl python scripts/make_methodology_xlsx.py`
      and `uv run --with matplotlib python scripts/make_architecture_diagram.py` (deps kept out of `pyproject.toml`).
      Remaining: record the video demo.

---

## 8. Deliverables checklist

- [ ] Git repo: working code, tests, setup/run instructions, container, CI, meaningful history
- [ ] Video demo (5–10 min): architecture, live demo, AI tool usage, what's next
- [x] Methodology spreadsheet (.xlsx): Time Log, Tool Usage Summary, Decision Log — `docs/methodology.xlsx`
- [x] Architecture diagram (for the demo / README): `docs/architecture.png` (diagrams-as-code, regenerable)

---

## 9. Extension points (to document)

- New source: drop a `jobs/bronze/<name>.yaml` spec (+ a reader strategy only if its shape is
  new); the DAG generator picks it up automatically. Silver unifies it.
- New DQ rule: add a validation + reason code in Silver.
- New dimension/fact: extend Gold star schema.
- Swap forecast model behind a stable interface.
- Swap LLM provider behind the LLM client interface.

---

## 10. How to run (current)

```bash
uv sync                                                   # install deps
uv run python -m data_generation.generate_raw_data --clean  # generate raw data
uv run python -m data_generation.generate_raw_data --sample-days 30 --clean  # quick slice

# Bronze ingestion (one job at a time; Airflow runs these as tasks):
uv run python -m src.run_job --job pos_legacy --date 2025-01-01
uv run python -m src.run_job --job seasonal_calendar          # static, no --date

# Silver (reference jobs are incremental per-snapshot → pass each snapshot date, run before transactions):
uv run python -m src.run_job --layer silver --job product_clean --date 2025-01-01   # also store_clean / promotions_clean (per snapshot); seasonal_clean static (no --date)
uv run python -m src.run_job --layer silver --job transactions --date 2025-01-01

# Gold (idempotent incremental Delta MERGE; dims before facts, fact_sales before fact_sales_daily):
uv run python -m src.run_job --layer gold --job dim_product           # also dim_store / dim_promotion / dim_date
uv run python -m src.run_job --layer gold --job fact_sales            # MERGE on transaction_id; rerun-safe
uv run python -m src.run_job --layer gold --job fact_sales_daily
uv run pytest -q                                              # bronze + silver + gold + incremental + forecast + llm + api

# API (Step 9) — serves metrics / forecast / summary / ask over the serving DB + forecast artifact:
uv run uvicorn src.api.main:app --reload                      # http://localhost:8000/docs (OpenAPI)
#   curl localhost:8000/metrics?lookback_days=30 | curl localhost:8000/forecast?category=Bakery&region=East
#   /summary and /ask need GOOGLE_API_KEY (else 503); metrics + forecast work without a key.

# UI (Step 10) — Streamlit dashboard, pure HTTP client of the API (API must be up):
uv run streamlit run src/ui/app.py                            # http://localhost:8501 (CPG_API_URL overrides backend)

# Airflow (LocalExecutor) — from airflow/:
#   docker compose build && docker compose up airflow-init && docker compose up -d
#   UI http://localhost:8080 (airflow/airflow); DAGs:
#     bronze_<source> (bronze_pos_legacy / bronze_pos_modern / bronze_online /
#       bronze_product_master / bronze_promotions / bronze_store_reference / bronze_seasonal_calendar)
#     silver_<table>  (silver_product_clean / silver_store_clean / silver_promotions_clean /
#       silver_seasonal_clean / silver_transactions)
#     gold_<table>    (gold_dim_product / gold_dim_store / gold_dim_promotion / gold_dim_date /
#       gold_fact_sales / gold_fact_sales_daily — Dataset-triggered)  + cpg_smoke
```
