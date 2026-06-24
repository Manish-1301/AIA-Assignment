"""Forecast retrain DAG (Step 7) — weekly (Mondays), gated on that day's gold run.

One DAG, ``forecast_retrain``. Unlike the layer DAGs this is **not** a Spark job:
retraining the 32 (category x region) series is plain pandas/statsforecast (~1-2 min),
so it stays OFF the ``cpg_spark`` pool. Cadence is weekly (Mondays) — classical models
are anchored to their last training date, so the risk is *staleness*, not compute.

**Aligned to the rebuilt gold layer.** Gold is now date-driven with
``logical_date == business date`` (``CronTriggerTimetable``): the ``gold_pipeline`` run for
date D ingests sales file D = **event_date D-1**, so after Monday D's gold run
``fact_sales_daily`` holds event_date data **through the prior Sunday (D-1)**. This DAG
therefore:

* Uses ``CronTriggerTimetable("0 0 * * 1")`` so its own ``logical_date`` is the Monday at
  00:00 — the *same* logical date as that Monday's ``gold_pipeline`` run.
* Waits on that Monday's ``gold_pipeline`` run via an ``ExternalTaskSensor`` ("model only
  after that day's gold layer is ingested"), the same downstream-waits-on-upstream pattern
  gold itself uses for silver. Reschedule mode → holds no worker slot.
* Trains **as-of the prior Sunday**: ``--run-date {{ macros.ds_add(ds, -1) }}`` caps history
  at ``event_date <= D-1`` (all that was available on the Monday) and anchors the forecast
  origin there, so predictions start the Monday. Point-in-time / replay-safe — re-running a
  past Monday still trains only on what was known then.

**No full-history backfill.** ``start_date = 2026-06-08`` + ``catchup=True`` anchor the first
weekly run at Jun 8 (not the start of the dataset), then it runs every Monday going forward.
The gold-readiness sensor + the fail-on-no-data guard naturally stop any Monday whose gold data
hasn't landed yet, so no fixed end is needed.

**Fail-and-stop.** ``depends_on_past=True`` + ``max_active_runs=1``: if a week's run fails (or its
gold-wait times out), the next week does not run until the failure is fixed and cleared.

**Single artifact, overwritten.** Each retrain overwrites the one artifact in ``models/forecast/``
(see ``persistence.save_artifact``) — no per-run versioned directories accumulate.
"""

from __future__ import annotations

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.sensors.external_task import ExternalTaskSensor
from airflow.timetables.trigger import CronTriggerTimetable

SCHEDULE = (
    "0 0 * * 1"  # weekly, Monday 00:00 — logical_date == the Monday (matches gold)
)
# Anchor the first weekly run at Jun 8 (no full-history backfill); runs every Monday onward.
START_DATE = pendulum.datetime(2026, 6, 8, tz="UTC")
POKE_SECONDS = 2 * 60
WINDOW_SECONDS = (
    360 * 60
)  # generous: the Monday gold run may still be working through the week


with DAG(
    dag_id="forecast_retrain",
    # CronTriggerTimetable so logical_date == the Monday (no interval lag) and lines up with
    # the same-day gold_pipeline run the sensor below waits on.
    schedule=CronTriggerTimetable(SCHEDULE, timezone="UTC"),
    start_date=START_DATE,
    catchup=True,
    max_active_runs=1,
    default_args={
        # A failed/incomplete week blocks the next: Jun 15 won't run until Jun 8 succeeded.
        "depends_on_past": True,
        "retries": 1,
        "retry_delay": pendulum.duration(minutes=2),
    },
    tags=["cpg", "forecast", "weekly"],
) as dag:
    # Model only after that Monday's gold layer is ingested. Both DAGs are CronTriggerTimetable,
    # so the Monday logical dates coincide exactly → wait on gold_pipeline's same-date run
    # (whole DagRun success = dims + fact_sales + fact_sales_daily all done).
    wait_for_gold = ExternalTaskSensor(
        task_id="wait_for_gold_pipeline",
        external_dag_id="gold_pipeline",
        external_task_id=None,  # whole-DagRun success, not a single task
        allowed_states=["success"],
        poke_interval=POKE_SECONDS,
        timeout=WINDOW_SECONDS,
        mode="reschedule",  # hold no worker slot between checks
        check_existence=True,
    )
    # Train as-of the prior Sunday (D-1): that is exactly the event_date data the Monday gold
    # run has landed, so each weekly run only sees what was known by then (no future leakage),
    # and the forecast origin anchors there so predictions begin the Monday.
    retrain = BashOperator(
        task_id="retrain_forecast",
        bash_command="python -m src.forecast.run retrain --run-date {{ macros.ds_add(ds, -1) }}",
    )
    wait_for_gold >> retrain
