"""Metadata-driven gold pipeline — ONE ordered, per-date DAG built from the specs.

Replaces the earlier one-DAG-per-table, dataset-triggered design (which needed a manual
first trigger and gave no dim-before-fact ordering guarantee). The requirements that
drove the rewrite:

* **Fully automatic, no manual intervention.** Daily cron + ``catchup`` + a per-DAG
  ``depends_on_past`` replays every missed day in order. Drop N days of files → get N
  ordered gold runs, all the way to the modelling inputs, untouched by hand.
* **Strict ordering.** dims must materialize before ``fact_sales`` (the SCD-2 as-of
  join), and ``fact_sales`` before ``fact_sales_daily``. Here those are *intra-DAG* edges
  wired from each spec's ``depends_on`` — guaranteed within a run, no cross-DAG race.
* **Point-in-time / no future data.** Gold is date-driven (``--date {{ ds }}``) and the
  fact specs read a bounded ``event_date`` window ``[ds-4, ds]`` (``mode: window``): a run
  for date ``ds`` never reads silver/gold data *after* ``ds``, yet still re-folds the last
  few days so a <=3-day-late arrival lands in its correct partition. The dims are Option-B
  incremental (``dim_product`` SCD-2 / Type-1) and read only ds's silver change-points.

Cross-layer readiness: a gold task that reads a SILVER table waits for that silver job's
run **as of the same logical date**, flooring to the *producer's own cadence* via croniter
— so daily ``transactions`` is awaited same-day, while a weekly ``product_clean`` snapshot
is awaited at its Monday. That is what guarantees a price-change snapshot is conformed in
silver *before* the dims/facts that consume it run. A static (no-schedule) producer like
``seasonal_clean`` has no per-date run to wait on, so it falls back to a disk-existence
check. Sensors are ``reschedule`` and stay OUT of the ``cpg_spark`` pool.

Adding a gold table later = drop a YAML in ``jobs/gold/`` (with its ``depends_on``). No
edits here.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.sensors.external_task import ExternalTaskSensor
from airflow.sensors.python import PythonSensor
from airflow.timetables.trigger import CronTriggerTimetable
from croniter import croniter

from _assets import table_dataset
from src.job_spec import all_specs

START_DATE = pendulum.datetime(2025, 1, 1, tz="UTC")
SCHEDULE = "0 0 * * *"  # daily; catchup + depends_on_past replays missed days in order
DATA = Path("/opt/airflow/data")
SPARK_POOL = "cpg_spark"  # same global 1-slot pool as bronze/silver; sensors stay out
POKE_SECONDS = 2 * 60
WINDOW_SECONDS = 360 * 60  # generous: a cold start may queue behind pooled Spark jobs


def _silver_producers() -> dict[str, tuple[str, str | None]]:
    """Map each silver OUTPUT table -> (producing silver job, its cron schedule).

    Lets a gold task that consumes a silver table find the right upstream DAG/task and
    cadence to wait on. Built from the silver specs, so it can't drift from them.
    """
    producers: dict[str, tuple[str, str | None]] = {}
    for spec in all_specs("silver"):
        for out in spec.get("outputs", []):
            producers[out["table"]] = (spec["name"], spec.get("schedule"))
    return producers


def _floor_to_cadence(cron: str | None):
    """execution_date_fn: the producer's last scheduled logical date <= this run's ds.

    A daily producer floors a daily gold ds to itself; a weekly one floors to its Monday;
    monthly/quarterly to their 1st. So gold always waits on the most recent upstream run
    that should exist by ``ds`` — never a future one (which would deadlock).
    """

    def _fn(logical_dt):
        # +1s so an exact cron boundary (e.g. Monday 00:00) floors to itself, not the
        # previous occurrence.
        return croniter(cron, logical_dt + timedelta(seconds=1)).get_prev(datetime)

    return _fn


def _exists_check(layer: str, table: str):
    """Sensor predicate for a static producer: is the Delta table on disk yet?"""

    def _ready(**_) -> bool:
        ok = (DATA / layer / table / "_delta_log").exists()
        print(f"[gold-sensor] {layer}/{table} -> {'ready' if ok else 'waiting'}")
        return ok

    return _ready


def _silver_wait(table: str, producer: str, cron: str | None):
    """Build the readiness sensor for one silver input table.

    Scheduled producer → ExternalTaskSensor on its run as-of the floored logical date.
    Static (no cron) producer → a one-off disk-existence check.
    """
    if cron is None:
        return PythonSensor(
            task_id=f"wait_silver_{table}",
            python_callable=_exists_check("silver", table),
            poke_interval=POKE_SECONDS,
            timeout=WINDOW_SECONDS,
            mode="reschedule",
        )
    return ExternalTaskSensor(
        task_id=f"wait_silver_{table}",
        external_dag_id=f"silver_{producer}",
        external_task_id=f"transform_{producer}",
        execution_date_fn=_floor_to_cadence(cron),
        allowed_states=["success"],
        poke_interval=POKE_SECONDS,
        timeout=WINDOW_SECONDS,
        mode="reschedule",
        check_existence=True,
    )


def _build_pipeline() -> DAG:
    producers = _silver_producers()
    specs = {s["name"]: s for s in all_specs("gold")}

    with DAG(
        dag_id="gold_pipeline",
        # CronTriggerTimetable so logical_date == the business date (§0.2), no interval lag.
        schedule=CronTriggerTimetable(SCHEDULE, timezone="UTC"),
        start_date=START_DATE,
        catchup=True,  # replay missed days; depends_on_past keeps them in order
        max_active_runs=1,
        default_args={
            "depends_on_past": True,  # date D fully done before D+1 starts
            "retries": 1,
            "retry_delay": pendulum.duration(minutes=2),
        },
        tags=["cpg", "gold"],
    ) as dag:
        # One transform task per gold spec. Gold is date-driven now (facts read a window;
        # dims ignore the date but accept it harmlessly), so every task gets --date.
        tasks = {
            name: BashOperator(
                task_id=f"transform_{name}",
                bash_command=f"python -m src.run_job --layer gold --job {name} --date {{{{ ds }}}}",
                pool=SPARK_POOL,
                outlets=[table_dataset("gold", o["table"]) for o in spec["outputs"]],
            )
            for name, spec in specs.items()
        }

        # One readiness sensor per distinct silver input table, shared by its consumers.
        silver_waits: dict[str, object] = {}
        for name, spec in specs.items():
            task = tasks[name]
            # intra-gold ordering (dims -> fact_sales -> fact_sales_daily)
            for dep in spec.get("depends_on", []):
                if dep in tasks:
                    tasks[dep] >> task
            # cross-layer ordering: wait for each silver input's upstream run
            for inp in spec.get("inputs", []):
                if inp["layer"] != "silver":
                    continue
                table = inp["table"]
                if table not in silver_waits:
                    producer, cron = producers.get(table, (None, None))
                    if producer is None:
                        continue
                    silver_waits[table] = _silver_wait(table, producer, cron)
                silver_waits[table] >> task
    return dag


gold_pipeline = _build_pipeline()
globals()[gold_pipeline.dag_id] = gold_pipeline
