"""Metadata-driven silver DAGs — generated from the YAML job specs.

Like ``bronze_dags.py`` this file contains no per-table logic: it reads every spec
under ``jobs/silver/`` and builds the task graph from the metadata.

* **One DAG per silver job**, named ``silver_<name>`` (``silver_transactions``,
  ``silver_product_clean``, …), carrying the spec's own ``schedule`` (cadence as a tag).
* **Silver depends on bronze via data-readiness sensors.** Each job's ``inputs`` become
  ``wait_for_<table>`` PythonSensors, then the pooled ``transform_<name>`` task:
    - ``mode: date`` input (the daily bronze sales partitions) → wait for that day's
      ``data/<layer>/<table>/date={{ ds }}/_SUCCESS``.
    - ``mode: full`` input (bronze/silver reference tables) → wait for any ``_SUCCESS``
      under ``data/<layer>/<table>/`` (the table has been built at least once).
  We use data-readiness rather than ExternalTaskSensor because the dependencies cross
  cadences (daily ``transactions`` consumes the weekly/monthly/quarterly silver
  reference tables); a file/dir check is cadence-agnostic and needs no execution-date
  mapping between differently-scheduled DAGs.
* ``transform_<name>`` runs ``python -m src.run_job --layer silver --job <name>`` and
  joins the **same global ``cpg_spark`` pool** as the bronze ingests, so only one Spark
  driver is ever alive across bronze *and* silver. Sensors stay OUT of the pool
  (``mode=reschedule``) — they hold no slot, which is also what prevents a deadlock
  (a transform waiting on a reference table can't starve the slot the reference
  transform needs).

Adding a silver table later = drop a YAML in ``jobs/silver/``. No edits here.
"""

from __future__ import annotations

from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.sensors.python import PythonSensor
from airflow.timetables.trigger import CronTriggerTimetable

from _assets import table_dataset
from src.job_spec import all_specs

# Backfill replays from the start of the data window; catchup makes backfill and
# incremental the same mechanism (one run per logical date).
START_DATE = pendulum.datetime(2025, 1, 1, tz="UTC")
DATA = Path("/opt/airflow/data")  # ../data mounted here; holds bronze/ and silver/

# Same global Spark cap as the bronze DAGs: every transform spins its own local-mode
# driver, so they share this 1-slot pool with the bronze ingests (created in
# airflow/docker-compose.yaml's airflow-init step). Sensors are NOT pooled.
SPARK_POOL = "cpg_spark"

# Data-readiness sensor cadence. Reference (mode: full) inputs get a longer window
# because during a cold backfill they may be queued behind many pooled Spark jobs.
POKE_SECONDS = 2 * 60
DATE_WINDOW_SECONDS = 120 * 60
FULL_WINDOW_SECONDS = 360 * 60

_CADENCE_LABELS = {
    "0 0 * * *": "daily",
    "0 0 * * 1": "weekly",
    "0 0 1 * *": "monthly",
    "0 0 1 1,4,7,10 *": "quarterly",
}


def _cadence(schedule: str | None) -> str:
    if schedule is None:
        return "static"
    return _CADENCE_LABELS.get(
        schedule, schedule.replace(" ", "_").replace("*", "x").replace(",", "-")
    )


def _make_input_check(layer: str, table: str, mode: str):
    """Sensor predicate: is this declared input ready on disk for the logical date?

    Bronze is Parquet (a partition is done when its ``_SUCCESS`` marker exists); silver/
    gold are Delta tables (ready once their ``_delta_log`` directory exists).
    """

    def _ready(ds=None, **_) -> bool:
        base = DATA / layer / table
        if layer == "bronze":
            if mode == "date":  # daily sales partition
                ok = (base / f"date={ds}" / "_SUCCESS").exists()
            elif mode == "snapshot":  # weekly/monthly/quarterly reference snapshot
                ok = (base / f"snapshot_date={ds}" / "_SUCCESS").exists()
            else:  # full
                ok = base.exists() and any(base.rglob("_SUCCESS"))
        else:  # silver/gold Delta table
            ok = (base / "_delta_log").exists()
        print(
            f"[silver-sensor] {layer}/{table} ({mode}) ds={ds} -> {'ready' if ok else 'waiting'}"
        )
        return ok

    return _ready


def _schedule_for(spec: dict, schedule: str | None):
    """The DAG ``schedule`` object. Per PLAN.md §0.2 EVERY scheduled ingestion DAG uses a
    CronTriggerTimetable so the run fires AT the cron instant with ``logical_date == the
    file/snapshot date`` (ds == file_date for daily transactions, ds == snapshot_date for
    the reference jobs gold floors to). Static job (schedule None) stays manual."""
    if schedule:
        return CronTriggerTimetable(schedule, timezone="UTC")
    return None


def _build_dag(spec: dict) -> DAG:
    name = spec["name"]
    schedule = spec.get("schedule")
    inputs = spec.get("inputs", [])
    # date-driven if it writes a per-date partition OR reads a per-date/-snapshot bronze
    # partition (transactions = mode:date; reference jobs = mode:snapshot).
    date_driven = spec.get("date_partition") is not None or any(
        i.get("mode") in ("date", "snapshot") for i in inputs
    )
    with DAG(
        dag_id=f"silver_{name}",
        schedule=_schedule_for(spec, schedule),
        start_date=START_DATE,
        catchup=schedule is not None,  # static / manual jobs don't backfill
        max_active_runs=1,  # single box + single-writer audit DB: don't stack runs
        # FAIL-AND-STOP (PLAN.md §0.2): depends_on_past pins dates in strict order; a
        # failed date (or a sensor that times out — no soft_fail) blocks every later date.
        default_args={
            "retries": 1,
            "retry_delay": pendulum.duration(minutes=2),
            "depends_on_past": True,
        },
        tags=["cpg", "silver", _cadence(schedule)],
    ) as dag:
        date_arg = " --date {{ ds }}" if date_driven else ""
        transform = BashOperator(
            task_id=f"transform_{name}",
            bash_command=f"python -m src.run_job --layer silver --job {name}{date_arg}",
            pool=SPARK_POOL,  # global serialization of the heavy Spark drivers
            # emit a dataset per output so the gold DAGs can trigger on silver refreshes
            outlets=[
                table_dataset("silver", out["table"]) for out in spec.get("outputs", [])
            ],
        )

        for inp in inputs:
            if inp.get("optional"):
                continue  # a job's own prior output (incremental SCD) — absent on run 1, not gated
            mode = inp.get("mode", "full")
            wait = PythonSensor(
                task_id=f"wait_for_{inp['table']}",
                python_callable=_make_input_check(inp["layer"], inp["table"], mode),
                poke_interval=POKE_SECONDS,
                timeout=DATE_WINDOW_SECONDS
                if mode in ("date", "snapshot")
                else FULL_WINDOW_SECONDS,
                mode="reschedule",  # free the worker slot between checks
            )
            wait >> transform
    return dag


# One DAG per silver job, emitted into module globals so Airflow's DagBag finds them.
for _spec in all_specs("silver"):
    _dag = _build_dag(_spec)
    globals()[_dag.dag_id] = _dag
