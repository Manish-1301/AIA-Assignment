"""Metadata-driven bronze DAGs — generated from the YAML job specs.

This file contains no per-source logic. It reads every spec under ``jobs/bronze/``
and builds the task graph from the metadata:

* **One DAG per source**, named ``bronze_<source>`` (e.g. ``bronze_pos_legacy``,
  ``bronze_online``, ``bronze_product_master``). The DAG carries the source's own
  ``schedule``; the cadence (daily/weekly/…) is attached as a **tag** so you can
  still filter by it in the UI without it driving the name.
* Each job becomes a 2-task chain: a **file-arrival sensor** (poll every
  ``poke_interval_minutes`` for up to ``window_minutes`` to tolerate late files)
  **→ the ingest task** (``python -m src.run_job --job <name> --date {{ ds }}``).
* Scheduling is **CronTriggerTimetable** for every cadence (logical_date == file/
  snapshot date) and the DAGs are **fail-and-stop** (``depends_on_past``, no
  ``soft_fail``): a missing file or failed task halts that date and all later ones
  (PLAN.md §0.2/§0.6). The generator always emits a file per scheduled date.

Adding a source later = drop a YAML in ``jobs/bronze/`` (and a reader if its shape
is new). No edits here. Sensor and ingest derive their paths from the *same* spec,
so the task graph and the processing can't drift apart.
"""

from __future__ import annotations

from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.sensors.python import PythonSensor
from airflow.timetables.trigger import CronTriggerTimetable

from src.job_spec import all_specs

# Backfill replays from the start of the data window; catchup makes backfill and
# incremental the same mechanism (one run per logical date).
START_DATE = pendulum.datetime(2025, 1, 1, tz="UTC")
DATA_RAW = Path("/opt/airflow/data/raw")

# Every ingest spins up its own ~4 GB local-mode Spark driver. `max_active_runs`
# only bounds a DAG against itself; nothing stops the 7 per-source DAGs from
# backfilling at once and OOM-ing this one box. This pool is the GLOBAL cap: all
# ingest tasks across all DAGs share its slots, so only SPARK_POOL_SLOTS driver(s)
# are ever alive at a time. Sized to 1 to honour the "PySpark local, 1 container"
# decision — raise it (and lower spark.driver.memory to match) only if RAM allows.
# The pool is created in airflow/docker-compose.yaml's airflow-init step.
# Sensors stay OUT of the pool: mode=reschedule makes them cheap, so file-arrival
# waits still run in parallel — only the heavy Spark jobs serialize.
SPARK_POOL = "cpg_spark"

# Human-readable cadence names — used only as a tag now, not the dag-id.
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


def _schedule_for(spec: dict, schedule: str | None):
    """The DAG ``schedule`` object. Per PLAN.md §0.2 EVERY scheduled ingestion DAG uses a
    CronTriggerTimetable so the run fires AT the cron instant with ``logical_date == the
    file/snapshot date`` (no interval lag): sales for file_date D, a weekly snapshot on its
    Monday, monthly on the 1st, quarterly on the quarter start. Static source (schedule
    None) stays manual."""
    if schedule:
        return CronTriggerTimetable(schedule, timezone="UTC")
    return None


def _make_file_check(raw_subdir: str, filename: str, partition: str):
    """Sensor predicate: does this job's landing file exist for the logical date?"""

    def _exists(ds=None, ds_nodash=None, **_) -> bool:
        if partition:
            fname = filename.format(ymd=ds_nodash, date=ds)
            path = DATA_RAW / raw_subdir / f"{partition}={ds}" / fname
        else:
            path = DATA_RAW / raw_subdir / filename
        found = path.exists()
        print(f"[sensor] {path} -> {'found' if found else 'waiting'}")
        return found

    return _exists


def _build_dag(spec: dict) -> DAG:
    name = spec["name"]
    schedule = spec.get("schedule")
    with DAG(
        dag_id=f"bronze_{name}",
        schedule=_schedule_for(spec, schedule),
        start_date=START_DATE,
        catchup=schedule is not None,  # static source is manual-trigger only
        max_active_runs=1,  # single box + single-writer audit DB: don't stack runs
        # FAIL-AND-STOP (PLAN.md §0.2): depends_on_past pins dates in strict order so a
        # failed date blocks every later date until a human fixes + clears it.
        default_args={
            "retries": 1,
            "retry_delay": pendulum.duration(minutes=2),
            "depends_on_past": True,
        },
        tags=["cpg", "bronze", _cadence(schedule)],
    ) as dag:
        partition = "" if spec.get("partition") in (None, "none") else spec["partition"]
        date_arg = " --date {{ ds }}" if partition else ""
        ingest = BashOperator(
            task_id=f"ingest_{name}",
            bash_command=f"python -m src.run_job --job {name}{date_arg}",
            pool=SPARK_POOL,  # global serialization of the heavy Spark drivers
        )

        arrival = spec.get("arrival")
        if arrival:  # wait for the file, then ingest
            wait = PythonSensor(
                task_id=f"wait_for_{name}",
                python_callable=_make_file_check(
                    spec["raw_subdir"], spec["filename"], partition
                ),
                poke_interval=arrival["poke_interval_minutes"] * 60,
                timeout=arrival["window_minutes"] * 60,
                mode=arrival.get("mode", "reschedule"),
                # FAIL-AND-STOP (PLAN.md §0.2): NO soft_fail — a missing file FAILS the run
                # (the generator always emits a file per scheduled date, even if empty).
                soft_fail=False,
            )
            wait >> ingest
    return dag


# One DAG per source, emitted into the module globals so Airflow's DagBag finds them.
for _spec in all_specs("bronze"):
    _dag = _build_dag(_spec)
    globals()[_dag.dag_id] = _dag
