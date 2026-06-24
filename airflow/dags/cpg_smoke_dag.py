"""Smoke test: prove the custom image + repo mounts work *inside* Airflow.

Not part of the pipeline — a one-task DAG you trigger once after the stack comes
up to confirm the container can boot a SparkSession, import our `src`
package, and reach the mounted `data/` dir + the DuckDB audit DB. Once the real
bronze DAG (Step 6) is in, this can be deleted. Paused at creation; trigger
manually from the UI.
"""

from __future__ import annotations

import pendulum
from airflow.decorators import dag, task


@dag(
    dag_id="cpg_smoke",
    schedule=None,
    start_date=pendulum.datetime(2024, 4, 1, tz="UTC"),
    catchup=False,
    tags=["cpg", "smoke"],
)
def cpg_smoke():
    @task
    def check_stack() -> dict:
        from pathlib import Path

        import duckdb

        from src.spark_session import get_spark  # repo mounted + on PYTHONPATH

        spark = get_spark("cpg-smoke", local_threads="1")
        try:
            spark_version = spark.version
            n = spark.range(5).count()
        finally:
            spark.stop()

        data_dir = Path("/opt/airflow/data")
        return {
            "spark_version": spark_version,
            "spark_rows": n,
            "duckdb_version": duckdb.__version__,
            "data_dir_exists": data_dir.exists(),
            "raw_exists": (data_dir / "raw").exists(),
        }

    check_stack()


cpg_smoke()
