"""Generic metadata-driven entrypoint — one CLI for every pipeline job.

Loads a job spec by ``--layer``/``--job``, builds the job object from it, and runs
the matching engine. Airflow invokes exactly this, one task per job::

    python -m src.run_job --job pos_legacy      --date 2024-04-01   # bronze (default layer)
    python -m src.run_job --job product_master  --date 2024-04-08   # bronze snapshot
    python -m src.run_job --job seasonal_calendar                   # bronze static, no date

    python -m src.run_job --layer silver --job product_clean        # silver full rebuild
    python -m src.run_job --layer silver --job transactions --date 2024-04-01  # silver daily
"""

from __future__ import annotations

import argparse
import datetime as dt

from src.bronze import ingest, source_from_spec
from src.bronze.engine import DEFAULT_AUDIT_DB, DEFAULT_BRONZE, DEFAULT_RAW
from src.gold import DEFAULT_GOLD
from src.gold import job_from_spec as gold_job_from_spec
from src.gold import run as run_gold
from src.job_spec import load_spec
from src.silver import DEFAULT_SILVER
from src.silver import job_from_spec as silver_job_from_spec
from src.silver import run as run_silver


def _run_bronze(args) -> None:
    src = source_from_spec(load_spec(args.job, "bronze"))
    if src.partition and args.date is None:
        raise SystemExit(f"--date is required for partitioned job '{args.job}'")
    ingest(src, args.date, args.raw_root, args.bronze_root, audit_db=args.audit_db)


def _run_silver(args) -> None:
    job = silver_job_from_spec(load_spec(args.job, "silver"))
    if job.needs_date and args.date is None:
        raise SystemExit(f"--date is required for date-driven silver job '{args.job}'")
    run_silver(
        job, args.date, args.bronze_root, args.silver_root, audit_db=args.audit_db
    )


def _run_gold(args) -> None:
    job = gold_job_from_spec(load_spec(args.job, "gold"))
    run_gold(job, args.date, args.silver_root, args.gold_root, audit_db=args.audit_db)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Metadata-driven pipeline runner")
    p.add_argument(
        "--job", required=True, help="job spec name, e.g. pos_legacy / transactions"
    )
    p.add_argument(
        "--layer",
        default="bronze",
        choices=["bronze", "silver", "gold"],
        help="spec layer",
    )
    p.add_argument(
        "--date",
        type=dt.date.fromisoformat,
        help="partition/business date YYYY-MM-DD; omit for static / full-rebuild jobs",
    )
    p.add_argument("--raw-root", default=DEFAULT_RAW, type=str, help="raw landing root")
    p.add_argument(
        "--bronze-root", default=DEFAULT_BRONZE, type=str, help="bronze output root"
    )
    p.add_argument(
        "--silver-root", default=DEFAULT_SILVER, type=str, help="silver output root"
    )
    p.add_argument(
        "--gold-root", default=DEFAULT_GOLD, type=str, help="gold output root"
    )
    p.add_argument(
        "--audit-db", default=DEFAULT_AUDIT_DB, type=str, help="DuckDB audit-log path"
    )
    args = p.parse_args(argv)

    if args.layer == "bronze":
        _run_bronze(args)
    elif args.layer == "silver":
        _run_silver(args)
    else:
        _run_gold(args)


if __name__ == "__main__":
    main()
