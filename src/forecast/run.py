"""Forecast CLI — the entry point Airflow's weekly retrain DAG calls.

Tasks:
  retrain   load history -> fit 32 series -> backtest -> persist artifact + outputs
            (this is what the weekly DAG runs; "latest wins" under models/forecast/).
  backtest  rolling-origin evaluation only (model vs. seasonal-naive baseline).
  predict   load the latest persisted artifact -> project the horizon (serving preview).

Runs as plain pandas/statsforecast (NOT on the cpg_spark pool) — cheap enough to retrain
weekly. Reads gold via DuckDB delta_scan (or a Step 5 ``gold.*`` serving view if
``--source-view`` is given).

Examples:
    uv run python -m src.forecast.run retrain
    uv run python -m src.forecast.run backtest --model auto_ets
    uv run python -m src.forecast.run predict --source-view gold.fact_sales_daily
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import replace

import pandas as pd

from .config import ForecastConfig
from .data import future_frame, load_history
from .model import evaluate, predict, train
from .persistence import load_latest_artifact, save_artifact


def _cfg_from_args(args: argparse.Namespace) -> ForecastConfig:
    cfg = ForecastConfig()
    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.horizon:
        overrides["horizon"] = args.horizon
    if args.train_window_days is not None:
        overrides["train_window_days"] = args.train_window_days
    if args.source_view:
        overrides["source_view"] = args.source_view
    return replace(cfg, **overrides) if overrides else cfg


def _print_metrics(metrics: pd.DataFrame) -> None:
    print("\nRolling-origin backtest (revenue space; lower is better):")
    print(metrics.to_string(index=False))


def cmd_retrain(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    run_date = dt.date.fromisoformat(args.run_date) if args.run_date else None
    # Train as-of the run date so each weekly run only sees data known by then.
    history = load_history(cfg, as_of=run_date)
    # Fail-and-stop: the gold data must actually reach the as-of date. The Monday DAG passes
    # run_date = prior Sunday, after that Monday's gold run lands event_date through Sunday — so
    # if the latest event_date falls short (or there is no data at all), the day's ingest is
    # missing/incomplete; refuse to train on a truncated history rather than silently retrain.
    if run_date is not None:
        if history.empty:
            raise RuntimeError(
                f"[retrain] no gold data as-of {run_date} — aborting (no ingest)"
            )
        latest = history["ds"].max().date()
        if latest < run_date:
            raise RuntimeError(
                f"[retrain] gold data only through {latest}, expected through {run_date} — "
                "aborting (incomplete ingest for this run)"
            )
    print(
        f"[retrain] history: {len(history):,} rows, "
        f"{history['unique_id'].nunique()} series, model={cfg.model}, "
        f"as_of={run_date or 'latest'}"
    )

    metrics = evaluate(history, cfg)
    _print_metrics(metrics)

    artifact = train(history, cfg, run_date=run_date)
    preds = predict(artifact, future_frame(cfg, history, run_date=run_date))
    out = save_artifact(artifact, predictions=preds, metrics=metrics)
    print(
        f"\n[retrain] artifact saved -> {out}  ({len(preds):,} predictions, "
        f"run_date={artifact.run_date})"
    )


def cmd_backtest(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    history = load_history(cfg)
    _print_metrics(evaluate(history, cfg))


def cmd_predict(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    artifact = load_latest_artifact(cfg)
    # History capped at the artifact's run date so the future frame anchors there.
    history = load_history(cfg, as_of=artifact.run_date)
    preds = predict(artifact, future_frame(cfg, history, run_date=artifact.run_date))
    print(
        f"[predict] latest artifact run_date={artifact.run_date}, "
        f"{len(preds):,} predictions:"
    )
    print(preds.head(20).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CPG forecast (Step 7)")
    sub = p.add_subparsers(dest="task", required=True)
    for name, fn in (
        ("retrain", cmd_retrain),
        ("backtest", cmd_backtest),
        ("predict", cmd_predict),
    ):
        sp = sub.add_parser(name)
        sp.add_argument("--model", choices=["auto_arima", "auto_ets", "seasonal_naive"])
        sp.add_argument("--horizon", type=int)
        sp.add_argument("--train-window-days", type=int, dest="train_window_days")
        sp.add_argument(
            "--source-view",
            dest="source_view",
            help="DuckDB serving view (e.g. gold.fact_sales_daily) instead of delta_scan",
        )
        sp.add_argument(
            "--run-date",
            dest="run_date",
            help="retrain anchor YYYY-MM-DD (default: max history date)",
        )
        sp.set_defaults(func=fn)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
