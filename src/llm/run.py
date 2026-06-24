"""LLM CLI — the entry points the API (and a human) call for Step 8.

Tasks:
  ask "<question>"   text-to-SQL Q&A (single call + Python repair loop) -> rows (+ the SQL).
  agent "<question>" text-to-SQL via the Gemini-native ADK agent (drives its own tool loop).
  summarize          NL trend summary over the recent fact_sales_daily window.
  schema             print the guarded schema prompt the model is grounded on (no API call).

``ask`` / ``agent`` / ``summarize`` call Gemini, so they need a Google key in the environment
(``GOOGLE_API_KEY`` / ``GEMINI_API_KEY``); ``schema`` only reads the serving DB. All read the
Step 5 serving DuckDB — build it first with ``uv run python -m src.serving.views``.

Examples:
    export GOOGLE_API_KEY=...
    uv run python -m src.llm.run ask "Which category had the highest net revenue last quarter?"
    uv run python -m src.llm.run agent "How did Snacks trend vs Beverages in the West?"
    uv run python -m src.llm.run summarize --days 60
    uv run python -m src.llm.run schema
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from .adk_agent import ask_agent
from .client import make_client
from .config import LLMConfig
from .schema import schema_prompt
from .summary import summarize_trends
from .text_to_sql import answer_question


def _cfg_from_args(args: argparse.Namespace) -> LLMConfig:
    cfg = LLMConfig()
    overrides = {}
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "days", None):
        overrides["summary_lookback_days"] = args.days
    return replace(cfg, **overrides) if overrides else cfg


def cmd_ask(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    result = answer_question(make_client(cfg), cfg, question=args.question)
    print(f"Q: {result.question}")
    if result.explanation:
        print(f"\n{result.explanation}")
    if result.sql:
        print(f"\nSQL:\n{result.sql}")
    if result.ok:
        print(f"\nRows ({len(result.rows)}):")
        print(result.rows.to_string(index=False))
    else:
        print(f"\n[error] {result.error}")


def cmd_agent(args: argparse.Namespace) -> None:
    result = ask_agent(args.question, _cfg_from_args(args))
    print(f"Q: {result.question}")
    if result.sql_runs:
        print("\nSQL the agent ran:")
        for i, run in enumerate(result.sql_runs, 1):
            status = (
                f"{run['row_count']} rows" if run["ok"] else f"error: {run['error']}"
            )
            print(f"  [{i}] ({status}) {run['sql']}")
    if result.ok:
        print(f"\nAnswer:\n{result.answer}")
    else:
        print(f"\n[error] {result.error or 'no answer produced'}")


def cmd_summarize(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    result = summarize_trends(make_client(cfg), cfg)
    print(f"Sales trend summary ({result.window_start} to {result.window_end}):\n")
    print(result.text)


def cmd_schema(args: argparse.Namespace) -> None:
    print(schema_prompt(_cfg_from_args(args)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CPG LLM Q&A + summaries (Step 8)")
    sub = p.add_subparsers(dest="task", required=True)

    sp_ask = sub.add_parser("ask", help="text-to-SQL question over the gold views")
    sp_ask.add_argument("question")
    sp_ask.add_argument("--model")
    sp_ask.set_defaults(func=cmd_ask)

    sp_agent = sub.add_parser(
        "agent", help="text-to-SQL via the Gemini-native ADK agent"
    )
    sp_agent.add_argument("question")
    sp_agent.add_argument("--model")
    sp_agent.set_defaults(func=cmd_agent)

    sp_sum = sub.add_parser("summarize", help="NL trend summary over recent sales")
    sp_sum.add_argument("--days", type=int, help="lookback window (default: config)")
    sp_sum.add_argument("--model")
    sp_sum.set_defaults(func=cmd_summarize)

    sp_schema = sub.add_parser(
        "schema", help="print the guarded schema prompt (no API call)"
    )
    sp_schema.set_defaults(func=cmd_schema)

    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
