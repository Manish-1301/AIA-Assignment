"""Step 8 LLM tests — guard logic, schema grounding, and the NL/SQL paths with a stub client.

Everything here runs with **no API key and no network**: a ``StubLLM`` implements the
``LLMClient`` protocol and returns canned SQL / prose, and a tiny temporary DuckDB stands in
for the Step 5 serving DB (a ``gold.fact_sales_daily`` table, same columns as the real view).
What's exercised is *our* logic — the read-only SQL guard, the LIMIT cap, schema introspection,
and the end-to-end orchestration — not the model itself.
"""

from __future__ import annotations

from dataclasses import replace

import duckdb
import pytest

from src.llm.adk_agent import _make_tools
from src.llm.config import LLMConfig
from src.llm.schema import schema_prompt
from src.llm.summary import summarize_trends
from src.llm.text_to_sql import (
    answer_question,
    enforce_limit,
    is_read_only_sql,
    safe_run_sql,
)


# --------------------------------------------------------------------------- #
# Stub LLM client (implements the swappable LLMClient protocol — no network)
# --------------------------------------------------------------------------- #


class StubLLM:
    def __init__(
        self, *, sql: str = "", explanation: str = "", summary: str = "summary text"
    ):
        self._sql = sql
        self._explanation = explanation
        self._summary = summary
        self.last_user: str | None = None

    def complete(self, system: str, user: str) -> str:
        self.last_user = user
        return self._summary

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        self.last_user = user
        return {"sql": self._sql, "explanation": self._explanation}


class SequenceLLM:
    """Returns a different SQL per call — drives the self-correction repair loop."""

    def __init__(self, sqls: list[str]):
        self._sqls = sqls
        self.calls = 0
        self.last_user: str | None = None

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - unused here
        return "summary"

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        self.last_user = user
        sql = self._sqls[min(self.calls, len(self._sqls) - 1)]
        self.calls += 1
        return {"sql": sql, "explanation": "attempt"}


# --------------------------------------------------------------------------- #
# Fixture: a tiny serving DuckDB with gold.fact_sales_daily (real column shape)
# --------------------------------------------------------------------------- #


@pytest.fixture
def cfg(tmp_path) -> LLMConfig:
    db = tmp_path / "serving.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE SCHEMA gold;")
    con.execute(
        """
        CREATE TABLE gold.fact_sales_daily (
            event_date DATE, category VARCHAR, region VARCHAR,
            total_quantity BIGINT, gross_revenue DOUBLE, discount_amount DOUBLE,
            net_revenue DOUBLE, txn_count BIGINT, promo_txn_count BIGINT
        );
        """
    )
    con.execute(
        """
        INSERT INTO gold.fact_sales_daily
        SELECT d::DATE, cat, reg, 10, 100.0, 5.0, 95.0, 4, 1
        FROM generate_series(DATE '2026-01-01', DATE '2026-04-30', INTERVAL 1 DAY) t(d),
             (VALUES ('Snacks'), ('Beverages')) c(cat),
             (VALUES ('East'), ('West')) r(reg);
        """
    )
    con.close()
    return replace(LLMConfig(), serving_db=db)


# --------------------------------------------------------------------------- #
# The read-only SQL guard
# --------------------------------------------------------------------------- #


def test_guard_accepts_select_and_with():
    assert is_read_only_sql("SELECT * FROM gold.fact_sales_daily")
    assert is_read_only_sql("WITH t AS (SELECT 1 AS x) SELECT x FROM t")
    assert is_read_only_sql(
        "select category from gold.fact_sales_daily;  -- trailing comment"
    )


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM gold.fact_sales_daily",
        "DROP TABLE gold.fact_sales_daily",
        "INSERT INTO gold.fact_sales_daily VALUES (1)",
        "UPDATE gold.fact_sales_daily SET net_revenue = 0",
        "SELECT 1; DROP TABLE gold.fact_sales_daily",  # multi-statement
        "PRAGMA database_list",
        "ATTACH 'evil.db' AS evil",
        "SELECT * FROM read_csv('/etc/passwd')",  # file-reading function
        "COPY gold.fact_sales_daily TO 'out.csv'",
        "",
    ],
)
def test_guard_rejects_unsafe(sql):
    assert not is_read_only_sql(sql)


def test_enforce_limit_caps_rows(cfg):
    no_limit = enforce_limit("SELECT category FROM gold.fact_sales_daily", cfg)
    assert f"LIMIT {cfg.default_row_limit}" in no_limit

    with_limit = enforce_limit(
        "SELECT category FROM gold.fact_sales_daily LIMIT 99999", cfg
    )
    assert f"LIMIT {cfg.max_row_limit}" in with_limit  # clamped down to the ceiling


# --------------------------------------------------------------------------- #
# Schema grounding
# --------------------------------------------------------------------------- #


def test_schema_prompt_lists_view_and_columns(cfg):
    prompt = schema_prompt(cfg)
    assert "gold.fact_sales_daily" in prompt
    assert "net_revenue" in prompt and "category" in prompt
    # Only allowed gold views are described; nothing else leaks in.
    assert "audit" not in prompt.lower() and "silver" not in prompt.lower()


def test_schema_prompt_missing_db_raises():
    bad = replace(
        LLMConfig(), serving_db=LLMConfig().serving_db.parent / "does_not_exist.duckdb"
    )
    with pytest.raises(FileNotFoundError):
        schema_prompt(bad)


# --------------------------------------------------------------------------- #
# End-to-end text-to-SQL (guarded), with the stub returning canned SQL
# --------------------------------------------------------------------------- #


def test_answer_question_runs_safe_sql(cfg):
    stub = StubLLM(
        sql="SELECT category, sum(net_revenue) AS rev FROM gold.fact_sales_daily "
        "GROUP BY category ORDER BY rev DESC",
        explanation="Total net revenue by category.",
    )
    res = answer_question(stub, cfg, question="revenue by category?")
    assert res.ok
    assert res.explanation == "Total net revenue by category."
    assert "LIMIT" in res.sql  # the cap was injected
    assert set(res.rows["category"]) == {"Snacks", "Beverages"}


def test_answer_question_blocks_unsafe_sql(cfg):
    stub = StubLLM(sql="DELETE FROM gold.fact_sales_daily", explanation="oops")
    res = answer_question(stub, cfg, question="delete everything")
    assert not res.ok
    assert res.rows is None
    assert "guard" in res.error.lower()


def test_answer_question_reports_bad_query(cfg):
    stub = StubLLM(sql="SELECT no_such_column FROM gold.fact_sales_daily")
    res = answer_question(stub, cfg, question="bad column")
    assert not res.ok
    assert "Query failed" in res.error
    # The model was given multiple shots (repair loop) before giving up.


def test_answer_question_self_corrects(cfg):
    # First SQL errors (bad column); the repair loop feeds the error back, second SQL works.
    seq = SequenceLLM(
        [
            "SELECT no_such_column FROM gold.fact_sales_daily",
            "SELECT category, sum(net_revenue) AS rev FROM gold.fact_sales_daily GROUP BY category",
        ]
    )
    res = answer_question(seq, cfg, question="revenue by category?")
    assert res.ok
    assert seq.calls == 2  # took exactly one repair
    assert "previous attempt failed" in seq.last_user  # the error was fed back


# --------------------------------------------------------------------------- #
# NL trend summary — aggregates computed in SQL, stub "narrates"
# --------------------------------------------------------------------------- #


def test_summarize_trends_builds_aggregates(cfg):
    stub = StubLLM(summary="Snacks and Beverages were steady across East and West.")
    res = summarize_trends(stub, cfg)
    assert res.text.startswith("Snacks and Beverages")
    assert set(res.aggregates) == {
        "overall",
        "by_category",
        "by_region",
        "category_trend",
    }
    assert not res.aggregates["by_category"].empty
    # The model was handed the rendered aggregate tables, not raw rows.
    assert "by_category" in stub.last_user and "net_revenue" in stub.last_user


# --------------------------------------------------------------------------- #
# Agent tool layer — the guard is enforced through the ADK run_sql tool too
# (tested without ADK / network: _make_tools returns plain functions)
# --------------------------------------------------------------------------- #


def test_safe_run_sql_enforces_guard(cfg):
    ok = safe_run_sql(cfg, "SELECT category FROM gold.fact_sales_daily")
    assert ok["ok"] and ok["row_count"] > 0 and "LIMIT" in ok["sql"]

    blocked = safe_run_sql(cfg, "DROP TABLE gold.fact_sales_daily")
    assert not blocked["ok"] and "guard" in blocked["error"].lower()

    bad = safe_run_sql(cfg, "SELECT nope FROM gold.fact_sales_daily")
    assert not bad["ok"] and "Query failed" in bad["error"]


def test_agent_run_sql_tool_guards_and_traces(cfg):
    sql_runs: list[dict] = []
    get_schema, run_sql = _make_tools(cfg, sql_runs)

    assert "gold.fact_sales_daily" in get_schema()  # schema tool grounds the agent

    good = run_sql(
        "SELECT region, sum(net_revenue) r FROM gold.fact_sales_daily GROUP BY region"
    )
    assert good["ok"]
    blocked = run_sql("DELETE FROM gold.fact_sales_daily")  # guard blocks via the tool
    assert not blocked["ok"]

    assert len(sql_runs) == 2  # both calls traced for transparency
    assert sql_runs[0]["ok"] and not sql_runs[1]["ok"]
