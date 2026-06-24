"""Text-to-SQL **agent** via Google's Agent Development Kit (ADK) — Gemini-native.

The single-call path (``text_to_sql.answer_question``) asks Gemini for one SQL string and
runs a Python repair loop around it. This module is the *agentic* alternative: a real ADK
agent that drives its own multi-step loop — it can call ``get_schema`` to inspect the views,
then call ``run_sql`` one or more times (self-correcting on errors it sees in the tool
output), and finally answer in plain English grounded in the rows it fetched.

**The guard is preserved.** The agent's *only* way to touch data is the ``run_sql`` tool,
which delegates to ``text_to_sql.safe_run_sql`` — the same read-only validation, LIMIT cap,
and read-only DuckDB connection as the non-agent path. The model cannot run anything the guard
wouldn't allow, no matter what it generates.

ADK is imported lazily inside the functions, so importing this module (and the rest of
``src.llm``) needs neither ADK nor an API key — only an actual ``ask_agent`` run does, and
that needs ``GOOGLE_API_KEY`` / ``GEMINI_API_KEY`` in the environment. Build the Step 5
serving DB first (``uv run python -m src.serving.views``) so the tools have something to read.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .client import DEFAULT_MODEL
from .config import LLMConfig
from .schema import schema_prompt
from .text_to_sql import safe_run_sql

_APP_NAME = "cpg_llm"
_USER_ID = "analyst"

_INSTRUCTION = (
    "You are a CPG sales-intelligence analyst. Answer the user's question about sales by "
    "querying the gold.* DuckDB serving views — never make up numbers. Workflow: call "
    "`get_schema` first if you are unsure of the tables/columns, then call `run_sql` with a "
    "single read-only SELECT. If `run_sql` returns ok=false, read the error and try a "
    "corrected query (up to a few attempts). Prefer gold.fact_sales_daily for trend / "
    "category / region questions; join facts to dims on their surrogate keys; filter "
    "dim_product to is_current = TRUE unless history is asked for. When you have the rows, "
    "answer the user in 1-3 plain-English sentences citing the actual figures."
)


@dataclass
class AgentResult:
    """Outcome of one agent run — the NL answer plus a trace of the SQL it actually ran."""

    question: str
    answer: str = ""
    sql_runs: list[dict] = field(
        default_factory=list
    )  # each guarded run_sql call + result
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.answer)


def _make_tools(cfg: LLMConfig, sql_runs: list[dict]) -> list[Callable[..., Any]]:
    """The two tools exposed to the agent — plain functions (ADK derives the schema from the
    signature + docstring). ``run_sql`` is the only data path and goes through the guard.
    """

    def get_schema() -> str:
        """Return the available gold.* tables and their columns. Call this first if unsure."""
        return schema_prompt(cfg)

    def run_sql(sql: str) -> dict:
        """Execute ONE read-only DuckDB SELECT over the gold.* views and return the rows.

        Args:
            sql: A single read-only SELECT statement (no INSERT/UPDATE/DELETE/DDL/PRAGMA).

        Returns:
            On success: {"ok": true, "sql", "row_count", "rows"}.
            On a rejected or failing query: {"ok": false, "sql", "error"} — read the error
            and retry with a corrected query.
        """
        result = safe_run_sql(cfg, sql)
        trace = {"sql": result["sql"], "ok": result["ok"]}
        trace["row_count" if result["ok"] else "error"] = result.get(
            "row_count", result.get("error")
        )
        sql_runs.append(trace)
        return result

    return [get_schema, run_sql]


def build_sql_agent(cfg: LLMConfig, sql_runs: list[dict]) -> Any:
    """Construct the ADK agent (Gemini model + the guarded tools). Lazy ADK import."""
    from google.adk.agents import Agent

    return Agent(
        name="cpg_sql_analyst",
        model=cfg.model or DEFAULT_MODEL,
        instruction=_INSTRUCTION,
        description="Answers CPG sales questions with guarded read-only SQL over gold views.",
        tools=_make_tools(cfg, sql_runs),
    )


async def _run_async(cfg: LLMConfig, question: str, sql_runs: list[dict]) -> str:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    agent = build_sql_agent(cfg, sql_runs)
    session_id = uuid.uuid4().hex
    session_service = InMemorySessionService()
    # create_session is async in current ADK (and was sync in older builds) — handle both.
    maybe = session_service.create_session(
        app_name=_APP_NAME, user_id=_USER_ID, session_id=session_id
    )
    if inspect.isawaitable(maybe):
        await maybe

    runner = Runner(agent=agent, app_name=_APP_NAME, session_service=session_service)
    content = types.Content(role="user", parts=[types.Part(text=question)])

    final = ""
    async for event in runner.run_async(
        user_id=_USER_ID, session_id=session_id, new_message=content
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final = "".join(
                p.text for p in event.content.parts if getattr(p, "text", None)
            )
    return final


def ask_agent(question: str, cfg: LLMConfig | None = None) -> AgentResult:
    """Run the ADK text-to-SQL agent for one question and return its NL answer + SQL trace.

    Failures (no key, no serving DB, ADK error) are captured in ``AgentResult.error`` rather
    than raised, so callers can surface them gracefully.
    """
    cfg = cfg or LLMConfig()
    sql_runs: list[dict] = []
    try:
        answer = asyncio.run(_run_async(cfg, question, sql_runs))
    except Exception as e:  # noqa: BLE001 — surface any ADK/provider failure as a clean error
        return AgentResult(question=question, sql_runs=sql_runs, error=str(e))
    return AgentResult(question=question, answer=answer, sql_runs=sql_runs)
