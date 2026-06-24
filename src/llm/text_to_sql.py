"""Text-to-SQL Q&A — turn a business question into a guarded, read-only DuckDB query.

The flow, with the guard at every step (defence in depth):

1. **Ground** — the model is handed only the ``gold.*`` schema prompt (``schema.py``); it never
   learns about silver, the audit DB, or file-reading functions.
2. **Generate** — the model returns structured ``{sql, explanation}`` (JSON-schema-constrained),
   so we get exactly one SQL string and a rationale, not prose to parse.
3. **Validate** — ``is_read_only_sql`` rejects anything that isn't a single SELECT/WITH:
   no DML/DDL, no PRAGMA/ATTACH/COPY, no file-reading table functions.
4. **Cap** — ``enforce_limit`` wraps the query so the row count can never exceed the config
   ceiling, regardless of what the model wrote.
5. **Execute** — on a **read-only** DuckDB connection to the serving DB, so even a guard miss
   can't mutate anything.

Failures are returned, never raised: an ``AskResult`` carries either ``rows`` or an ``error``
string, so the API/UI can show "I couldn't answer that safely" instead of a 500.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import duckdb
import pandas as pd

from .client import LLMClient
from .config import LLMConfig
from .schema import schema_prompt

# JSON schema the model's answer is constrained to — one SELECT plus a plain-English rationale.
_SQL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {
            "type": "string",
            "description": "A single read-only DuckDB SELECT statement.",
        },
        "explanation": {
            "type": "string",
            "description": "One sentence on what the query computes.",
        },
    },
    "required": ["sql", "explanation"],
    "additionalProperties": False,
}

# Tokens that have no place in a read-only analytical query. Matched as whole words.
_FORBIDDEN = (
    "insert",
    "update",
    "delete",
    "drop",
    "create",
    "alter",
    "truncate",
    "replace",
    "attach",
    "detach",
    "copy",
    "pragma",
    "install",
    "load",
    "set",
    "call",
    "export",
    "import",
    "grant",
    "revoke",
    "vacuum",
    "checkpoint",
    # file-reading table functions — the views already wrap delta_scan, so these are never needed
    "read_csv",
    "read_parquet",
    "read_json",
    "read_text",
    "parquet_scan",
    "glob",
    "delta_scan",
)


def _strip_comments(sql: str) -> str:
    """Remove ``--`` line comments and ``/* */`` block comments before inspection."""
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return sql.strip()


def is_read_only_sql(sql: str) -> bool:
    """True iff ``sql`` is a single SELECT/WITH statement with no forbidden tokens."""
    body = _strip_comments(sql)
    if not body:
        return False
    # Single statement only: at most one ``;`` and only as the trailing character.
    if body.rstrip(";").count(";") > 0:
        return False
    body = body.rstrip(";").strip()
    if not re.match(r"(?is)^\s*(with|select)\b", body):
        return False
    lowered = body.lower()
    return not any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in _FORBIDDEN)


def enforce_limit(sql: str, cfg: LLMConfig) -> str:
    """Wrap ``sql`` so its result can't exceed the configured ceiling.

    Always wraps in an outer ``LIMIT`` (an inner LIMIT, if any, still applies first), so the
    ceiling holds no matter what the model produced. A query that already names a LIMIT is
    capped at ``max_row_limit``; one without is capped at the smaller ``default_row_limit``.
    """
    body = _strip_comments(sql).rstrip(";").strip()
    has_limit = re.search(r"(?is)\blimit\s+\d+", body) is not None
    cap = cfg.max_row_limit if has_limit else cfg.default_row_limit
    return f"SELECT * FROM (\n{body}\n) AS _guarded LIMIT {cap}"


@dataclass
class AskResult:
    """Outcome of one text-to-SQL question — either ``rows`` or an ``error``, never both."""

    question: str
    sql: str | None = None  # the guarded SQL actually executed
    explanation: str | None = None  # the model's one-line rationale
    rows: pd.DataFrame | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.rows is not None


def _system_prompt(cfg: LLMConfig, schema: str) -> str:
    return (
        "You are a careful analytics engineer for a CPG sales-intelligence platform. "
        "Translate the user's question into ONE read-only DuckDB SQL SELECT over the views "
        "below. Rules: SELECT only (no INSERT/UPDATE/DELETE/DDL/PRAGMA/ATTACH/COPY); query "
        f"only these {cfg.schema}.* views; never use file-reading functions; prefer "
        "fact_sales_daily for trend/category/region questions; join facts to dims on their "
        "surrogate keys; filter dim_product to is_current = TRUE unless history is asked for. "
        "If the question can't be answered from these views, return a SELECT that yields no "
        "rows and explain why.\n\n"
        f"SCHEMA:\n{schema}"
    )


def generate_sql(
    client: LLMClient,
    cfg: LLMConfig,
    question: str,
    schema: str,
    *,
    prior_sql: str | None = None,
    prior_error: str | None = None,
) -> dict[str, str]:
    """Ask the model for ``{sql, explanation}`` grounded in the schema prompt.

    When ``prior_sql``/``prior_error`` are supplied (a repair attempt), the failed query and
    its error are appended so the model can self-correct — this is the agentic loop, kept
    provider-agnostic by looping in Python over ``complete_json`` rather than native tool use.
    """
    user = question
    if prior_error:
        user = (
            f"{question}\n\nYour previous attempt failed.\nSQL:\n{prior_sql}\n"
            f"Error: {prior_error}\nReturn a corrected single read-only SELECT."
        )
    return client.complete_json(_system_prompt(cfg, schema), user, _SQL_RESPONSE_SCHEMA)


def _execute(cfg: LLMConfig, sql: str) -> pd.DataFrame:
    con = duckdb.connect(str(cfg.serving_db), read_only=True)
    try:
        con.execute("INSTALL delta; LOAD delta;")
        return con.execute(sql).df()
    finally:
        con.close()


def safe_run_sql(cfg: LLMConfig, sql: str) -> dict:
    """Guarded execution of model-written SQL: validate -> cap -> run read-only.

    Returns a JSON-serializable dict — ``{ok: True, sql, row_count, rows}`` on success or
    ``{ok: False, sql, error}`` on a guard rejection or a DuckDB error. This is the **single
    data-access path** the ADK agent's ``run_sql`` tool wraps, so the same read-only guard,
    LIMIT cap, and read-only connection protect the agent exactly as they protect the
    single-call ``answer_question`` flow.
    """
    if not is_read_only_sql(sql):
        return {
            "ok": False,
            "sql": sql,
            "error": "rejected by read-only guard (not a single SELECT)",
        }
    guarded = enforce_limit(sql, cfg)
    try:
        df = _execute(cfg, guarded)
    except duckdb.Error as e:
        return {"ok": False, "sql": guarded, "error": f"Query failed: {e}"}
    return {
        "ok": True,
        "sql": guarded,
        "row_count": int(len(df)),
        "rows": df.to_dict("records"),
    }


def answer_question(
    client: LLMClient, cfg: LLMConfig | None = None, *, question: str
) -> AskResult:
    """Full guarded path with self-correction: ground -> (generate -> validate -> cap ->
    execute) with up to ``max_repair_attempts`` retries that feed the error back to the model.

    Returns an ``AskResult``; any failure (no serving DB, unsafe SQL, bad query) lands in
    ``error`` so callers can surface it gracefully rather than crash. The final attempt's
    error is what's reported.
    """
    cfg = cfg or LLMConfig()
    result = AskResult(question=question)
    try:
        schema = schema_prompt(cfg)
    except FileNotFoundError as e:
        result.error = str(e)
        return result

    prior_sql: str | None = None
    prior_error: str | None = None
    for _ in range(cfg.max_repair_attempts + 1):
        try:
            gen = generate_sql(
                client,
                cfg,
                question,
                schema,
                prior_sql=prior_sql,
                prior_error=prior_error,
            )
        except Exception as e:  # noqa: BLE001 — surface any provider/parse failure as a clean error
            result.error = f"LLM did not return usable SQL: {e}"
            return result

        raw_sql = (gen.get("sql") or "").strip()
        result.explanation = gen.get("explanation")

        if not is_read_only_sql(raw_sql):
            result.sql = raw_sql
            result.error = "Generated SQL was rejected by the read-only guard (not a single SELECT)."
            prior_sql, prior_error = raw_sql, result.error
            continue

        guarded = enforce_limit(raw_sql, cfg)
        result.sql = guarded
        try:
            result.rows = _execute(cfg, guarded)
            result.error = (
                None  # success — clear any error carried from an earlier attempt
            )
            return result
        except duckdb.Error as e:
            result.error = f"Query failed: {e}"
            prior_sql, prior_error = guarded, result.error

    return result
