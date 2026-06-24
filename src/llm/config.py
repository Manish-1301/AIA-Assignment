"""LLM configuration — one dataclass, all the knobs in one place (mirrors forecast/config).

Step 8 (see docs/PLAN.md) gives the platform two LLM-powered capabilities over the
**same DuckDB serving surface** the forecast and API already read (Step 5 ``gold.*`` views):

1. **NL trend summaries** — aggregates are computed deterministically in SQL, then the model
   *narrates* them. It never invents numbers; it only writes prose over a table it is handed
   (``src/llm/summary.py``).
2. **Text-to-SQL Q&A** — the model turns a business question into a single read-only SELECT
   against a *guarded* schema prompt; the SQL is validated (read-only, single statement,
   gold schema only), LIMIT-capped, and executed on a **read-only** DuckDB connection
   (``src/llm/text_to_sql.py``).

The provider is **Google Gemini** (``src/llm/client.py``), reached through a thin swappable
``LLMClient`` interface — extension point #5: implement that one protocol to add another
provider later, without touching the NL/SQL logic. ``model = None`` resolves to the default
Gemini model (``client.DEFAULT_MODEL``); set ``model`` (or ``--model``) to pin another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The persisted DuckDB the Step 5 serving views live in (``gold.<table>``). Text-to-SQL
# opens this read-only; the NL summary reads its aggregates from the same place.
DEFAULT_SERVING_DB = ROOT / "data" / "warehouse" / "serving.duckdb"


@dataclass(frozen=True)
class LLMConfig:
    # --- model -----------------------------------------------------------------
    model: str | None = None  # None -> default Gemini model (see client.DEFAULT_MODEL)
    max_tokens: int = 4096  # SQL + short summaries are small; well under any timeout

    # --- serving surface (the only data the model may touch) -------------------
    serving_db: Path = field(default=DEFAULT_SERVING_DB)
    schema: str = "gold"  # text-to-SQL is confined to this DuckDB schema
    # Views the model is told about / allowed to query. Keep in sync with serving.GOLD_TABLES.
    allowed_tables: tuple[str, ...] = (
        "dim_date",
        "dim_product",
        "dim_store",
        "dim_promotion",
        "fact_sales",
        "fact_sales_daily",
    )

    # --- text-to-SQL guardrails ------------------------------------------------
    default_row_limit: int = 100  # LIMIT injected when the model's SQL has none
    max_row_limit: int = (
        1000  # hard ceiling; a larger model-supplied LIMIT is clamped to this
    )
    max_repair_attempts: int = (
        2  # self-correction: feed a guard/exec error back and let the model retry
    )

    # --- NL summary ------------------------------------------------------------
    summary_lookback_days: int = (
        90  # window of fact_sales_daily the trend summary covers
    )

    @property
    def qualified_tables(self) -> tuple[str, ...]:
        """``schema.table`` names, the form that appears in generated SQL."""
        return tuple(f"{self.schema}.{t}" for t in self.allowed_tables)
