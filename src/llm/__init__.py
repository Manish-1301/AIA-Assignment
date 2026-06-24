"""Step 8 LLM — Google Gemini for NL trend summaries + guarded text-to-SQL Q&A.

Two capabilities over the Step 5 DuckDB serving surface (``gold.*`` views):

1. **NL trend summaries** (``summary.summarize_trends``) — DuckDB computes the aggregates,
   the model narrates them. It can't invent numbers; it only writes prose over a table.
2. **Text-to-SQL Q&A** (``text_to_sql.answer_question``) — a question becomes ONE read-only
   SELECT against a guarded schema prompt, validated + LIMIT-capped + run read-only.

The provider is **Google Gemini**, reached through the swappable ``LLMClient`` interface
(extension point #5 — implement that protocol to add another provider later). ``GeminiClient``
is built lazily, so importing this package needs no API key — only an actual model call does
(``GOOGLE_API_KEY`` / ``GEMINI_API_KEY``).

Two ways to do Q&A, both behind the same read-only SQL guard:
  * **Single call** (``answer_question``) — one SQL generation + a Python self-correction loop.
  * **ADK agent** (``adk_agent.ask_agent``) — a Gemini-native Agent (Google ADK) that drives
    its own schema-inspect / run-SQL / answer loop, with ``run_sql`` wrapping the same guard.

CLI: ``uv run python -m src.llm.run ask "<q>"`` / ``agent "<q>"`` / ``summarize`` / ``schema``.
"""

from .adk_agent import AgentResult, ask_agent, build_sql_agent
from .client import GeminiClient, LLMClient, make_client
from .config import LLMConfig
from .schema import schema_prompt
from .summary import SummaryResult, summarize_trends
from .text_to_sql import (
    AskResult,
    answer_question,
    enforce_limit,
    is_read_only_sql,
    safe_run_sql,
)

__all__ = [
    "LLMConfig",
    "LLMClient",
    "GeminiClient",
    "make_client",
    "schema_prompt",
    "summarize_trends",
    "SummaryResult",
    "answer_question",
    "AskResult",
    "is_read_only_sql",
    "enforce_limit",
    "safe_run_sql",
    "ask_agent",
    "AgentResult",
    "build_sql_agent",
]
