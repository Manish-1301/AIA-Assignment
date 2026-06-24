"""LLM service — thin adapters over Step 8 (summary + guarded text-to-SQL Q&A).

The API constructs the Gemini client here (one place), and both routes delegate to the
already-guarded ``src.llm`` functions: the read-only SQL guard, LIMIT cap, and read-only
connection live in ``text_to_sql`` and are untouched. Anything the model/provider raises is
caught and returned as a structured error so a question never 500s.
"""

from __future__ import annotations

from src.llm.adk_agent import ask_agent
from src.llm.client import make_client
from src.llm.summary import summarize_trends
from src.llm.text_to_sql import answer_question

from .settings import ApiSettings


def summarize(settings: ApiSettings) -> dict:
    """NL trend summary — deterministic aggregates narrated by the model."""
    client = make_client(settings.llm)
    res = summarize_trends(client, settings.llm)
    return {
        "text": res.text,
        "window_start": res.window_start,
        "window_end": res.window_end,
        "by_category": res.aggregates["by_category"].to_dict("records"),
        "by_region": res.aggregates["by_region"].to_dict("records"),
    }


def ask(settings: ApiSettings, question: str, mode: str = "single") -> dict:
    """Answer a question over the gold views. ``mode='agent'`` uses the ADK loop; else one call."""
    if mode == "agent":
        res = ask_agent(question, settings.llm)
        return {
            "question": res.question,
            "ok": res.ok,
            "answer": res.answer or None,
            "sql_runs": res.sql_runs,
            "error": res.error,
        }

    client = make_client(settings.llm)
    res = answer_question(client, settings.llm, question=question)
    return {
        "question": res.question,
        "ok": res.ok,
        "sql": res.sql,
        "explanation": res.explanation,
        "row_count": int(len(res.rows)) if res.rows is not None else None,
        "rows": res.rows.to_dict("records") if res.rows is not None else None,
        "error": res.error,
    }
