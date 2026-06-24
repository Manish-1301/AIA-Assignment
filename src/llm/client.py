"""The LLM client interface — extension point #5: swap the provider behind this seam.

Everything downstream (``summary.py``, ``text_to_sql.py``) depends only on the small
``LLMClient`` protocol, never on a vendor SDK directly. The shipped implementation is
``GeminiClient`` — Google Gemini via the ``google-genai`` SDK. To add another provider later,
write one class with the same two methods; nothing else changes. Tests inject a stub client
implementing the protocol, so the NL/SQL logic is exercised with **no API key and no network**.

The SDK client is built **lazily** on first call, so importing this module — and running the
guard/schema tests with a stub — needs no SDK and no key; the key is read from the environment
(``GOOGLE_API_KEY`` / ``GEMINI_API_KEY``) only when you actually ask the model something.

Two methods:
  ``complete(system, user)``               -> free text (used for the NL trend summary)
  ``complete_json(system, user, schema)``  -> dict validated against a JSON schema
                                              (used for text-to-SQL: ``{sql, explanation}``)
"""

from __future__ import annotations

import json
from typing import Any, Protocol, runtime_checkable

from .config import LLMConfig

# Default model when ``cfg.model`` is None. This is the ID the user asked for; if the API
# rejects it, set ``cfg.model`` (or --model) to a current Gemini ID.
DEFAULT_MODEL = "gemini-3.1-flash-lite"


@runtime_checkable
class LLMClient(Protocol):
    """The seam every LLM-powered feature talks to. Implement this for a new provider."""

    def complete(self, system: str, user: str) -> str:
        """Return the model's text response to a single user turn under ``system``."""
        ...

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        """Return a dict constrained to ``schema`` (JSON Schema) — structured output."""
        ...


def _gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt a JSON Schema to what Gemini's ``response_schema`` accepts (drop unsupported keys).

    Gemini takes an OpenAPI-subset schema and rejects ``additionalProperties`` (and a few
    other JSON-Schema-isms), so strip it recursively. The shapes we send are flat objects,
    so this is enough.
    """
    if not isinstance(schema, dict):
        return schema
    out = {k: v for k, v in schema.items() if k != "additionalProperties"}
    if "properties" in out:
        out["properties"] = {k: _gemini_schema(v) for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _gemini_schema(out["items"])
    return out


class GeminiClient:
    """``LLMClient`` over Google Gemini (``google-genai`` SDK). Lazy, key-on-first-use."""

    def __init__(
        self, cfg: LLMConfig | None = None, api_key: str | None = None
    ) -> None:
        self.cfg = cfg or LLMConfig()
        self._api_key = api_key
        self._sdk: Any = None  # constructed on first call so import/tests need no key

    def _model(self) -> str:
        return self.cfg.model or DEFAULT_MODEL

    def _client(self) -> Any:
        if self._sdk is None:
            from google import (
                genai,
            )  # lazy import: no SDK needed to import this module/tests

            # Client() resolves GOOGLE_API_KEY / GEMINI_API_KEY from the env when api_key is None.
            self._sdk = genai.Client(api_key=self._api_key)
        return self._sdk

    def _config(self, system: str, fmt_schema: dict[str, Any] | None = None) -> Any:
        from google.genai import types

        kw: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": self.cfg.max_tokens,
        }
        if fmt_schema is not None:
            kw["response_mime_type"] = "application/json"
            kw["response_schema"] = _gemini_schema(fmt_schema)
        return types.GenerateContentConfig(**kw)

    def complete(self, system: str, user: str) -> str:
        resp = self._client().models.generate_content(
            model=self._model(),
            contents=user,
            config=self._config(system),
        )
        return (resp.text or "").strip()

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        resp = self._client().models.generate_content(
            model=self._model(),
            contents=user,
            config=self._config(system, schema),
        )
        # response_mime_type=application/json makes resp.text a JSON string for ``schema``.
        return json.loads(resp.text)


def make_client(cfg: LLMConfig | None = None, api_key: str | None = None) -> LLMClient:
    """Build the LLM client. One seam, one provider (Gemini) — add others behind ``LLMClient``."""
    return GeminiClient(cfg or LLMConfig(), api_key)
