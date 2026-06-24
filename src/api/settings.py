"""API settings — one place for the paths and toggles the routes need.

Reuses the existing module configs (``LLMConfig``, ``ForecastConfig``) so the API reads the
*same* serving DB and model artifacts as the CLI/forecast/LLM code — no second source of
truth. ``llm_enabled`` is derived from the environment (a Google key present) so the
``/summary`` and ``/ask`` routes can degrade to a clean 503 instead of crashing when no key
is configured, which keeps the metrics/forecast half of the API usable on its own.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.forecast.config import ForecastConfig
from src.llm.config import LLMConfig

# Env vars the Gemini SDK / ADK resolve a key from (see src/llm/client.py).
_KEY_ENV_VARS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")


@dataclass(frozen=True)
class ApiSettings:
    llm: LLMConfig = field(default_factory=LLMConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)

    @property
    def serving_db(self):
        return self.llm.serving_db

    @property
    def schema(self) -> str:
        return self.llm.schema

    @property
    def llm_enabled(self) -> bool:
        """True iff a Google API key is configured — gates the LLM-backed routes."""
        return any(os.environ.get(v) for v in _KEY_ENV_VARS)


settings = ApiSettings()
