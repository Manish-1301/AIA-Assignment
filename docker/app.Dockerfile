# Application image for the API (FastAPI/uvicorn) and the UI (Streamlit).
#
# Both run the same `src` package over the DuckDB serving DB + forecast artifacts, so
# they share ONE image; the compose `command:` decides which process actually starts.
# Built with uv from the committed pyproject.toml + uv.lock, i.e. the exact pinned
# dependency set the local `uv run` workflow already uses — reproducible by construction.
FROM python:3.12-slim

# uv — fast, lockfile-driven installer (copied from its official distroless image).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# build-essential covers the rare dependency that ships no cp312 wheel, so the image
# build doesn't fail on a clean machine; ca-certificates lets the API reach Gemini over TLS.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first as their own cached layer — only `src` changes often.
# --no-install-project: the code is added below (and bind-mounted in compose), so it lives
# at /app/src and ROOT (= parents[2] of src/<pkg>/config.py) resolves to /app — which is
# where ./data and ./models get mounted, keeping the serving-DB/model paths consistent
# with the host-side `uv run` layout.
ENV UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# The application code. Bind-mounted over in compose for live reload, but copying it here
# keeps the image runnable on its own.
COPY src ./src

# Put the venv on PATH so `uvicorn` / `streamlit` resolve directly (no `uv run` wrapper).
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# 8000 = uvicorn (API), 8501 = streamlit (UI). The ui service overrides command + port.
EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
