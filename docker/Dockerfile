# Image unique MAINTiDOC (API, serveur MCP, UI Streamlit, bot, ingestion) - CPU
FROM python:3.11-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    HF_HOME=/models/hf PATH="/app/.venv/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv
WORKDIR /app
# Dépendances d'abord (cache Docker) ; torch CPU sous Linux (cf. [tool.uv.sources])
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev
COPY maintidoc ./maintidoc
COPY prompts ./prompts
COPY config ./config
COPY scripts ./scripts
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev && useradd -m -u 1000 maintidoc && mkdir -p /app/data /models && chown -R maintidoc /app /models
USER maintidoc
EXPOSE 8000 8501 23001
CMD ["uvicorn", "maintidoc.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
