# syntax=docker/dockerfile:1
# Build context = repository root (stage 3 installs stages 1 and 2 as packages):
#   docker build -f stage3/Dockerfile -t ai-langchain/stage3 .
# No BuildKit-only features are used, so the legacy builder (e.g. Colima) works too.
FROM python:3.11-slim AS runtime

ARG SPACY_MODEL=en_core_web_sm
ARG SPACY_MODEL_VERSION=3.8.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data \
    VECTOR_DB_URI=/app/var/milvus_lite.db \
    DATABASE_URL=sqlite:////app/var/parking.db \
    CHECKPOINT_DB_PATH=/app/var/hitl_checkpoints.db \
    ADMIN_API_HOST=0.0.0.0 \
    MCP_HOST=0.0.0.0 \
    MCP_ALLOWED_HOSTS=localhost:8765,127.0.0.1:8765 \
    MCP_OUTPUT_FILE=/app/exports/confirmed_reservations.txt \
    SPACY_MODEL=${SPACY_MODEL}

WORKDIR /app

# 1) Third-party dependencies of all three stages (cached until a pyproject.toml changes).
COPY stage1/pyproject.toml /src/stage1/pyproject.toml
COPY stage2/pyproject.toml /src/stage2/pyproject.toml
COPY stage3/pyproject.toml /src/stage3/pyproject.toml
RUN python -c "import tomllib; deps = [d for s in ('stage1', 'stage2', 'stage3') for d in tomllib.load(open(f'/src/{s}/pyproject.toml', 'rb'))['project']['dependencies'] if not d.startswith(('parking-bot', 'parking-admin'))]; open('/tmp/requirements.txt', 'w').write(chr(10).join(deps))" \
    && pip install -r /tmp/requirements.txt \
    && pip install "${SPACY_MODEL} @ https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-${SPACY_MODEL_VERSION}/${SPACY_MODEL}-${SPACY_MODEL_VERSION}-py3-none-any.whl"

# 2) Stage 1, stage 2 and stage 3 as installed packages (no copied code).
COPY stage1/README.md /src/stage1/README.md
COPY stage1/src /src/stage1/src
COPY stage2/README.md /src/stage2/README.md
COPY stage2/src /src/stage2/src
COPY stage3/README.md /src/stage3/README.md
COPY stage3/src /src/stage3/src
RUN pip install --no-deps /src/stage1 /src/stage2 /src/stage3

COPY stage1/data ./data
# /app/exports: the only place the MCP server writes (mounted volume, 0700, owner bot).
RUN chmod -R a+rX /app/data \
    && useradd --create-home --uid 10001 bot \
    && mkdir -p /app/var /app/exports \
    && chown -R bot:bot /app/var /app/exports \
    && chmod 0700 /app/exports
USER bot
VOLUME ["/app/var", "/app/exports"]
EXPOSE 8765 8000

# Default command = MCP server; `serve-admin` (port 8000) overrides the healthcheck in compose.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=4)"

# Commands: serve-mcp, serve-admin, init-db, exports, flush, retry, backfill, check, demo.
ENTRYPOINT ["parking-mcp"]
CMD ["serve-mcp"]
