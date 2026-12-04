# syntax=docker/dockerfile:1
# Build context = repository root (stage 4 installs stages 1-3 as packages):
#   docker build -f stage4/Dockerfile -t ai-langchain/stage4 .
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
    CHECKPOINT_DB_PATH=/app/var/pipeline_checkpoints.db \
    PIPELINE_API_HOST=0.0.0.0 \
    PIPELINE_API_PORT=8080 \
    MCP_OUTPUT_FILE=/app/exports/confirmed_reservations.txt \
    SPACY_MODEL=${SPACY_MODEL}

WORKDIR /app

# 1) Third-party dependencies of all four stages (cached until a pyproject.toml changes).
COPY stage1/pyproject.toml /src/stage1/pyproject.toml
COPY stage2/pyproject.toml /src/stage2/pyproject.toml
COPY stage3/pyproject.toml /src/stage3/pyproject.toml
COPY stage4/pyproject.toml /src/stage4/pyproject.toml
RUN python -c "import tomllib; deps = [d for s in ('stage1', 'stage2', 'stage3', 'stage4') for d in tomllib.load(open(f'/src/{s}/pyproject.toml', 'rb'))['project']['dependencies'] if not d.startswith(('parking-bot', 'parking-admin', 'parking-mcp'))]; open('/tmp/requirements.txt', 'w').write(chr(10).join(deps))" \
    && pip install -r /tmp/requirements.txt \
    && pip install "${SPACY_MODEL} @ https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-${SPACY_MODEL_VERSION}/${SPACY_MODEL}-${SPACY_MODEL_VERSION}-py3-none-any.whl"

# 2) Stages 1-4 as installed packages (no copied code).
COPY stage1/README.md /src/stage1/README.md
COPY stage1/src /src/stage1/src
COPY stage2/README.md /src/stage2/README.md
COPY stage2/src /src/stage2/src
COPY stage3/README.md /src/stage3/README.md
COPY stage3/src /src/stage3/src
COPY stage4/README.md /src/stage4/README.md
COPY stage4/src /src/stage4/src
RUN pip install --no-deps /src/stage1 /src/stage2 /src/stage3 /src/stage4

COPY stage1/data ./data
RUN chmod -R a+rX /app/data \
    && useradd --create-home --uid 10001 bot \
    && mkdir -p /app/var /app/exports \
    && chown -R bot:bot /app/var /app/exports
USER bot
VOLUME ["/app/var"]
EXPOSE 8080

# /health = liveness (stage 2), /pipeline/health = per-component status
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"

# Commands: serve, chat, init-db, status, check, graph, demo, load-test.
ENTRYPOINT ["parking-pipeline"]
CMD ["serve"]
