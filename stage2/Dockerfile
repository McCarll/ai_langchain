# syntax=docker/dockerfile:1
# Build context = repository root (stage 2 installs stage 1 as a package):
#   docker build -f stage2/Dockerfile -t ai-langchain/stage2 .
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
    SPACY_MODEL=${SPACY_MODEL}

WORKDIR /app

# 1) Third-party dependencies of both stages (cached until a pyproject.toml changes).
COPY stage1/pyproject.toml /src/stage1/pyproject.toml
COPY stage2/pyproject.toml /src/stage2/pyproject.toml
RUN python -c "import tomllib; deps = [d for s in ('stage1', 'stage2') for d in tomllib.load(open(f'/src/{s}/pyproject.toml', 'rb'))['project']['dependencies'] if not d.startswith('parking-bot')]; open('/tmp/requirements.txt', 'w').write(chr(10).join(deps))" \
    && pip install -r /tmp/requirements.txt \
    && pip install "${SPACY_MODEL} @ https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-${SPACY_MODEL_VERSION}/${SPACY_MODEL}-${SPACY_MODEL_VERSION}-py3-none-any.whl"

# 2) Stage 1 as an installed package, then stage 2 on top of it (no copied code).
COPY stage1/README.md /src/stage1/README.md
COPY stage1/src /src/stage1/src
COPY stage2/README.md /src/stage2/README.md
COPY stage2/src /src/stage2/src
RUN pip install --no-deps /src/stage1 /src/stage2

COPY stage1/data ./data
RUN chmod -R a+rX /app/data \
    && useradd --create-home --uid 10001 bot \
    && mkdir -p /app/var \
    && chown -R bot:bot /app/var
USER bot
VOLUME ["/app/var"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# `serve` = admin API + worker. Other commands: chat (interactive, -it), pending, decide, demo.
ENTRYPOINT ["parking-admin"]
CMD ["serve"]
