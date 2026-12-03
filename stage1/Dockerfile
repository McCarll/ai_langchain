# syntax=docker/dockerfile:1
FROM python:3.11-slim AS runtime

# Must match the `nlp` extra in pyproject.toml.
ARG SPACY_MODEL=en_core_web_sm
ARG SPACY_MODEL_VERSION=3.8.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data \
    VECTOR_DB_URI=/app/var/milvus_lite.db \
    DATABASE_URL=sqlite:////app/var/parking.db \
    CHECKPOINT_DB_PATH=/app/var/checkpoints.db \
    SPACY_MODEL=${SPACY_MODEL}

WORKDIR /app

# 1) Third-party dependencies only (read from pyproject.toml): this layer is rebuilt
#    only when pyproject.toml changes, not on every source edit.
COPY pyproject.toml ./
RUN python -c "import tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; open('/tmp/requirements.txt', 'w').write('\n'.join(deps))" \
    && pip install -r /tmp/requirements.txt \
    && pip install "${SPACY_MODEL} @ https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-${SPACY_MODEL_VERSION}/${SPACY_MODEL}-${SPACY_MODEL_VERSION}-py3-none-any.whl"

# 2) The application itself (no dependency resolution needed any more).
COPY README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY data ./data
RUN chmod -R a+rX /app/data
COPY eval ./eval

RUN useradd --create-home --uid 10001 bot \
    && mkdir -p /app/var \
    && chown -R bot:bot /app/var
USER bot
VOLUME ["/app/var"]

# `chat` is interactive: use `docker run -it ...` (or `docker compose run`).
ENTRYPOINT ["python", "-m", "parking_bot.cli"]
CMD ["chat"]
