"""Shared fixtures. Everything runs offline: fake LLM, hashing embeddings, temp DBs."""

from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from parking_bot.config import DEFAULT_DATA_DIR, Settings
from parking_bot.db import ParkingRepository, create_db_engine, create_session_factory, init_db
from parking_bot.guardrails import Guardrails, RegexPIIDetector
from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase

#: Monday 7 Jan 2030, 10:00 - far from the (relative) seed reservations.
FIXED_NOW = datetime(2030, 1, 7, 10, 0)
STATIC_DIR = DEFAULT_DATA_DIR / "static"
SEED_SQL = DEFAULT_DATA_DIR / "seed.sql"


def spacy_model_available(name: str = "en_core_web_sm") -> bool:
    return importlib.util.find_spec(name) is not None


def milvus_lite_available() -> bool:
    return (
        importlib.util.find_spec("milvus_lite") is not None
        and importlib.util.find_spec("langchain_milvus") is not None
    )


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch):
    """Ignore developer/CI environment variables so tests are reproducible."""
    for name, field in Settings.model_fields.items():
        monkeypatch.delenv(name.upper(), raising=False)
        if isinstance(field.validation_alias, str):
            monkeypatch.delenv(field.validation_alias, raising=False)


@pytest.fixture
def clock():
    return lambda: FIXED_NOW


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key=None,
        embedding_provider="hashing",
        milvus_uri=str(tmp_path / "milvus.db"),
        milvus_collection="test_kb",
        database_url=f"sqlite:///{tmp_path / 'parking.db'}",
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        guardrails_backend="regex",
    )


@pytest.fixture
def engine_factory():
    """Create SQLAlchemy engines that are disposed at teardown (no ResourceWarnings)."""
    engines = []

    def make(url: str = "sqlite://"):
        engine = create_db_engine(url)
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        engine.dispose()


@pytest.fixture
def repository(engine_factory) -> ParkingRepository:
    engine = engine_factory()
    init_db(engine, SEED_SQL)
    return ParkingRepository(create_session_factory(engine))


@pytest.fixture
def embeddings() -> HashingEmbeddings:
    return HashingEmbeddings(dim=256)


@pytest.fixture
def knowledge_base(embeddings) -> KnowledgeBase:
    kb = KnowledgeBase(InMemoryBackend(embeddings), default_k=4)
    ingest_directory(kb, STATIC_DIR)
    return kb


@pytest.fixture
def regex_guardrails() -> Guardrails:
    return Guardrails(RegexPIIDetector(), allow_list=Settings(_env_file=None).pii_allow_list)


@pytest.fixture(scope="session")
def presidio_guardrails() -> Guardrails:
    if not spacy_model_available():
        pytest.skip("spaCy model en_core_web_sm not installed")
    from parking_bot.guardrails import PresidioPIIDetector

    return Guardrails(
        PresidioPIIDetector("en_core_web_sm"), allow_list=Settings(_env_file=None).pii_allow_list
    )
