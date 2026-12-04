"""Shared fixtures. Everything runs offline: fake LLM, hashing embeddings, in-memory DBs."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from parking_bot.config import DEFAULT_DATA_DIR
from parking_bot.db import (
    ParkingRepository,
    ReservationAdminRepository,
    create_db_engine,
    create_session_factory,
    init_db,
)
from parking_bot.guardrails import Guardrails, RegexPIIDetector
from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase
from pydantic import SecretStr

from parking_admin.admin_agent import AdminAgent
from parking_admin.api import create_app
from parking_admin.chatbot import HitlChatbot, build_hitl_chatbot
from parking_admin.config import AdminSettings
from parking_admin.notifier import ConsoleNotifier
from parking_admin.service import AdminService
from parking_admin.store import EscalationStore
from tests.fakes import FakeBrain, FakeClock, make_llm

SEED_SQL = DEFAULT_DATA_DIR / "seed.sql"
API_KEY = "test-admin-key-0123456789"


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch):
    """Ignore developer/CI environment variables so tests are reproducible."""
    for name, field in AdminSettings.model_fields.items():
        monkeypatch.delenv(name.upper(), raising=False)
        if isinstance(field.validation_alias, str):
            monkeypatch.delenv(field.validation_alias, raising=False)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def make_settings(tmp_path: Path, **overrides) -> AdminSettings:
    values: dict = {
        "openai_api_key": None,
        "embedding_provider": "hashing",
        "milvus_uri": str(tmp_path / "milvus.db"),
        "database_url": f"sqlite:///{tmp_path / 'parking.db'}",
        "checkpoint_db_path": str(tmp_path / "checkpoints.db"),
        "guardrails_backend": "regex",
        "admin_api_key": SecretStr(API_KEY),
        "admin_llm_enabled": False,
        "seed_demo_reservations": False,
    }
    values.update(overrides)
    return AdminSettings(_env_file=None, **values)


@pytest.fixture
def settings(tmp_path: Path) -> AdminSettings:
    return make_settings(tmp_path)


@pytest.fixture
def engine():
    engine = create_db_engine("sqlite://")
    init_db(engine, SEED_SQL)
    EscalationStore.ensure_schema(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def repository(engine) -> ParkingRepository:
    return ParkingRepository(create_session_factory(engine))


@pytest.fixture
def admin_repo(repository) -> ReservationAdminRepository:
    return ReservationAdminRepository(repository.session_factory)


@pytest.fixture
def store(repository) -> EscalationStore:
    return EscalationStore(repository.session_factory)


@pytest.fixture
def out() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def console(out) -> ConsoleNotifier:
    return ConsoleNotifier(out)


@pytest.fixture
def agent() -> AdminAgent:
    return AdminAgent(None)


def _new_service(base: AdminService, **changes) -> AdminService:
    """A copy of ``base`` with some collaborators replaced."""
    values = {
        "admin_repo": base.admin_repo,
        "repo": base.repo,
        "store": base.store,
        "notifier": base.notifier,
        "agent": base.agent,
        "settings": base.settings,
        "clock": base.clock,
    }
    values.update(changes)
    return AdminService(**values)


@pytest.fixture
def service(admin_repo, repository, store, console, agent, settings, clock) -> AdminService:
    return AdminService(
        admin_repo=admin_repo,
        repo=repository,
        store=store,
        notifier=console,
        agent=agent,
        settings=settings,
        clock=clock,
    )


@pytest.fixture
def client(service, settings):
    with TestClient(create_app(service, settings, start_worker=False)) as test_client:
        test_client.headers["X-API-Key"] = API_KEY
        yield test_client


@pytest.fixture(scope="session")
def knowledge_base() -> KnowledgeBase:
    kb = KnowledgeBase(InMemoryBackend(HashingEmbeddings(dim=256)), default_k=4)
    ingest_directory(kb, DEFAULT_DATA_DIR / "static")
    return kb


@pytest.fixture
def guardrails(settings) -> Guardrails:
    return Guardrails(RegexPIIDetector(), allow_list=settings.pii_allow_list)


@pytest.fixture
def brain() -> FakeBrain:
    return FakeBrain()


@pytest.fixture
def hitl_bot(
    settings, brain, knowledge_base, repository, guardrails, clock, store, admin_repo
) -> HitlChatbot:
    bot = build_hitl_chatbot(
        settings,
        llm=make_llm(brain),
        knowledge_base=knowledge_base,
        repository=repository,
        guardrails=guardrails,
        checkpointer=InMemorySaver(),
        clock=clock,
        store=store,
        admin_repo=admin_repo,
    )
    yield bot
    bot.close()
