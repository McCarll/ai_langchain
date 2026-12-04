"""Shared fixtures. Everything runs offline: in-process MCP server, temp files, SQLite."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from parking_admin.admin_agent import AdminAgent
from parking_admin.notifier import ConsoleNotifier
from parking_admin.service import AdminService
from parking_admin.store import EscalationStore
from parking_bot.config import DEFAULT_DATA_DIR
from parking_bot.db import (
    ParkingRepository,
    ReservationAdminRepository,
    create_db_engine,
    create_session_factory,
    init_db,
)
from pydantic import SecretStr

from parking_mcp.config import McpSettings
from parking_mcp.demo import InProcessMcpServer
from parking_mcp.exporter import ReservationExporter
from parking_mcp.outbox import ExportStore
from parking_mcp.sink import ReservationFileSink
from parking_mcp.writers import McpReservationWriter
from tests.helpers import FakeClock

SEED_SQL = DEFAULT_DATA_DIR / "seed.sql"
MCP_KEY = "test-mcp-key-0123456789-abcdefghijklmnop"
ADMIN_KEY = "test-admin-key-0123456789"
URL = "http://127.0.0.1:8765/mcp"


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch):
    """Ignore developer/CI environment variables so tests are reproducible."""
    for name, field in McpSettings.model_fields.items():
        monkeypatch.delenv(name.upper(), raising=False)
        if isinstance(field.validation_alias, str):
            monkeypatch.delenv(field.validation_alias, raising=False)


def make_settings(tmp_path: Path, **overrides) -> McpSettings:
    values: dict = {
        "openai_api_key": None,
        "embedding_provider": "hashing",
        "milvus_uri": str(tmp_path / "milvus.db"),
        "database_url": f"sqlite:///{tmp_path / 'parking.db'}",
        "checkpoint_db_path": str(tmp_path / "checkpoints.db"),
        "guardrails_backend": "regex",
        "admin_api_key": SecretStr(ADMIN_KEY),
        "admin_llm_enabled": False,
        "seed_demo_reservations": False,
        "mcp_api_key": SecretStr(MCP_KEY),
        "mcp_output_file": str(tmp_path / "out" / "confirmed_reservations.txt"),
        "mcp_server_url": URL,
        "admin_retry_max_backoff_s": 8,
        "mcp_max_send_attempts": 3,
    }
    values.update(overrides)
    return McpSettings(_env_file=None, **values)


@pytest.fixture
def settings(tmp_path: Path) -> McpSettings:
    return make_settings(tmp_path)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def sink(settings) -> ReservationFileSink:
    return ReservationFileSink(settings.output_path)


@pytest.fixture
def server(settings, sink) -> InProcessMcpServer:
    return InProcessMcpServer(settings, sink)


@pytest.fixture
def writer(server) -> McpReservationWriter:
    return McpReservationWriter(URL, MCP_KEY, timeout_s=5, http_client_factory=server.http_client)


@pytest.fixture
def engine():
    engine = create_db_engine("sqlite://")
    init_db(engine, SEED_SQL)
    EscalationStore.ensure_schema(engine)
    ExportStore.ensure_schema(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def repository(engine) -> ParkingRepository:
    return ParkingRepository(create_session_factory(engine))


@pytest.fixture
def admin_repo(repository) -> ReservationAdminRepository:
    return ReservationAdminRepository(repository.session_factory)


@pytest.fixture
def store(repository) -> ExportStore:
    return ExportStore(repository.session_factory)


@pytest.fixture
def out() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def service(admin_repo, repository, out, settings, clock) -> AdminService:
    return AdminService(
        admin_repo=admin_repo,
        repo=repository,
        store=EscalationStore(repository.session_factory),
        notifier=ConsoleNotifier(out),
        agent=AdminAgent(None),
        settings=settings,
        clock=clock,
    )


@pytest.fixture
def exporter(service, admin_repo, store, writer, settings, clock) -> ReservationExporter:
    exporter = ReservationExporter(
        admin_repo=admin_repo, store=store, writer=writer, settings=settings, clock=clock
    )
    service.extensions.append(exporter)
    return exporter
