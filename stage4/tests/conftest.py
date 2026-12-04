"""Shared fixtures. Everything runs offline: scripted LLMs, temp SQLite files, the real
MCP server app in process (``InProcessMcpServer``)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from parking_bot.config import DEFAULT_DATA_DIR
from parking_bot.db import create_db_engine, create_session_factory, init_db
from pydantic import SecretStr

from parking_pipeline.config import PipelineSettings
from parking_pipeline.loadtest.harness import LoadEnv, build_load_env, load_settings

SEED_SQL = DEFAULT_DATA_DIR / "seed.sql"
ADMIN_KEY = "test-admin-key-0123456789"
CHAT_KEY = "test-chat-key-0123456789"
MCP_KEY = "test-mcp-key-0123456789-abcdefghijklmnop"
FIXED_NOW = datetime(2030, 1, 7, 10, 0)  # Monday, naive car-park time


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch):
    """Ignore developer/CI environment variables so tests are reproducible."""
    for name, field in PipelineSettings.model_fields.items():
        monkeypatch.delenv(name.upper(), raising=False)
        if isinstance(field.validation_alias, str):
            monkeypatch.delenv(field.validation_alias, raising=False)
    for name in ("PIPELINE_ENV_FILES", "MCP_ENV_FILES"):
        monkeypatch.delenv(name, raising=False)


class FakeClock:
    def __init__(self, now: datetime = FIXED_NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def make_settings(tmp_path: Path, **overrides) -> PipelineSettings:
    values = {
        "admin_api_key": SecretStr(ADMIN_KEY),
        "pipeline_chat_key": SecretStr(CHAT_KEY),
        "mcp_api_key": SecretStr(MCP_KEY),
        **overrides,
    }
    return load_settings(tmp_path, **values)


@pytest.fixture
def settings(tmp_path: Path) -> PipelineSettings:
    return make_settings(tmp_path)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def engine():
    engine = create_db_engine("sqlite://")
    init_db(engine, SEED_SQL)
    from parking_admin.store import EscalationStore
    from parking_mcp.outbox import ExportStore

    EscalationStore.ensure_schema(engine)
    ExportStore.ensure_schema(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def session_factory(engine):
    return create_session_factory(engine)


@pytest.fixture
def env(tmp_path: Path) -> Iterator[LoadEnv]:
    """The production wiring (``build_runtime``) on temp files, MCP server in process."""
    environment = build_load_env(
        tmp_path / "env",
        mcp="inproc",
        admin_api_key=SecretStr(ADMIN_KEY),
        pipeline_chat_key=SecretStr(CHAT_KEY),
        mcp_api_key=SecretStr(MCP_KEY),
    )
    yield environment
    environment.close()


def book(env: LoadEnv, index: int = 0):
    """The customer's four booking turns; returns the last reply."""
    reply = None
    customer = env.customer(index)
    for text in customer.booking_turns():
        reply = env.runtime.bot.ask(text, customer.thread_id)
    return reply


def decide(env: LoadEnv, rid: int, decision: str = "approve"):
    from parking_admin.models import AdminDecision

    return env.runtime.service.decide(
        AdminDecision(
            reservation_id=rid,
            decision="approve" if decision == "approve" else "reject",
            decided_by="test",
            source="rest",
        )
    )
