"""Load-test environments: the production wiring on temp files, offline.

* ``LoadEnv``: ``build_runtime`` on a file SQLite database (WAL) + a SQLite checkpoint
  file + a reservations file in a temp directory, ``LoadBrain`` as the chat LLM, the
  scripted admin LLM, console notifier into a null stream;
* ``mcp``: ``inproc`` (MCP server app over ``httpx.ASGITransport``), ``http`` (a URL:
  a real server - subprocess or ``UvicornThread``) or ``off``;
* ``UvicornThread``: a real uvicorn server on an ephemeral loopback port, in process;
* ``McpProcess``: ``parking-mcp serve-mcp`` as a real subprocess (kill -9 for C3).
"""

from __future__ import annotations

import io
import os
import secrets
import signal
import socket
import sqlite3
import subprocess  # starts our own MCP server process (fixed argv)
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver
from parking_admin.admin_agent import AdminAgent
from parking_admin.notifier import ConsoleNotifier
from parking_admin.offline import ScriptedAdminBrain
from parking_bot.db import (
    NewReservation,
    ParkingRepository,
    ReservationRecord,
    create_db_engine,
    create_session_factory,
    init_db,
)
from parking_bot.guardrails import Guardrails, RegexPIIDetector
from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.reservation import Clock, make_clock
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase
from parking_mcp.demo import InProcessMcpServer
from parking_mcp.sink import ReservationFileSink
from pydantic import SecretStr

from parking_pipeline.config import PipelineSettings, RecordMode
from parking_pipeline.offline import Customer, LoadBrain, make_customer
from parking_pipeline.runtime import PipelineRuntime, build_runtime

McpMode = Literal["inproc", "http", "off"]
OUTPUT_NAME = "confirmed_reservations.txt"


class NullStream(io.TextIOBase):
    """Console notifier output nobody reads (no memory growth)."""

    def write(self, text: str) -> int:
        return len(text)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def load_settings(directory: Path, **overrides: Any) -> PipelineSettings:
    """Hermetic settings (no env files) for one load environment."""
    values: dict[str, Any] = {
        "openai_api_key": None,
        "embedding_provider": "hashing",
        "guardrails_backend": "regex",
        "milvus_uri": str(directory / "milvus.db"),
        "database_url": f"sqlite:///{directory / 'parking.db'}",
        "checkpoint_db_path": str(directory / "pipeline_checkpoints.db"),
        "seed_demo_reservations": False,
        "admin_api_key": SecretStr(secrets.token_urlsafe(24)),
        "admin_llm_enabled": False,
        "admin_sweep_interval_s": 0.2,
        "admin_retry_max_backoff_s": 1,
        "mcp_api_key": SecretStr(secrets.token_urlsafe(48)),
        "mcp_output_file": str(directory / "out" / OUTPUT_NAME),
        "mcp_server_url": "http://127.0.0.1:8765/mcp",
        "mcp_allowed_hosts": [],
        "mcp_allowed_origins": [],
        # stated in the report: one write is ~3 HTTP requests; the default 600/min
        # would throttle the run itself (C2 has a separate 429 probe)
        "mcp_rate_limit_per_min": 100_000,
        "mcp_max_send_attempts": 3,
        "pipeline_chat_key": SecretStr(secrets.token_urlsafe(24)),
        "pipeline_chat_rate_per_min": 100_000,
        "pipeline_chat_global_rate_per_min": 1_000_000,
        "pipeline_chat_sessions_per_min": 100_000,
        "pipeline_record_wait_s": 10.0,
        "pipeline_resume_interval_s": 0.1,
        "admin_notice_poll_s": 0.2,
    }
    values.update(overrides)
    return PipelineSettings(_env_file=None, **values)


@dataclass
class LoadEnv:
    settings: PipelineSettings
    directory: Path
    runtime: PipelineRuntime
    sink: ReservationFileSink
    server: InProcessMcpServer | None
    first_day: datetime
    closers: list[Callable[[], None]] = field(default_factory=list)

    def customer(self, index: int) -> Customer:
        return make_customer(index, self.first_day)

    def reserve(self, index: int) -> ReservationRecord:
        """A pending reservation as stage 1 stores it, with its escalation row."""
        c = self.customer(index)
        record = self.runtime.service.repo.create_reservation(
            NewReservation(c.first_name, c.last_name, c.plate, c.start, c.end),
            c.thread_id,
            now=self.runtime.clock(),
        )
        self.runtime.service.store.enqueue(record.id, c.thread_id, self.runtime.clock())
        return record

    def close(self) -> None:
        self.runtime.close()
        while self.closers:
            self.closers.pop()()


def build_load_env(
    directory: Path,
    *,
    mcp: McpMode = "inproc",
    record_mode: RecordMode = "inline",
    llm: BaseChatModel | None = None,
    clock: Clock | None = None,
    **overrides: Any,
) -> LoadEnv:
    directory.mkdir(parents=True, exist_ok=True)
    if mcp == "off":
        overrides.setdefault("mcp_export_mode", "off")
    settings = load_settings(directory, **overrides)
    engine = create_db_engine(settings.database_url)
    closers: list[Callable[[], None]] = [engine.dispose]
    init_db(engine, settings.seed_sql_path)
    repository = ParkingRepository(create_session_factory(engine))
    knowledge_base = KnowledgeBase(InMemoryBackend(HashingEmbeddings(dim=256)))
    ingest_directory(knowledge_base, settings.static_docs_dir)
    sink = ReservationFileSink(settings.output_path)
    closers.append(sink.close)
    server = InProcessMcpServer(settings, sink) if mcp == "inproc" else None
    conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False, timeout=30)
    closers.append(conn.close)
    clock = clock or make_clock(settings.timezone)
    try:
        runtime = build_runtime(
            settings,
            llm=llm or LoadBrain().model(),
            admin_agent=AdminAgent(ScriptedAdminBrain().model()),
            knowledge_base=knowledge_base,
            notifier=ConsoleNotifier(NullStream()),
            repository=repository,
            clock=clock,
            guardrails=Guardrails(RegexPIIDetector(), allow_list=settings.pii_allow_list),
            checkpointer=SqliteSaver(conn),
            http_client_factory=server.http_client if server is not None else None,
            record_mode=record_mode,
        )
    except BaseException:
        while closers:
            closers.pop()()
        raise
    first_day = datetime.combine(clock().date() + timedelta(days=1), datetime.min.time())
    return LoadEnv(settings, directory, runtime, sink, server, first_day, closers)


class UvicornThread:
    """A real uvicorn server for ``app`` on 127.0.0.1:<ephemeral port>, in this process."""

    def __init__(self, app: Any, *, port: int | None = None) -> None:
        import uvicorn

        self.port = port or free_port()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="warning", access_log=False
        )
        self.server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self.server.run, name="uvicorn", daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> UvicornThread:
        self._thread.start()
        deadline = time.monotonic() + 15
        while not self.server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("uvicorn did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.should_exit = True
        self._thread.join(15)


class McpProcess:
    """``parking-mcp serve-mcp`` as a subprocess (no env files: hermetic, least privilege)."""

    def __init__(self, settings: PipelineSettings, *, port: int, log: Path) -> None:
        assert settings.mcp_api_key is not None
        self.port = port
        self.log = log
        self.env = {
            **os.environ,
            "MCP_ENV_FILES": "none",
            "MCP_API_KEY": settings.mcp_api_key.get_secret_value(),
            "MCP_PORT": str(port),
            "MCP_OUTPUT_FILE": str(settings.output_path),
            "MCP_RATE_LIMIT_PER_MIN": str(settings.mcp_rate_limit_per_min),
        }
        self.proc: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def start(self, timeout: float = 30.0) -> McpProcess:
        with self.log.open("ab") as handle:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "parking_mcp.cli", "serve-mcp"],
                env=self.env,
                stdout=subprocess.DEVNULL,
                stderr=handle,
            )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"MCP server exited with {self.proc.returncode}")
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=1).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise RuntimeError("MCP server not healthy in time")

    def kill(self) -> None:
        """``kill -9``: no clean shutdown."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)
