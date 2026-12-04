"""Composition root of the orchestrator: every component of stages 1-3 + the graph.

``build_runtime`` wires the admin side exactly like stage 3's ``serve-admin``
(``create_admin_with_export``: AdminService + notifier + export extension) and the
customer side (``PipelineChatbot`` with the pipeline graph) on the SAME repository,
escalation store, admin repository and clock. Every dependency is injectable, so the
demo, the evaluation, the load test and the tests run the production wiring offline.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from parking_admin.admin_agent import AdminAgent
from parking_admin.config import AdminSettings
from parking_admin.notifier import Notifier
from parking_admin.service import AdminService
from parking_admin.store import FAILED
from parking_admin.worker import Worker
from parking_bot.db import ParkingRepository
from parking_bot.guardrails import Guardrails
from parking_bot.llm import ConfigurationError
from parking_bot.reservation import Clock
from parking_bot.vectorstore import KnowledgeBase
from parking_mcp.exporter import ReservationExporter
from parking_mcp.outbox import ExportStore
from parking_mcp.writers import HttpClientFactory
from sqlalchemy import text

from parking_pipeline import __version__
from parking_pipeline.chatbot import PipelineChatbot, build_pipeline_chatbot
from parking_pipeline.config import PipelineSettings, RecordMode
from parking_pipeline.recording import RecordingGateway, create_gateway
from parking_pipeline.resumer import Resumer
from parking_pipeline.timing import NodeTimings
from parking_pipeline.trace import TraceReader

logger = logging.getLogger(__name__)
HealthStatus = Literal["ok", "degraded", "down"]


@dataclass(frozen=True, slots=True)
class PipelineHealth:
    status: HealthStatus
    components: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "components": dict(self.components), "version": __version__}


@dataclass
class PipelineRuntime:
    settings: PipelineSettings
    clock: Clock
    service: AdminService
    exporter: ReservationExporter | None
    export_store: ExportStore
    bot: PipelineChatbot
    gateway: RecordingGateway
    timings: NodeTimings
    resumer: Resumer
    trace: TraceReader
    closers: list[Callable[[], None]] = field(default_factory=list)
    worker: Worker | None = None
    #: the app started the worker / the resumer: a stopped thread is then "degraded"
    worker_expected: bool = False
    resumer_expected: bool = False
    _health_cache: tuple[float, PipelineHealth] | None = field(default=None, repr=False)
    _health_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def attach_worker(self, worker: Worker, *, expected: bool, resumer: bool) -> None:
        self.worker = worker
        self.worker_expected = expected
        self.resumer_expected = resumer

    # ------------------------------------------------------------------ health
    def _database_ok(self) -> bool:
        try:
            with self.service.repo.session_factory() as session:
                session.execute(text("SELECT 1"))
        except Exception as exc:
            logger.error("Database check failed: %s", type(exc).__name__)
            return False
        return True

    def _checkpoint_ok(self) -> bool:
        try:
            self.bot.graph.get_state({"configurable": {"thread_id": "__health__"}})
        except Exception as exc:
            logger.error("Checkpoint check failed: %s", type(exc).__name__)
            return False
        return True

    @staticmethod
    def _thread_status(running: bool, expected: bool) -> str:
        if running:
            return "ok"
        return "degraded" if expected else "stopped"

    def health(self) -> PipelineHealth:
        """Public summary: ``down`` if the database is unreachable, ``degraded`` if a
        component is (an export or an admin request cannot be delivered, a background
        thread died, the checkpoint store fails)."""
        if not self._database_ok():
            return PipelineHealth("down", {"database": "down"})
        components = {
            "database": "ok",
            "admin": "degraded" if self.service.store.counts().get(FAILED, 0) else "ok",
            "exports": "disabled",
            "checkpoint": "ok" if self._checkpoint_ok() else "degraded",
            "worker": self._thread_status(
                self.worker is not None and _alive(self.worker), self.worker_expected
            ),
            "resumer": self._thread_status(self.resumer.running, self.resumer_expected),
        }
        if self.exporter is not None:
            components["exports"] = "degraded" if self.exporter.health()["degraded"] else "ok"
        if self.resumer.last_error is not None or self.resumer.failing_threads:
            components["resumer"] = "degraded"
        degraded = any(value == "degraded" for value in components.values())
        return PipelineHealth("degraded" if degraded else "ok", components)

    def cached_health(self, max_age_s: float) -> PipelineHealth:
        """``health()`` at most once per ``max_age_s`` (the public, unthrottled route:
        a flood of polls must not compete with chat turns for the checkpoint and the
        database). Concurrent callers wait for one computation instead of each
        running it."""
        with self._health_lock:
            now = time.monotonic()
            if self._health_cache is not None and now - self._health_cache[0] < max_age_s:
                return self._health_cache[1]
            health = self.health()
            self._health_cache = (time.monotonic(), health)
            return health

    def health_details(self, *, probe_mcp: bool = False) -> dict[str, Any]:
        """Everything for authenticated operators (counts, ages, node timings)."""
        details: dict[str, Any] = {
            **self.health().to_dict(),
            "admin": self.service.health_details(),
            "record_mode": self.gateway.mode,
            "nodes": self.timings.snapshot(),
            "counters": self.timings.counters(),
            "stages": self.trace.counts(),
            "resumer": self.resumer.health(),
        }
        if self.exporter is not None:
            details["exports"] = self.exporter.health()
            if probe_mcp:
                details["mcp_reachable"] = self.exporter.writer.check()
        return details

    def close(self) -> None:
        """Stop the background threads and release everything (idempotent)."""
        self.resumer.stop()
        if self.worker is not None:
            self.worker.stop()
        while self.closers:
            closer = self.closers.pop()
            try:
                closer()
            except Exception as exc:  # keep closing the rest
                logger.warning("Closing a component failed: %s", type(exc).__name__)


def _alive(worker: Worker) -> bool:
    threads = getattr(worker, "_threads", [])
    return bool(threads) and all(thread.is_alive() for thread in threads)


def build_runtime(
    settings: PipelineSettings,
    *,
    llm: BaseChatModel | None = None,
    admin_llm_factory: Callable[[AdminSettings], BaseChatModel] | None = None,
    admin_agent: AdminAgent | None = None,
    embeddings: Embeddings | None = None,
    knowledge_base: KnowledgeBase | None = None,
    notifier: Notifier | None = None,
    repository: ParkingRepository | None = None,
    clock: Clock | None = None,
    guardrails: Guardrails | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    http_client_factory: HttpClientFactory | None = None,
    record_mode: RecordMode | None = None,
) -> PipelineRuntime:
    from parking_bot.chatbot import close_checkpointer, create_checkpointer
    from parking_mcp.wiring import create_admin_with_export

    service, exporter, closers = create_admin_with_export(
        settings,
        notifier=notifier,
        repository=repository,
        clock=clock,
        llm_factory=admin_llm_factory,
        http_client_factory=http_client_factory,
    )
    try:
        if admin_agent is not None:
            service.agent = admin_agent
        export_store = exporter.store if exporter else ExportStore(service.repo.session_factory)
        timings = NodeTimings()
        gateway = create_gateway(
            settings, exporter=exporter, store=export_store, clock=service.clock, mode=record_mode
        )
        closers.append(gateway.close)
        if checkpointer is None:
            checkpointer = create_checkpointer(settings)
            saver = checkpointer
            closers.append(lambda: close_checkpointer(saver))
        bot = build_pipeline_chatbot(
            settings,
            gateway=gateway,
            timings=timings,
            llm=llm,
            embeddings=embeddings,
            knowledge_base=knowledge_base,
            repository=service.repo,
            guardrails=guardrails,
            checkpointer=checkpointer,
            clock=service.clock,
            store=service.store,
            admin_repo=service.admin_repo,
        )
        closers.append(bot.close)
    except BaseException:
        while closers:
            closers.pop()()
        raise
    return PipelineRuntime(
        settings=settings,
        clock=service.clock,
        service=service,
        exporter=exporter,
        export_store=export_store,
        bot=bot,
        gateway=gateway,
        timings=timings,
        resumer=Resumer(bot, interval_s=settings.pipeline_resume_interval_s),
        trace=bot.trace,
        closers=closers,
    )


class CheckpointOwner:
    """OS file lock next to the checkpoint file: one chat owner per checkpoint DB.

    Stage 2's limitation ("one chat process per checkpoint database") is enforced
    here: ``serve`` and ``chat --embedded`` take the lock; a second process fails fast.
    The OS releases it when the process dies (also on ``kill -9``).
    """

    def __init__(self, settings: PipelineSettings) -> None:
        from filelock import FileLock

        settings.checkpoint_lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = settings.checkpoint_lock_path
        self._lock = FileLock(str(self.path), timeout=0)

    def acquire(self) -> CheckpointOwner:
        from filelock import Timeout

        try:
            self._lock.acquire()
        except Timeout:
            raise ConfigurationError(
                f"another process owns the checkpoint file ({self.path.name}): run only one "
                "orchestrator (`serve`) or embedded chat per CHECKPOINT_DB_PATH; use "
                "`parking-pipeline chat` (HTTP client) next to a running `serve`"
            ) from None
        return self

    def release(self) -> None:
        self._lock.release()
