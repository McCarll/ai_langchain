"""``PipelineChatbot``: stage 2's ``HitlChatbot`` running the pipeline graph.

Everything customer-facing (per-thread lock, lazy resume, status shortcut, notices
delivered exactly once from the database) is stage 2 code, unchanged. Added here:
the recording state in the status answer and the trace, and ``resume_open`` used by
the orchestrator's resumer so a decision resumes the graph (and records the booking)
even while the customer's client is idle.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from parking_admin.chatbot import HitlChatbot, build_hitl_chatbot, engine_of
from parking_admin.store import EscalationStore
from parking_bot.chatbot import ParkingChatbot
from parking_bot.db import ParkingRepository, ReservationAdminRepository
from parking_bot.guardrails import Guardrails
from parking_bot.reservation import Clock
from parking_bot.vectorstore import KnowledgeBase
from parking_mcp.outbox import ExportStore

from parking_pipeline.config import PipelineSettings
from parking_pipeline.graph import build_pipeline_graph
from parking_pipeline.recording import RecordingGateway
from parking_pipeline.state import STATUS_RECORDED
from parking_pipeline.timing import NodeTimings, thread_hash
from parking_pipeline.trace import ReservationTrace, TraceReader

logger = logging.getLogger(__name__)


class PipelineChatbot(HitlChatbot):
    def __init__(
        self,
        inner: ParkingChatbot,
        admin_repo: ReservationAdminRepository,
        store: EscalationStore,
        clock: Clock,
        *,
        gateway: RecordingGateway,
        timings: NodeTimings,
        export_store: ExportStore,
        trace: TraceReader,
        lookback_h: int = 48,
        decision_timeout_s: int | None = None,
        closers: Sequence[Callable[[], None]] = (),
    ) -> None:
        super().__init__(
            inner,
            admin_repo,
            store,
            clock,
            decision_timeout_s=decision_timeout_s,
            closers=closers,
        )
        self.gateway = gateway
        self.timings = timings
        self.export_store = export_store
        self.trace = trace
        self.lookback_h = lookback_h
        #: ``(thread, reservation)`` -> consecutive failed resumes (cleared on success;
        #: bounded: only open escalations are tried)
        self.resume_failures: dict[tuple[str, int], int] = {}

    # ----------------------------------------------------------------- status
    def recording_of(self, thread_id: str) -> dict[str, Any] | None:
        """The ``recording`` value of the thread's latest graph state."""
        values = self.graph.get_state(self._cfg(thread_id)).values
        recording = values.get("recording")
        return dict(recording) if isinstance(recording, dict) else None

    def _status_text(self, rid: int) -> str:
        record = self.admin_repo.get(rid)
        if record is not None and record.status == "approved":
            export = self.export_store.get(rid)
            if export is not None and export.status == "written":
                return f"Your reservation #{rid} is approved and saved. See you at CityPark!"
            return f"Your reservation #{rid} is approved; it is being saved right now."
        return super()._status_text(rid)

    def pipeline_status(self, rid: int) -> ReservationTrace | None:
        """The database trace, plus who wrote the line (graph node or worker)."""
        trace = self.trace.get(rid)
        record = self.admin_repo.get(rid)
        if trace is None or record is None or trace.export_status != "written":
            return trace
        recording = self.recording_of(record.thread_id) or {}
        by_graph = (
            recording.get("reservation_id") == rid
            and recording.get("status") in STATUS_RECORDED
            and bool(recording.get("wrote"))
        )
        return replace(trace, recorded_by="graph" if by_graph else "worker")

    # ---------------------------------------------------------------- resumer
    def _finish_interrupted_run(self, thread_id: str) -> bool:
        """Continue a run that a crash stopped between two nodes (e.g. inside
        ``record_reservation``): LangGraph re-runs the pending node from the last
        checkpoint; every pipeline node after ``await_admin`` is idempotent."""
        snapshot = self.graph.get_state(self._cfg(thread_id))
        if not snapshot.next or snapshot.interrupts:
            return False
        logger.warning(
            "Thread %s stopped before %s; continuing it", thread_hash(thread_id), snapshot.next
        )
        self.graph.invoke(None, self._cfg(thread_id))
        return True

    def open_threads(self) -> list[tuple[str, int]]:
        return self.trace.open_threads(self.clock(), self.lookback_h)

    def resume_open(self, skip: set[tuple[str, int]] | None = None) -> list[tuple[str, int]]:
        """Resume every thread paused on a decided request (failures are isolated).

        Returns the ``(thread, reservation)`` pairs that are settled (no longer paused
        on that reservation) so the caller can skip them next time.
        """
        settled: list[tuple[str, int]] = []
        open_now = self.open_threads()
        # forget failures of threads that are no longer open (closed by other means)
        current = set(open_now)
        for stale in [key for key in self.resume_failures if key not in current]:
            del self.resume_failures[stale]
        for thread_id, rid in open_now:
            if skip is not None and (thread_id, rid) in skip:
                continue
            try:
                with self._lock(thread_id):
                    if self._paused_on(thread_id) == rid:  # decided: resume ``decided``
                        self._sync_locked(thread_id)
                    else:
                        self._finish_interrupted_run(thread_id)
                    waiting = self._paused_on(thread_id)
            except Exception as exc:  # type only: texts may contain customer data
                count = self.resume_failures.get((thread_id, rid), 0) + 1
                self.resume_failures[(thread_id, rid)] = count
                # ERROR on the first failure and then every 30th (no log flood every
                # round); health stays ``degraded`` while it keeps failing
                log = logger.error if count == 1 or count % 30 == 0 else logger.debug
                log(
                    "Resuming thread %s (#%d) failed (%d in a row): %s",
                    thread_hash(thread_id),
                    rid,
                    count,
                    type(exc).__name__,
                )
                continue
            self.resume_failures.pop((thread_id, rid), None)
            if waiting != rid:
                settled.append((thread_id, rid))
        return settled


def build_pipeline_chatbot(
    settings: PipelineSettings,
    *,
    gateway: RecordingGateway,
    timings: NodeTimings,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    knowledge_base: KnowledgeBase | None = None,
    repository: ParkingRepository | None = None,
    guardrails: Guardrails | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    clock: Clock | None = None,
    store: EscalationStore | None = None,
    admin_repo: ReservationAdminRepository | None = None,
) -> PipelineChatbot:
    """Stage 2's ``build_hitl_chatbot`` with the pipeline graph and chatbot class."""
    from parking_bot.chatbot import create_repository

    closers: list[Callable[[], None]] = []
    if repository is None:
        repository = create_repository(settings)
        closers.append(repository.close)
    ExportStore.ensure_schema(engine_of(repository))
    export_store = ExportStore(repository.session_factory)
    chatbot_cls = partial(
        PipelineChatbot,
        gateway=gateway,
        timings=timings,
        export_store=export_store,
        trace=TraceReader(repository.session_factory),
        lookback_h=settings.pipeline_open_thread_lookback_h,
    )
    try:
        bot = build_hitl_chatbot(
            settings,
            llm=llm,
            embeddings=embeddings,
            knowledge_base=knowledge_base,
            repository=repository,
            guardrails=guardrails,
            checkpointer=checkpointer,
            clock=clock,
            store=store,
            admin_repo=admin_repo,
            graph_factory=partial(build_pipeline_graph, gateway=gateway, timings=timings),
            chatbot_cls=chatbot_cls,
        )
    except BaseException:
        while closers:
            closers.pop()()
        raise
    assert isinstance(bot, PipelineChatbot)
    bot._closers.extend(closers)
    return bot
