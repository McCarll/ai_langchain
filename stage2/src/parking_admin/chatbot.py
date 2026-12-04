"""``HitlChatbot``: the stage 1 chatbot plus a durable wait for the administrator.

The parent graph pauses with ``interrupt()`` after a confirmed booking. This class
owns the graph and resumes it lazily (``sync``) once the shared database shows a
decision or the decision timeout passed (computed here from the queue time, so the
customer is told even when the admin process is down), and delivers each decision
to the user at most once (``collect_notices``: the "notified" flag is claimed with a
compare-and-set before the text is returned; a crash in between loses that one
notice, the decision itself stays visible in the database). A per-thread lock keeps
the REPL's notice poller and the main loop from running the same conversation
concurrently.

Limitation: exactly one chat process per checkpoint database.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, fields
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from parking_bot.chatbot import BotReply, ParkingChatbot, build_chatbot, create_repository
from parking_bot.db import ParkingRepository, ReservationAdminRepository, ReservationRecord
from parking_bot.graph import GraphDependencies
from parking_bot.graph.nodes import message_text
from parking_bot.guardrails import Guardrails
from parking_bot.reservation import Clock, make_clock
from parking_bot.vectorstore import KnowledgeBase
from sqlalchemy import Engine

from parking_admin.config import AdminSettings
from parking_admin.hitl_graph import GraphFactory, build_hitl_graph
from parking_admin.messages import HELP_LINE, compose_user_message
from parking_admin.models import OutcomeKind, ResumeSignal
from parking_admin.store import EscalationStore

_REQUEST = r"(?:request|booking|reservation)"
_OUTCOME = r"(?:approved|rejected|confirmed|accepted|declined|decided|through|ok)"
#: While waiting, only genuine questions about *this* request get the status answer;
#: everything else (also "can I confirm the price?", "is there an admin fee?") leaves
#: the wait and is answered by stage 1 as usual.
STATUS_RE = re.compile(
    r"#\d+"
    r"|^\W*(?:status|any news|news|update)\W*$"
    rf"|\bstatus of (?:my|the) {_REQUEST}\b"
    rf"|\bmy (?:{_REQUEST} )?status\b|\b{_REQUEST} status\b"
    r"|^\W*(?:what'?s|what is) the status\W*$"
    r"|\bany (?:news|updates?)\b"
    rf"|\b(?:is|has|was) (?:it|my {_REQUEST}|the {_REQUEST}) (?:been |got |gotten )?{_OUTCOME}\b"
    r"|\b(?:has|did) (?:the )?(?:admin\w*|manager|operator|staff) "
    r"(?:decided?|repl(?:y|ied)|answer(?:ed)?|respond(?:ed)?|approved?|rejected?|confirmed?|"
    r"looked)\b"
    rf"|\b(?:my|the) {_REQUEST}\b.*\b(?:still )?(?:pending|waiting|approved|confirmed|decided)\b"
    r"|\b(?:still|how long) (?:waiting|pending)\b"
    r"|\bhow long (?:do|will|must|should) i (?:have to )?wait\b"
    rf"|\bwhat about my {_REQUEST}\b",
    re.I,
)


def is_status_question(message: str) -> bool:
    return bool(STATUS_RE.search(message))


@dataclass(frozen=True, slots=True)
class HitlReply(BotReply):
    awaiting_admin: bool = False
    #: administrator decisions delivered with this reply (also prefixed to ``text``)
    notices: list[str] = field(default_factory=list)


def engine_of(repository: ParkingRepository) -> Engine:
    bind = repository.session_factory.kw.get("bind")
    if not isinstance(bind, Engine):
        raise TypeError("repository session factory is not bound to an engine")
    return bind


def _minutes_ago(record: ReservationRecord, now_value: Any) -> str:
    if record.created_at is None:
        return ""
    minutes = max(0, int((now_value - record.created_at).total_seconds() // 60))
    return f" (submitted {minutes} min ago)"


class ThreadLocks:
    """One lock per conversation, kept only while someone holds or waits for it.

    A plain ``dict`` of locks grows by one entry per thread id ever seen (unbounded
    in a long-running server); here the entry is reference-counted and removed when
    the last user leaves, so the size is bounded by the number of concurrent turns.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._entries: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def hold(self, thread_id: str) -> Iterator[None]:
        with self._guard:
            lock, users = self._entries.get(thread_id, (None, 0))
            if lock is None:
                lock = threading.Lock()
            self._entries[thread_id] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._guard:
                _, users = self._entries[thread_id]
                if users <= 1:
                    del self._entries[thread_id]
                else:
                    self._entries[thread_id] = (lock, users - 1)

    def __len__(self) -> int:
        with self._guard:
            return len(self._entries)


class HitlChatbot:
    def __init__(
        self,
        inner: ParkingChatbot,
        admin_repo: ReservationAdminRepository,
        store: EscalationStore,
        clock: Clock,
        *,
        decision_timeout_s: int | None = None,
        closers: Sequence[Callable[[], None]] = (),
    ) -> None:
        self.inner = inner
        self.graph = inner.graph
        self.admin_repo = admin_repo
        self.store = store
        self.clock = clock
        #: ``None``: only the admin worker's sweep marks timeouts
        self.decision_timeout_s = decision_timeout_s
        self._closers = list(closers)
        self._locks = ThreadLocks()

    def close(self) -> None:
        self.inner.close()
        while self._closers:
            self._closers.pop()()

    # ----------------------------------------------------------- internals
    def _lock(self, thread_id: str) -> AbstractContextManager[None]:
        """``with self._lock(thread_id):`` serialises one conversation."""
        return self._locks.hold(thread_id)

    @staticmethod
    def _cfg(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}}

    def _paused_on(self, thread_id: str) -> int | None:
        """Reservation id the thread is waiting for, or ``None`` if not paused."""
        for pending in self.graph.get_state(self._cfg(thread_id)).interrupts:
            value = pending.value if isinstance(pending.value, dict) else {}
            if value.get("reservation_id") is not None:
                return int(value["reservation_id"])
        return None

    def _resume(self, thread_id: str, signal: ResumeSignal) -> list[str]:
        """Resume the paused graph; returns texts the resume added to the conversation."""
        before = len(self.graph.get_state(self._cfg(thread_id)).values.get("messages", []))
        state = self.graph.invoke(Command(resume=signal), self._cfg(thread_id))
        return [
            message_text(m) for m in state.get("messages", [])[before:] if isinstance(m, AIMessage)
        ]

    def _sync_locked(self, thread_id: str) -> list[str]:
        rid = self._paused_on(thread_id)
        if rid is None:
            return []
        record = self.admin_repo.get(rid)
        if record is None:
            self._resume(thread_id, {"kind": "detached", "reservation_id": rid})
            return []
        if record.status != "pending":
            # decision text is delivered by the DB-backed notice (exactly once)
            self._resume(thread_id, {"kind": "decided", "reservation_id": rid})
            return []
        escalation = self.store.get(rid)
        if escalation is None:
            return []
        if escalation.timed_out_at is None and self.decision_timeout_s is not None:
            waited = (self.clock() - escalation.queued_at).total_seconds()
            if waited >= self.decision_timeout_s:
                # CAS shared with the admin sweep: whoever is first marks it.
                self.store.mark_timed_out(rid, self.clock())
                escalation = self.store.get(rid)
        if escalation is not None and escalation.timed_out_at is not None:
            return self._resume(thread_id, {"kind": "timeout", "reservation_id": rid})
        return []

    def _notices_locked(self, thread_id: str) -> list[str]:
        notices = self._sync_locked(thread_id)
        for record in self.admin_repo.list_unnotified_decided_for_thread(thread_id):
            if record.status not in ("approved", "rejected"):
                continue
            if not self.admin_repo.mark_user_notified(record.id, self.clock()):
                continue  # another caller delivered it
            kind: OutcomeKind = "approved" if record.status == "approved" else "rejected"
            allowed = [record.first_name, record.last_name, record.car_plate]
            text = self.inner.guardrails.check_output(compose_user_message(record, kind), allowed)
            notices.append(text.text)
        return notices

    def _status_text(self, rid: int) -> str:
        record = self.admin_repo.get(rid)
        if record is None:
            return f"I cannot find reservation request #{rid}. Please call {HELP_LINE}."
        return (
            f"Your reservation request #{rid} is still waiting for the administrator's "
            f"decision{_minutes_ago(record, self.clock())}. I will tell you here as soon as "
            f"it is decided. You can keep asking me other questions meanwhile."
        )

    # ------------------------------------------------------------- public API
    def is_waiting(self, thread_id: str) -> bool:
        return self._paused_on(thread_id) is not None

    def sync(self, thread_id: str) -> list[str]:
        """Resume the thread if its request was decided or timed out."""
        with self._lock(thread_id):
            return self._sync_locked(thread_id)

    def collect_notices(self, thread_id: str) -> list[str]:
        """Decision/timeout messages not yet shown to the user (each delivered once)."""
        with self._lock(thread_id):
            return self._notices_locked(thread_id)

    def ask(self, message: str, thread_id: str, **kwargs: Any) -> HitlReply:
        with self._lock(thread_id):
            started = time.perf_counter()
            notices = self._notices_locked(thread_id)
            rid = self._paused_on(thread_id)
            if rid is not None:
                if (
                    is_status_question(message)
                    and self.inner.guardrails.check_input(message).allowed
                ):
                    return HitlReply(
                        text="\n".join([*notices, self._status_text(rid)]),
                        intent="status",
                        blocked=False,
                        latency_s=time.perf_counter() - started,
                        last_reservation_id=rid,
                        awaiting_admin=True,
                        notices=notices,
                    )
                # Leave the wait (request stays pending, its decision arrives as a
                # notice) so a new message is never swallowed by a pending interrupt.
                self._resume(thread_id, {"kind": "detached", "reservation_id": rid})
            reply = self.inner.ask(message, thread_id, **kwargs)
            values = {f.name: getattr(reply, f.name) for f in fields(reply)}
            values["text"] = "\n".join([*notices, reply.text])
            return HitlReply(
                **values,
                awaiting_admin=self._paused_on(thread_id) is not None,
                notices=notices,
            )


def build_hitl_chatbot(
    settings: AdminSettings,
    *,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    knowledge_base: KnowledgeBase | None = None,
    repository: ParkingRepository | None = None,
    guardrails: Guardrails | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    clock: Clock | None = None,
    store: EscalationStore | None = None,
    admin_repo: ReservationAdminRepository | None = None,
    graph_factory: GraphFactory | None = None,
    chatbot_cls: Callable[..., HitlChatbot] = HitlChatbot,
) -> HitlChatbot:
    """Wire the HITL chatbot.

    ``graph_factory`` (default ``build_hitl_graph``) and ``chatbot_cls`` let a later
    stage extend the parent graph / the chatbot without copying this wiring; the
    factory gets the same arguments as ``build_hitl_graph``.
    """
    factory: GraphFactory = graph_factory or build_hitl_graph
    closers: list[Callable[[], None]] = []
    if repository is None:
        repository = create_repository(settings)
        closers.append(repository.close)
    EscalationStore.ensure_schema(engine_of(repository))
    store = store or EscalationStore(repository.session_factory)
    admin_repo = admin_repo or ReservationAdminRepository(repository.session_factory)
    clock = clock or make_clock(settings.timezone)
    hitl_store, hitl_admin_repo, hitl_clock = store, admin_repo, clock

    def graph_builder(deps: GraphDependencies, cp: BaseCheckpointSaver) -> CompiledStateGraph:
        return factory(
            deps,
            cp,
            store=hitl_store,
            admin_repo=hitl_admin_repo,
            clock=hitl_clock,
            outcome_text=compose_user_message,
        )

    inner = build_chatbot(
        settings,
        llm=llm,
        embeddings=embeddings,
        knowledge_base=knowledge_base,
        repository=repository,
        guardrails=guardrails,
        checkpointer=checkpointer,
        clock=clock,
        graph_builder=graph_builder,
    )
    return chatbot_cls(
        inner,
        admin_repo,
        store,
        clock,
        decision_timeout_s=settings.admin_decision_timeout_s,
        closers=closers,
    )
