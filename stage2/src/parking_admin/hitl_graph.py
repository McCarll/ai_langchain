"""Parent graph: the stage 1 chatbot as a subgraph + escalation to a human admin.

START -> chat (compiled stage 1 graph) -(new confirmed reservation)-> queue_for_admin
                                        -(otherwise)-> END
queue_for_admin -> await_admin [interrupt() ... Command(resume=ResumeSignal)] -> END

* Escalation happens only after stage 1 stored a *confirmed* reservation (all
  details collected and validated, user said "yes"): its ``_submit`` sets
  ``last_reservation_id``; ``escalated_id`` remembers what was already handed over.
* ``queue_for_admin`` holds the side effect (outbox INSERT). Node boundaries are
  checkpointed, so it runs once; ``await_admin`` re-executes from the top on resume
  and therefore has nothing before ``interrupt()``.
"""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from parking_bot.db import ReservationAdminRepository, ReservationRecord
from parking_bot.graph import ChatState, GraphDependencies, build_graph
from parking_bot.reservation import Clock

from parking_admin.models import OutcomeKind, ResumeSignal
from parking_admin.store import EscalationStore

OutcomeText = Callable[[ReservationRecord, OutcomeKind], str]
#: ``(deps, checkpointer, *, store, admin_repo, clock, outcome_text) -> graph``, the
#: signature of ``build_hitl_graph`` (stage 4 passes an extended graph)
GraphFactory = Callable[..., CompiledStateGraph]
INTERRUPT_TYPE = "admin_approval"


class HitlState(ChatState, total=False):
    #: last reservation id already handed to the administrator
    escalated_id: int | None
    awaiting_admin: bool


def _thread_id(config: RunnableConfig) -> str:
    return str((config.get("configurable") or {}).get("thread_id", "anonymous"))


def route_after_chat(state: HitlState) -> str:
    rid = state.get("last_reservation_id")
    return "queue" if rid is not None and rid != state.get("escalated_id") else "done"


def outcome_kind(signal_kind: str, record: ReservationRecord | None) -> OutcomeKind | None:
    """What to tell the user after a resume (``None`` => nothing)."""
    if record is None or signal_kind == "detached":
        return None
    if signal_kind == "timeout":
        return "timeout" if record.status == "pending" else None
    if record.status in ("approved", "rejected"):
        return "approved" if record.status == "approved" else "rejected"
    return None


class HitlNodes:
    def __init__(
        self,
        deps: GraphDependencies,
        *,
        store: EscalationStore,
        admin_repo: ReservationAdminRepository,
        clock: Clock,
        outcome_text: OutcomeText,
    ) -> None:
        self.deps = deps
        self.store = store
        self.admin_repo = admin_repo
        self.clock = clock
        self.outcome_text = outcome_text

    def queue_for_admin(self, state: HitlState, config: RunnableConfig) -> dict:
        rid = state["last_reservation_id"]
        assert rid is not None  # guaranteed by route_after_chat
        self.store.enqueue(rid, _thread_id(config), self.clock())
        return {"escalated_id": rid, "awaiting_admin": True}

    def await_admin(self, state: HitlState, config: RunnableConfig) -> dict:
        rid = state.get("escalated_id")
        signal: ResumeSignal = interrupt(  # NOTHING with side effects before this line
            {"type": INTERRUPT_TYPE, "reservation_id": rid, "thread_id": _thread_id(config)}
        )
        record = self.admin_repo.get(int(signal.get("reservation_id") or rid or 0))
        kind = outcome_kind(str(signal.get("kind")), record)
        update: dict = {"awaiting_admin": False}
        if record is not None and kind is not None:
            allowed = [v for v in (state.get("customer") or {}).values() if v]
            text = self.deps.guardrails.check_output(self.outcome_text(record, kind), allowed)
            update["messages"] = [AIMessage(content=text.text)]
        return update


def build_hitl_graph(
    deps: GraphDependencies,
    checkpointer: BaseCheckpointSaver | None,
    *,
    store: EscalationStore,
    admin_repo: ReservationAdminRepository,
    clock: Clock,
    outcome_text: OutcomeText,
) -> CompiledStateGraph:
    nodes = HitlNodes(
        deps, store=store, admin_repo=admin_repo, clock=clock, outcome_text=outcome_text
    )
    graph = StateGraph(HitlState)
    graph.add_node("chat", build_graph(deps, None))  # stage 1, unchanged, as a subgraph
    graph.add_node("queue_for_admin", nodes.queue_for_admin)
    graph.add_node("await_admin", nodes.await_admin)
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", route_after_chat, {"queue": "queue_for_admin", "done": END})
    graph.add_edge("queue_for_admin", "await_admin")
    graph.add_edge("await_admin", END)
    return graph.compile(checkpointer=checkpointer)
